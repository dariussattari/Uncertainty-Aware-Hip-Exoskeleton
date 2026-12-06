"""On the Jetson: the live controller. Lab-exo CAN in -> Nature-frame inputs -> the selected JME every 10 ms and the
awareness layer every 50 ms -> hard cutoff -> hip moments to the STM32 on CAN; status and commands over Bluetooth LE.

    ~/venvs/hipexo/bin/python deployment/live_runtime.py [--config deployment/live_config.json]

Threads: control (this one: CAN, calibration, conversion, JME, output), awareness (latest 3 s window only, so it never
falls behind), Bluetooth (``ble_peripheral``'s GLib loop: commands set flags, status goes out every 100 ms).

Inputs (``live_config.json``, the firmware relays them onto the Jetson's bus at 100 Hz, phases 1/5/7):
0x211 / 0x212 left / right motor [speed ERPM, position deg], 0x213-0x215 pelvis [accX accY] [accZ gyroX]
[gyroY gyroZ] (zeros without a pelvis IMU), 0x313-0x316 / 0x513-0x516 thigh [accX accY] [accZ] [gyroX gyroY] [gyroZ],
big-endian float32. A 100 Hz tick is the arrival of 0x516, the last frame of each cycle.

Models (``jmes`` in the config, switchable from the UI): our JMEs as TensorRT engines on the Nature-frame inputs, and
the Lab Model (``kind: lab``, ``live_lab_model``) on the raw frames; it reads the pelvis IMU, so it is cut off (0)
while the pelvis accelerometer does not read gravity.

Output, 100 Hz, 0x615 / 0x616: the selected JME's moment, N m/kg, 10 Hz low-passed, times ``output_sign``. The JMEs
are flexion-positive; the firmware takes ``momentPredicted >= 0`` as flexion (moment_control.c) and was run with the
Lab Model, which is extension-positive (D09: ``LAB_TO_FLEXION = -1``), so ``output_sign = -1`` reproduces the lab's
convention. CHECK THE MOTOR DIRECTION ON THE BENCH BEFORE ANYONE WEARS IT.

Hard cutoff: 0 is sent unless output is on (UI; off at start and after every calibration), the input frames are fresh,
the selected model has a full window (and, for the Lab Model, a live pelvis IMU), the awareness decision is fresh (< ``decision_max_age_ms``), and its regime is not ``cutoff_regime`` (OOD-dangerous).
No decision (warm-up, standing still: undefined rhythm features) therefore means 0.

Calibration (UI): stand still 5 s, then walk 30 s (``live_inputs.build_calibration``); saved and reloaded at start.
"""
import argparse
from dataclasses import dataclass, field
import datetime
import json
import itertools
import logging
from pathlib import Path
import queue
import struct
import sys
import threading
import time

import can
import numpy as np
import numpy.typing as npt
from scipy.signal import butter, lfilter
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import awareness as aw  # noqa: E402
import awareness_runtime as ar  # noqa: E402
import ble_peripheral as bpp  # noqa: E402
import ble_protocol as bp  # noqa: E402
import live_inputs as li  # noqa: E402
import live_lab_model as lm  # noqa: E402
import moment_engine as me  # noqa: E402
import moment_model as mm  # noqa: E402
import tcp_link as tl  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
log = logging.getLogger('live_runtime')

TICK_HZ = 100
ENCODER_IDS = (0x211, 0x212)
THIGH_BASES = (0x310, 0x510)                              # left, right; frames base + 3..6
PELVIS_IDS = (0x213, 0x214, 0x215)                       # [accX accY] [accZ gyroX] [gyroY gyroZ]
INPUT_IDS = ENCODER_IDS + PELVIS_IDS + tuple(b + k for b in THIGH_BASES for k in range(3, 7))
TICK_ID = 0x516
REOPEN_STALE_TICKS = 2 * TICK_HZ                         # 2 s of stale inputs -> fresh CAN socket
OUTPUT_IDS = (0x615, 0x616)
STAND_TICKS, STAND_SKIP_TICKS = int((li.STAND_S + 1) * TICK_HZ), TICK_HZ   # 5 s still, the first 1 s dropped
CALIB_STAND, CALIB_WALK = 1, 2                           # ble_protocol.STATES indices
NOT_CALIBRATED, READY, OUTPUT_ON, ERROR = 0, 3, 4, 5


@dataclass(frozen = True)
class Jme:
    name: str
    runner: me.EngineRunner | None                       # None for the Lab Model (``Control.lab`` runs it)
    cols: list[int]                                      # into live_inputs.CHANNELS
    sign: npt.NDArray[np.float32]                        # (C, 1) left-leg mirroring
    window: int
    lab: bool = False
    pelvis: bool = False                                 # reads the pelvis IMU: needs it live and calibrated


@dataclass(frozen = True)
class LiveSample:
    """One 100 Hz cycle of inputs, firmware units; legs (left, right)."""
    angle: npt.NDArray                                   # (2,) deg, firmware sign
    speed: npt.NDArray                                   # (2,) ERPM
    acc: npt.NDArray                                     # (2, 3) m/s^2
    gyr: npt.NDArray                                     # (2, 3) rad/s
    pelvis: npt.NDArray                                  # (6,) accel m/s^2, gyro rad/s


@dataclass
class Shared:
    """State crossing threads; every access holds ``lock``."""
    lock: threading.Lock = field(default_factory = threading.Lock)
    jme: int = 0
    output_on: bool = False
    calibrate_requested: bool = False
    reset_requested: bool = False
    decision: ar.Decision | None = None
    decision_time: float = -1.0                          # time.monotonic() of the decision


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text())
    if not 0 <= config['default_jme'] < len(config['jmes']) or config['cutoff_regime'] not in aw.REGIMES:
        raise ValueError(f'{path}: default_jme out of range or cutoff_regime not in {aw.REGIMES}')
    if config['link'] not in ('tcp', 'ble'):
        raise ValueError(f'{path}: link must be "tcp" (USB-C network) or "ble"')
    if config['output_sign'] not in (-1.0, 1.0):
        raise ValueError(f'{path}: output_sign must be -1 or 1')
    return config


def load_jme(name: str, run: Path) -> Jme:
    """One JME's TensorRT engine (built and checked by moment_engine.py) and its input contract."""
    spec = json.loads((run / 'moment.json').read_text())
    channels = spec['input']['channels']
    if spec['engine'] != 'moment.engine' or spec['input']['rate_hz'] != li.RATE_HZ:
        raise ValueError(f'{run}: expected moment.engine at {li.RATE_HZ} Hz, got {spec["engine"]} at {spec["input"]["rate_hz"]}')
    sign = mm.get_left_sign(channels)[:, None]                                     # (C, 1)
    if sign.ravel().tolist() != [-1.0 if c in spec['input']['left_leg_negate'] else 1.0 for c in channels]:
        raise ValueError(f'{run}: mirroring rule disagrees with moment.json')
    return Jme(name, me.EngineRunner(run / 'moment.engine'), [li.CHANNELS.index(c) for c in channels], sign,
               spec['input']['window_samples'], pelvis = any(c in li.PELVIS6 for c in channels))


@torch.inference_mode()
def run_jme(jme: Jme, rows: npt.NDArray[np.float32]) -> npt.NDArray[np.float64]:
    """The last ``jme.window`` rows (W, 2, 22) -> (2,) N m/kg flexion-positive, legs (left, right)."""
    w = rows[:, :, jme.cols].transpose(1, 2, 0).copy()                              # (W, 2, C) -> (2, C, W)
    w[0] *= jme.sign                                                                # mirror the left leg
    y = jme.runner(torch.from_numpy(w).cuda())[:, 0].cpu().numpy().astype(np.float64)   # (2,)
    if not np.isfinite(y).all():
        raise FloatingPointError(f'{jme.name}: non-finite moment')
    return y


def decode(data: bytes) -> tuple[float, ...]:
    return struct.unpack(f'>{len(data) // 4}f', data[:4 * (len(data) // 4)])


def get_sample(latest: dict[int, bytes]) -> LiveSample:
    """The latest frame of every input ID -> one sample."""
    motors = np.array([decode(latest[i])[:2] for i in ENCODER_IDS])                    # (2, 2) [speed, position]
    acc = np.array([[*decode(latest[b + 3]), decode(latest[b + 4])[0]] for b in THIGH_BASES])
    gyr = np.array([[*decode(latest[b + 5]), decode(latest[b + 6])[0]] for b in THIGH_BASES])
    pelvis = np.array([v for i in PELVIS_IDS for v in decode(latest[i])[:2]])           # (6,) accX..Z, gyroX..Z
    return LiveSample(motors[:, 1], motors[:, 0], acc, gyr, pelvis)


def load_lab(entry: dict, device: str) -> tuple[Jme, lm.LabStream]:
    """The Lab Model entry of the config -> its menu entry and its stream."""
    engine = (REPO / entry['weights']).with_name('lab.engine')                       # built by lab_engine.py
    if not engine.exists():
        raise FileNotFoundError(f'{engine} is missing: run deployment/lab_engine.py (PyTorch alone is ~8.8 ms a call)')
    model = me.EngineRunner(engine)                                                 # (2, 14, 186) cuda -> (2, 1)
    scaler = np.load(REPO / entry['scaler'])
    return (Jme(entry['name'], None, [], np.ones((1, 1), np.float32), lm.LAB_SEQ, lab = True),
            lm.LabStream(model, scaler['mean'], scaler['scale'], device))


def send_moments(bus: can.BusABC, moments: npt.NDArray) -> None:
    """(2,) N m/kg in the firmware's sign -> 0x615 / 0x616, float32 big-endian in bytes 0-3 (can_rx_callback.c)."""
    for can_id, m in zip(OUTPUT_IDS, moments):
        bus.send(can.Message(arbitration_id = can_id, data = struct.pack('>f', float(m)), is_extended_id = False), timeout = 0.005)


def run_awareness(runtime: ar.AwarenessRuntime, windows: queue.Queue, shared: Shared) -> None:
    """Awareness thread: one decision per queued (window, end sample); None resets the smoothing (stream restart)."""
    for item in iter(windows.get, 'stop'):
        decision = None
        if item is None:
            runtime.reset()
        else:
            rows, end = item
            signals, features = li.build_awareness_inputs(rows)
            if np.isfinite(features).all():
                decision = runtime.step(signals, features, end)
        with shared.lock:
            shared.decision, shared.decision_time = decision, time.monotonic()


def handle_command(data: bytes, parser: bp.CommandParser, shared: Shared, n_jmes: int) -> None:
    """Bluetooth thread: commands only set flags; the control loop acts on them."""
    for command in parser.feed(data):
        known = True
        with shared.lock:
            if command.header == bp.SELECT_JME and 0 <= int(command.values[0]) < n_jmes:
                shared.jme = int(command.values[0])
            elif command.header == bp.CALIBRATE:
                shared.calibrate_requested, shared.output_on = True, False
            elif command.header == bp.RESET:
                shared.reset_requested, shared.output_on, shared.decision = True, False, None
            elif command.header == bp.SET_OUTPUT:
                shared.output_on = command.values[0] >= 0.5
            else:
                known = False
        log.info('%s command 0x%02x %.0f', 'applied' if known else 'ignored', command.header, command.values[0])


def build_status(t0: float, shared: Shared, state: int, raw: npt.NDArray, sent: npt.NDArray, late: int) -> dict[str, float]:
    with shared.lock:
        decision, jme, age = shared.decision, shared.jme, time.monotonic() - shared.decision_time
    proba = decision.proba if decision is not None else np.full(3, np.nan)
    regime = float(aw.REGIMES.index(decision.regime)) if decision is not None and age < 1.0 else bp.NO_REGIME
    return {'t_s': time.monotonic() - t0, 'u': decision.u if decision is not None else np.nan, 'p_id': proba[0],
            'p_safe': proba[1], 'p_danger': proba[2], 'regime': regime, 'jme': float(jme), 'moment_l': raw[0],
            'moment_r': raw[1], 'sent_l': sent[0], 'sent_r': sent[1], 'state': float(state), 'late_ticks': float(late)}


@dataclass
class Control:
    """The control loop's own state (control thread only)."""
    config: dict
    jmes: list[Jme]
    frames: npt.NDArray[np.float64]
    calibration_path: Path
    windows: queue.Queue
    converter: li.LiveConverter | None
    buffer: li.RingBuffer
    b: npt.NDArray
    a: npt.NDArray
    state: int
    zi: npt.NDArray = field(default_factory = lambda: np.zeros((2, 2)))          # (legs, filter order)
    calib: list = field(default_factory = list)
    raw: npt.NDArray = field(default_factory = lambda: np.zeros(2))              # filtered JME, N m/kg flexion-positive
    sent: npt.NDArray = field(default_factory = lambda: np.zeros(2))             # after the cutoff
    lab: lm.LabStream | None = None
    sample: int = 0
    late: int = 0
    calib_ticks: int = 0                                 # ticks since Calibrate (progress log)


def offer_window(windows: queue.Queue, item: object) -> None:
    """Replace whatever the awareness thread has not picked up yet: it only ever needs the newest window."""
    try:
        windows.get_nowait()
    except queue.Empty:
        pass
    windows.put_nowait(item)


def restart_stream(control: Control) -> None:
    """New calibration or stale inputs: empty the windows and the awareness smoothing, restart the filters."""
    control.buffer = li.RingBuffer(control.buffer.capacity)
    control.zi = np.zeros((2, 2))
    if control.converter is not None:
        control.converter.reset()
    if control.lab is not None:
        control.lab.reset()
    offer_window(control.windows, None)


def reset_control(control: Control) -> None:
    """The GUI's Reset: back to a fresh start with no dependency on anything before it. Deletes the saved
    calibration, drops the converter, empties every window and filter, zeroes the outputs; output is already off."""
    control.calibration_path.unlink(missing_ok = True)
    control.converter, control.state, control.calib = None, NOT_CALIBRATED, []
    control.raw, control.sent, control.sample, control.late = np.zeros(2), np.zeros(2), 0, 0
    restart_stream(control)
    log.info('reset: calibration deleted, streams and filters emptied, output off')


def finish_calibration(control: Control) -> None:
    """Standing samples -> calibration (tilt from gravity, mount's rotation about vertical); refused calibrations
    keep the previous one (if any)."""
    angle, acc = (np.stack([getattr(c, k) for c in control.calib]) for k in ('angle', 'acc'))  # (n, 2), (n, 2, 3)
    pelvis_acc = np.stack([c.pelvis[:3] for c in control.calib])                    # (n, 3)
    stand = np.zeros(len(control.calib), bool)
    stand[STAND_SKIP_TICKS:STAND_TICKS] = True
    try:
        mount = li.load_calibration(REPO / control.config['mount_reference'])
        calibration = li.build_standing_calibration(angle, acc, stand, mount, control.frames,
                                                    datetime.datetime.now().isoformat(timespec = 'seconds'), pelvis_acc,
                                                    li.build_nature_pelvis_frame(REPO / control.config['nature_frames']))
    except (ValueError, FloatingPointError, np.linalg.LinAlgError, OSError) as error:
        log.error('calibration refused: %s', error)
        control.state = ERROR
    else:
        li.save_calibration(calibration, control.calibration_path)
        control.converter, control.state = li.LiveConverter(calibration), READY
        restart_stream(control)
        log.info('calibration saved: %s; warnings %s', control.calibration_path.name, calibration.warnings or 'none')
    control.calib = []


def on_tick(control: Control, sample_in: LiveSample | None, shared: Shared) -> None:
    """One 100 Hz cycle; ``sample_in`` is None when an input frame is stale."""
    with shared.lock:
        jme_index, output_on, recalibrate = shared.jme, shared.output_on, shared.calibrate_requested
        reset, shared.calibrate_requested, shared.reset_requested = shared.reset_requested, False, False
        if recalibrate or control.state in (CALIB_STAND, CALIB_WALK):
            shared.output_on = output_on = False                                    # re-enable by hand after calibrating
        decision, decision_age_ms = shared.decision, 1e3 * (time.monotonic() - shared.decision_time)
    if reset:
        reset_control(control)
    if recalibrate:
        control.state, control.calib, control.calib_ticks = CALIB_STAND, [], 0
        log.info('calibration: stand still %.0f s', STAND_TICKS / TICK_HZ)

    if control.state in (CALIB_STAND, CALIB_WALK):
        if sample_in is not None:
            control.calib.append(sample_in)
        control.calib_ticks += 1
        if control.calib_ticks % TICK_HZ == 0:
            log.info('calibration: %d of %d still samples after %d ticks', len(control.calib), STAND_TICKS,
                     control.calib_ticks)
        if len(control.calib) >= STAND_TICKS:                                       # stand only: no walk bout
            finish_calibration(control)
    elif control.converter is not None:
        if sample_in is None:
            restart_stream(control)
        else:
            rows = li.to_bilateral(control.converter.push(sample_in.angle, sample_in.acc, sample_in.gyr),
                                   control.converter.push_pelvis(sample_in.pelvis))    # (k, 2, 22)
            control.buffer.push(rows)
            control.sample += len(rows)
            if control.lab is not None:
                control.lab.push(lm.build_lab_rows(sample_in.angle, sample_in.speed, sample_in.acc, sample_in.gyr,
                                                   sample_in.pelvis))
            jme = control.jmes[jme_index]
            if control.lab is not None and jme.lab and control.lab.ready():
                y = control.lab.predict()                                           # (2,)
            elif not jme.lab and control.buffer.count >= jme.window:
                y = run_jme(jme, control.buffer.latest(jme.window))                 # (2,)
            else:
                y = None
            if y is not None:
                raw = np.zeros(2)
                for leg in range(2):
                    out, control.zi[leg] = lfilter(control.b, control.a, y[leg:leg + 1], zi = control.zi[leg])
                    raw[leg] = out[0]
                control.raw = raw
            # one window per 50 ms, ending on the row before the newest: real samples land on even 200 Hz indices and
            # the offline windows (awareness_replay: ends 599 + 10 k) on the odd, interpolated ones
            if control.buffer.count > li.AWARENESS_WINDOW and control.sample % 10 == 1:
                rows = control.buffer.latest(li.AWARENESS_WINDOW + 1)[:-1].copy()   # (600, 2, 16)
                offer_window(control.windows, (rows, control.sample - 2))
        sticky_error = control.state == ERROR and not output_on
        control.state = ERROR if sticky_error else (OUTPUT_ON if output_on else READY)

    jme = control.jmes[jme_index]
    gate = (control.state == OUTPUT_ON and sample_in is not None and decision is not None
            and (not jme.lab or lm.pelvis_ok(sample_in.pelvis))
            and (not jme.pelvis or (lm.pelvis_ok(sample_in.pelvis) and control.converter.pelvis_rotation is not None))
            and decision_age_ms < control.config['decision_max_age_ms'] and decision.regime != control.config['cutoff_regime'])
    control.sent = control.raw if gate else np.zeros(2)


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__.split('\n')[0])
    parser.add_argument('--config', type = Path, default = REPO / 'deployment' / 'live_config.json')
    args = parser.parse_args()
    logging.basicConfig(level = logging.INFO, format = '%(asctime)s %(levelname)s %(message)s')
    config = load_config(args.config)
    version = (REPO / 'VERSION').read_text().split() if (REPO / 'VERSION').exists() else ['no VERSION']
    log.info('start: %s; config %s', ' '.join(version), json.dumps(config))   # what produced every number below
    # ponytail: no session file log; the STM32 SD card logs momentPredicted. Add a writer thread if u / regime per tick are needed offline.

    jmes, lab = [], None
    for entry in config['jmes']:
        if entry.get('kind') == 'lab':
            jme, lab = load_lab(entry, 'cuda')
        else:
            jme = load_jme(entry['name'], REPO / entry['run'])
        jmes.append(jme)
    runtime = ar.load_runtime(REPO, config['awareness_seed'])
    calibration_path = REPO / config['calibration_file']
    calibration = li.load_calibration(calibration_path) if calibration_path.exists() else None
    log.info('JMEs %s; awareness seed %d; calibration %s', [j.name for j in jmes], config['awareness_seed'],
             calibration.created if calibration else 'none (calibrate from the UI)')

    shared = Shared(jme = config['default_jme'])
    command_parser = bp.CommandParser()
    on_write = lambda data: handle_command(data, command_parser, shared, len(jmes))  # noqa: E731
    peripheral = (tl.TcpLink(config['tcp_host'], config['tcp_port'], on_write) if config['link'] == 'tcp'
                  else bpp.start_peripheral(on_write))                              # both: .publish(bytes)
    windows: queue.Queue = queue.Queue(maxsize = 1)
    threading.Thread(target = run_awareness, args = (runtime, windows, shared), name = 'awareness', daemon = True).start()

    b, a = butter(2, config['lowpass_hz'], fs = TICK_HZ)
    control = Control(config, jmes, li.build_nature_frames(REPO / config['nature_frames']), calibration_path, windows,
                      li.LiveConverter(calibration) if calibration else None,
                      li.RingBuffer(max(li.AWARENESS_WINDOW + 1, max(j.window for j in jmes))), b, a,
                      READY if calibration else NOT_CALIBRATED, lab = lab)
    latest: dict[int, bytes] = {}
    seen_tick: dict[int, int] = {}
    tick, t0 = 0, time.monotonic()
    filters = [{'can_id': i, 'can_mask': 0x7FF, 'extended': False} for i in INPUT_IDS]
    stale_ticks = 0
    for attempt in itertools.count():                                               # reopen CAN when inputs go stale
        try:
            with can.Bus(channel = config['can_channel'], interface = 'socketcan', can_filters = filters) as bus:
                log.info('listening on %s (open %d)', config['can_channel'], attempt)
                for msg in bus:                                                     # the service loop: one CAN frame each
                    latest[msg.arbitration_id] = bytes(msg.data)
                    seen_tick[msg.arbitration_id] = tick
                    if msg.arbitration_id == TICK_ID:
                        start = time.perf_counter()
                        tick += 1
                        fresh = (len(seen_tick) == len(INPUT_IDS)
                                 and min(seen_tick.values()) >= tick - 1 - config['input_max_age_ticks'])
                        stale_ticks = 0 if fresh else stale_ticks + 1
                        if stale_ticks and stale_ticks % TICK_HZ == 0:                  # once a second while stale
                            log.warning('stale inputs (ticks since seen): %s',
                                        {hex(i): tick - seen_tick.get(i, -1) for i in INPUT_IDS
                                         if seen_tick.get(i, -1) < tick - 1 - config['input_max_age_ticks']})
                        on_tick(control, get_sample(latest) if fresh else None, shared)
                        if control.converter is not None or control.state in (CALIB_STAND, CALIB_WALK):
                            send_moments(bus, config['output_sign'] * control.sent)
                        control.late += time.perf_counter() - start > 1.0 / TICK_HZ
                        if tick % config['status_every_ticks'] == 0:
                            peripheral.publish(bp.pack_status(build_status(t0, shared, control.state, control.raw,
                                                                           control.sent, control.late)))
                        if stale_ticks >= REOPEN_STALE_TICKS:
                            break
        except (can.CanError, OSError) as error:                                    # can1 gone (adapter replug)
            log.warning('CAN error (%s); retrying in 1 s', error)
            time.sleep(1.0)
        log.warning('reopening %s; inputs forgotten', config['can_channel'])
        latest.clear()
        seen_tick.clear()
        stale_ticks = 0

if __name__ == '__main__':
    main()

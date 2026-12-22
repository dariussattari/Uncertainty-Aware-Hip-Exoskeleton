"""On the Jetson: the live controller. Lab-exo CAN in -> Nature-frame inputs -> the selected JME every 10 ms and the
awareness layer every 50 ms -> hard cutoff -> hip commands to the STM32 on CAN; status and commands over Bluetooth LE.

    ~/venvs/hipexo/bin/python deployment/live_runtime.py [--config deployment/live_config.json]

Threads: control (this one: CAN, calibration, conversion, JME, output), awareness (latest 3 s window only, so it never
falls behind; it also runs the sign monitor ``live_inputs.check_motion``), trace writer (the per-tick session CSV),
Bluetooth (``ble_peripheral``'s GLib loop: commands set flags, status goes out every 100 ms).

Inputs (``live_config.json``, the firmware relays them onto the Jetson's bus at 100 Hz, phases 1/5/7):
0x211 / 0x212 left / right motor [speed ERPM, position deg], 0x213-0x215 pelvis [accX accY] [accZ gyroX]
[gyroY gyroZ] (zeros without a pelvis IMU), 0x313-0x316 / 0x513-0x516 thigh [accX accY] [accZ] [gyroX gyroY] [gyroZ],
big-endian float32. A 100 Hz tick is the arrival of 0x516, the last frame of each cycle. Optional feedback (firmware
mode 2 only, not part of input freshness): 0x216 / 0x217 left / right [torqueMeasured, torqueApplied] N m float32 BE,
0x218 [uint32 timeMsecCounter, uint32 status] BE.

Models (``jmes`` in the config, switchable from the UI): our JMEs as TensorRT engines on the Nature-frame inputs, and
the Lab Model (``kind: lab``, ``live_lab_model``) on the raw frames; it reads the pelvis IMU, so it is cut off (0)
while the pelvis accelerometer does not read gravity.

Output, 100 Hz, 0x615 / 0x616, depends on ``firmware_mode`` (one 10 Hz filter is ever in the command path):
- mode 1 (the lab mapping in moment_control.c, the default): the selected JME, N m/kg, 10 Hz low-passed here, times
  ``output_sign`` = -1 (the firmware takes ``momentPredicted >= 0`` as flexion and was run with the extension-positive
  Lab Model; D09). The firmware then normalizes, shapes, scales by its BLE weight and clamps.
Awareness gain (``apply_uncertainty`` in the config, the GUI's SET_AWARENESS; a switch turns the output off): when on,
the command is scaled by ``awareness.get_assistance(u)`` (1 below the first cutoff, a linear ramp to ``jme_floor``,
0 from the second) in BOTH modes: mode 1 scales the N m/kg it sends (the firmware's stride-peak ceiling follows a
lower gain at once and a higher one over its 3-stride average), mode 2 scales inside the law. Off: gain 1. The hard
cutoff below applies either way.
- mode 2 (Jetson torque passthrough, not in the firmware yet): N m from ``control_law.compute_command`` (the paper's
  law: total - measured torque, x 20%, x the awareness gain, delay, 10 Hz, clamp to ``torque_limits_nm``), ``output_sign`` = +1. Refused
  until 0x216 / 0x217 feedback arrives ('firmware mode mismatch'); ``load_config`` refuses it without
  ``body_mass_kg`` and ``signs_verified``.
CHECK THE MOTOR DIRECTION ON THE BENCH BEFORE ANYONE WEARS IT.

Hard cutoff: 0 is sent unless output is on (UI; off at start and after every calibration), the input frames are fresh,
the selected model has a full window (and, for the Lab Model, a live pelvis IMU), the awareness decision is fresh
(< ``decision_max_age_ms``), its regime is not ``cutoff_regime`` (OOD-dangerous), and the sign monitor has seen
walking confirm the hip angle sign and the IMU heading since the last calibration. No decision (warm-up, standing
still: undefined rhythm features) therefore means 0.

Calibration (D12; ``live_inputs.resolve_calibration`` picks it per selected model, the trace's ``calib_kind``):
- models without a pelvis IMU: the fixed thigh transform (``fixed_thigh_transform``). Hip angle: before any Calibrate
  the board's power-on zero reads ``nature_standing_deg`` ('Power-on zero'); after one, the wearer's standing angle
  does ('Standing').
- pelvis models: the per-person rotations of Calibrate ('Standing + per-person IMU'); no output until one exists.
Calibrate (UI): stand still 5 s. It always saves the standing angle and, when the IMU checks pass, the per-person
rotations (``live_inputs.build_standing_calibration``: up from gravity, heading from the mount reference). Refused only
when a hip moved more than 10 deg or no samples arrived; the trace's ``calib_result`` says why (the GUI's banner).
Saved and reloaded at start, deleted once 0x218 shows the other exo (``angle_sign``).

Every tick leaves one ``ble_protocol.TRACE_FIELDS`` row: to the session CSV (writer thread, ``session_dir``) and, 10 at
a time, to the GUI as a 0x22 frame. ``data_processing/python/deployed_replay.py`` runs ``on_tick`` on an SD log and
writes the same rows offline.
"""
import argparse
from collections.abc import Callable
import csv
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
import control_law as cl  # noqa: E402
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
FEEDBACK_IDS = (0x216, 0x217)                            # left, right [torqueMeasured, torqueApplied] N m (mode 2)
CLOCK_ID = 0x218                                         # [uint32 timeMsecCounter, uint32 status]
LISTEN_IDS = INPUT_IDS + FEEDBACK_IDS + (CLOCK_ID,)      # feedback is optional: not part of input freshness
TICK_ID = 0x516
REOPEN_STALE_TICKS = 2 * TICK_HZ                         # 2 s of stale inputs -> fresh CAN socket
OUTPUT_IDS = (0x615, 0x616)
SOURCE_ID = 0x617                                        # uint8 torque source for the board: the GUI's firmware mode
SOURCE_EVERY_TICKS = 10                                  # resend at 10 Hz while the board reports another source
STAND_TICKS, STAND_SKIP_TICKS = int((li.STAND_S + 1) * TICK_HZ), TICK_HZ   # 5 s still, the first 1 s dropped
CALIB_TIMEOUT_TICKS = 2 * STAND_TICKS                    # Calibrate gives up after 10 s (stale inputs)
CALIB_STAND, CALIB_WALK = 1, 2                           # ble_protocol.STATES indices
NOT_CALIBRATED, READY, OUTPUT_ON, ERROR = 0, 3, 4, 5
MOMENT_LABELS = ('total', 'bio', 'unknown')              # what a JME's training label is (control_law step 1)
CONTROL_LAWS = ('nature', 'scirob')                       # subtract measured torque from a total JME, or scale it as is
OUTPUT_SIGN = {1: -1.0, 2: 1.0}                          # firmware_mode -> output_sign (derived, never configured)
TRACE_QUEUE = 2000                                       # rows the writer may lag behind (20 s) before rows drop


@dataclass(frozen = True)
class Jme:
    name: str
    runner: Callable[[torch.Tensor], torch.Tensor] | None   # (2, C, W) -> (2, 1); None for the Lab Model
    cols: list[int]                                      # into live_inputs.CHANNELS
    sign: npt.NDArray[np.float32]                        # (C, 1) left-leg mirroring
    window: int
    lab: bool = False
    pelvis: bool = False                                 # reads the pelvis IMU: needs it live and calibrated
    moment_label: str = 'unknown'                        # MOMENT_LABELS: 'total' subtracts measured torque (mode 2)


@dataclass(frozen = True)
class LiveSample:
    """One 100 Hz cycle of inputs, firmware units; legs (left, right)."""
    angle: npt.NDArray                                   # (2,) deg, firmware sign
    speed: npt.NDArray                                   # (2,) ERPM
    acc: npt.NDArray                                     # (2, 3) m/s^2
    gyr: npt.NDArray                                     # (2, 3) rad/s
    pelvis: npt.NDArray                                  # (6,) accel m/s^2, gyro rad/s


@dataclass(frozen = True)
class Feedback:
    """The firmware's mode-2 feedback of the last cycle (0x216-0x218), firmware sign."""
    measured: npt.NDArray                                # (2,) torqueMeasured N m
    applied: npt.NDArray                                 # (2,) torque actually commanded (post-gate, rate-limited) N m
    stm_time_ms: float                                   # the SD log's timeMsecCounter; NaN without 0x218
    status: float                                        # firmware status word; NaN without 0x218


@dataclass
class Shared:
    """State crossing threads; every access holds ``lock``."""
    lock: threading.Lock = field(default_factory = threading.Lock)
    jme: int = 0
    output_on: bool = False
    calibrate_requested: bool = False
    reset_requested: bool = False
    law: str | None = None                               # SET_LAW from the GUI; None: the config's control_law
    mode: int | None = None                              # SET_MODE from the GUI, until the control loop applies it
    apply_u: bool | None = None                          # SET_AWARENESS from the GUI, until the control loop applies it
    mass_kg: float | None = None                         # SET_MASS from the GUI, until the control loop applies it
    decision: ar.Decision | None = None
    decision_time: float = -1.0                          # time.monotonic() of the decision
    decision_end: int = -1                               # 200 Hz sample the decision's window ends on
    sign_check: str = 'pending'                          # live_inputs.SIGN_CHECKS; 'ok' needed for any output
    generation: int = 0                                  # calibration count: stale windows cannot set sign_check
    now: Callable[[], float] = time.monotonic            # the clock of decision ages (a simulated one offline)


def load_config(path: Path) -> dict:
    """``live_config.json``, checked; adds the derived ``output_sign``."""
    config = json.loads(path.read_text())
    if not 0 <= config['default_jme'] < len(config['jmes']) or config['cutoff_regime'] not in aw.REGIMES:
        raise ValueError(f'{path}: default_jme out of range or cutoff_regime not in {aw.REGIMES}')
    if config['link'] not in ('tcp', 'ble'):
        raise ValueError(f'{path}: link must be "tcp" (USB-C network) or "ble"')
    if 'output_sign' in config:
        raise ValueError(f'{path}: output_sign is derived from firmware_mode (1: -1, 2: +1); remove it')
    signs = config['angle_sign']
    if (config['firmware_mode'] not in OUTPUT_SIGN or not isinstance(signs, dict) or set(signs) != set(li.MOTOR_ID_SETS)
            or any(v not in (-1.0, 1.0) for v in signs.values())):
        raise ValueError(f'{path}: firmware_mode must be 1 or 2 and angle_sign {{"1,2": +-1, "0,1": +-1}} (per exo)')
    if config['control_law'] not in CONTROL_LAWS:
        raise ValueError(f'{path}: control_law must be one of {CONTROL_LAWS}')
    bad = [j['name'] for j in config['jmes'] if j.get('moment_label') not in MOMENT_LABELS]
    if bad:
        raise ValueError(f'{path}: moment_label must be one of {MOMENT_LABELS} for {bad}')
    lo, hi = config['torque_limits_nm']
    if not lo < 0.0 < hi:
        raise ValueError(f'{path}: torque_limits_nm must be [extension < 0, flexion > 0] N m, got {[lo, hi]}')
    if config['firmware_mode'] == 2 and not (config['body_mass_kg'] and config['signs_verified']):
        raise ValueError(f'{path}: firmware mode 2 needs body_mass_kg and a signs_verified date (bench sign session)')
    config['output_sign'] = OUTPUT_SIGN[config['firmware_mode']]
    return config


def load_jme(name: str, run: Path, moment_label: str = 'unknown') -> Jme:
    """One JME's TensorRT engine (built and checked by moment_engine.py) and its input contract."""
    spec = json.loads((run / 'moment.json').read_text())
    channels = spec['input']['channels']
    if spec['engine'] != 'moment.engine' or spec['input']['rate_hz'] != li.RATE_HZ:
        raise ValueError(f'{run}: expected moment.engine at {li.RATE_HZ} Hz, got {spec["engine"]} at {spec["input"]["rate_hz"]}')
    sign = mm.get_left_sign(channels)[:, None]                                     # (C, 1)
    if sign.ravel().tolist() != [-1.0 if c in spec['input']['left_leg_negate'] else 1.0 for c in channels]:
        raise ValueError(f'{run}: mirroring rule disagrees with moment.json')
    return Jme(name, me.EngineRunner(run / 'moment.engine'), [li.CHANNELS.index(c) for c in channels], sign,
               spec['input']['window_samples'], pelvis = any(c in li.PELVIS6 for c in channels),
               moment_label = moment_label)


@torch.inference_mode()
def run_jme(jme: Jme, rows: npt.NDArray[np.float32], device: str) -> npt.NDArray[np.float64]:
    """The last ``jme.window`` rows (W, 2, 22) -> (2,) N m/kg flexion-positive, legs (left, right)."""
    w = rows[:, :, jme.cols].transpose(1, 2, 0).copy()                              # (W, 2, C) -> (2, C, W)
    w[0] *= jme.sign                                                                # mirror the left leg
    y = jme.runner(torch.from_numpy(w).to(device))[:, 0].cpu().numpy().astype(np.float64)   # (2,)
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


def get_feedback(latest: dict[int, bytes], seen_tick: dict[int, int], tick: int, max_age: int) -> Feedback | None:
    """The firmware's mode-2 feedback when both torque frames are fresh, else None (mode 1 never sends them)."""
    is_fresh = lambda i: seen_tick.get(i, -10 ** 9) >= tick - 1 - max_age            # noqa: E731
    feedback = None
    if all(is_fresh(i) for i in FEEDBACK_IDS):
        torques = np.array([decode(latest[i])[:2] for i in FEEDBACK_IDS])              # (2, 2) [measured, applied]
        clock = (struct.unpack('>II', latest[CLOCK_ID][:8]) if is_fresh(CLOCK_ID) and len(latest[CLOCK_ID]) >= 8
                 else (np.nan, np.nan))
        feedback = Feedback(torques[:, 0], torques[:, 1], float(clock[0]), float(clock[1]))
    return feedback


def load_lab(entry: dict, device: str) -> tuple[Jme, lm.LabStream]:
    """The Lab Model entry of the config -> its menu entry and its stream."""
    engine = (REPO / entry['weights']).with_name('lab.engine')                       # built by lab_engine.py
    if not engine.exists():
        raise FileNotFoundError(f'{engine} is missing: run deployment/lab_engine.py (PyTorch alone is ~8.8 ms a call)')
    model = me.EngineRunner(engine)                                                 # (2, 14, 186) cuda -> (2, 1)
    scaler = np.load(REPO / entry['scaler'])
    return (Jme(entry['name'], None, [], np.ones((1, 1), np.float32), lm.LAB_SEQ, lab = True,
                moment_label = entry.get('moment_label', 'unknown')),
            lm.LabStream(model, scaler['mean'], scaler['scale'], device))


def send_moments(bus: can.BusABC, moments: npt.NDArray) -> None:
    """(2,) in the firmware's sign and units (mode 1 N m/kg, mode 2 N m) -> 0x615 / 0x616, float32 big-endian in
    bytes 0-3 (can_rx_callback.c)."""
    for can_id, m in zip(OUTPUT_IDS, moments):
        bus.send(can.Message(arbitration_id = can_id, data = struct.pack('>f', float(m)), is_extended_id = False), timeout = 0.005)


def send_source(bus: can.BusABC, mode: int) -> None:
    """The firmware mode as the board's torque source (0x617, firmware JETSON_SOURCE_ID): applied only while the
    board's control is off (switch and lab-app remote), as BLE header 8; 0x218 bits 24-27 confirm it."""
    bus.send(can.Message(arbitration_id = SOURCE_ID, data = bytes([mode]), is_extended_id = False), timeout = 0.005)


def update_sign_check(previous: str, result: str) -> str:
    """The sign monitor's state: a failure sticks until recalibration; 'pending' keeps the previous state."""
    failed = previous not in ('pending', 'ok')
    return previous if failed or result == 'pending' else result


def step_awareness(runtime: ar.AwarenessRuntime, item: tuple | None, shared: Shared) -> None:
    """One queued item: (window (600, 2, 22), end sample, standing deg (2,), calibration generation), or None to reset
    the smoothing (stream restart). Decision and sign monitor into ``shared``."""
    decision, check, end, generation = None, None, -1, -1
    if item is None:
        runtime.reset()
    else:
        rows, end, standing, generation = item
        signals, features = li.build_awareness_inputs(rows)
        if np.isfinite(features).all():
            decision = runtime.step(signals, features, end)
        check = li.check_motion(rows, standing)
    with shared.lock:
        shared.decision, shared.decision_time = decision, shared.now()
        shared.decision_end = end if decision is not None else -1
        if check is not None and generation == shared.generation:
            shared.sign_check = update_sign_check(shared.sign_check, check)


def run_awareness(runtime: ar.AwarenessRuntime, windows: queue.Queue, shared: Shared) -> None:
    """Awareness thread: one decision per queued window (``step_awareness``)."""
    for item in iter(windows.get, 'stop'):
        step_awareness(runtime, item, shared)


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
            elif command.header == bp.SET_LAW and int(command.values[0]) in range(len(CONTROL_LAWS)):
                shared.law, shared.output_on = CONTROL_LAWS[int(command.values[0])], False   # a switch turns it off
            elif command.header == bp.SET_MODE and int(command.values[0]) in OUTPUT_SIGN:
                shared.mode, shared.output_on = int(command.values[0]), False        # a switch turns the output off
            elif command.header == bp.SET_AWARENESS:
                shared.apply_u, shared.output_on = command.values[0] >= 0.5, False   # a switch turns the output off
            elif command.header == bp.SET_MASS and bp.MASS_RANGE_KG[0] <= command.values[0] <= bp.MASS_RANGE_KG[1]:
                shared.mass_kg, shared.output_on = float(command.values[0]), False   # a new mass turns the output off
            elif command.header == bp.SET_OUTPUT:
                shared.output_on = command.values[0] >= 0.5
            else:
                known = False
        log.info('%s command 0x%02x %.0f', 'applied' if known else 'ignored', command.header, command.values[0])


def build_status(t0: float, shared: Shared, state: int, raw: npt.NDArray, sent: npt.NDArray, late: int,
                 max_age_ms: float) -> dict[str, float]:
    """The legacy 0x21 status: ``moment_*`` the 10 Hz low-passed JME, ``sent_*`` the command (mode 1: the same N m/kg
    after the cutoff; mode 2: N m). u and regime only while the decision is fresh (``decision_max_age_ms``)."""
    with shared.lock:
        decision, jme, age_ms = shared.decision, shared.jme, 1e3 * (shared.now() - shared.decision_time)
    fresh = decision is not None and age_ms < max_age_ms
    proba = decision.proba if fresh else np.full(3, np.nan)
    regime = float(aw.REGIMES.index(decision.regime)) if fresh else bp.NO_REGIME
    return {'t_s': time.monotonic() - t0, 'u': decision.u if fresh else np.nan, 'p_id': proba[0],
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
    zi: npt.NDArray = field(default_factory = lambda: np.zeros((2, 2)))          # (legs, filter order), mode-1 filter
    calib: list = field(default_factory = list)
    raw: npt.NDArray = field(default_factory = lambda: np.zeros(2))              # filtered JME, N m/kg flexion-positive
    sent: npt.NDArray = field(default_factory = lambda: np.zeros(2))             # the command before output_sign
    lab: lm.LabStream | None = None
    sample: int = 0
    late: int = 0
    calib_ticks: int = 0                                 # ticks since Calibrate (progress log)
    device: str = 'cuda'                                 # where run_jme puts the window (the engines read CUDA)
    calibration: li.Calibration | None = None            # the one the converter was built from
    cutoffs: tuple[float, float] = (np.inf, np.inf)      # the awareness seed's u cutoffs (gain ramp, mode 2)
    jme_index: int = -1                                  # the JME of the previous tick: a switch resets the outputs
    jme_raw: npt.NDArray = field(default_factory = lambda: np.full(2, np.nan))   # this tick's JME, unfiltered; NaN: none
    bio: npt.NDArray = field(default_factory = lambda: np.full(2, np.nan))       # mode 2: N m into the scale
    motor_ids: str | None = None                         # the exo the firmware detected (li.get_motor_ids), sets angle_sign
    gain: float = 0.0                                    # the assistance share actually applied this tick
    u: float = np.nan                                    # the fresh decision's u, NaN when none
    regime: float = bp.NO_REGIME
    decision_end: int = -1
    sign_check: str = 'pending'
    law_zi: npt.NDArray | None = None                    # control_law filter state (order, 2)
    law_delay: npt.NDArray | None = None                 # control_law delay line (delay_ticks, 2)
    feedback: Feedback | None = None
    board_source: float = np.nan                         # the torque source the firmware reports (0x218), NaN: none
    fixed: li.Calibration | None = None                  # the fixed thigh transform; None (offline replays): the
                                                         # calibration given at construction is used as is
    standing: li.Calibration | None = None               # the saved Calibrate result (``calibration``: the one in use)
    calib_kind: int = 0                                  # li.CALIB_KINDS of ``calibration``
    calib_result: int = 0                                # li.CALIB_RESULTS of the last Calibrate
    calib_key: tuple | None = None                       # what ``calibration`` was resolved from (apply_calibration)


def sync_source(control: Control, tick: int, send: Callable[[int], None]) -> None:
    """While the board reports (0x218) a torque source other than the firmware mode, ``send`` the mode at 10 Hz
    until it confirms; the board takes it only with its control off, so a warning every 10 s says why it hasn't.
    Nothing is sent while the board's source is unknown (no 0x218)."""
    mode = control.config['firmware_mode']
    mismatch = bool(np.isfinite(control.board_source)) and control.board_source != mode
    if mismatch and tick % SOURCE_EVERY_TICKS == 0:
        send(mode)
    if mismatch and tick % (10 * TICK_HZ) == 0:
        log.warning('board on torque source %.0f, asking for %d: it switches only with its control off (switch and '
                    'lab-app remote)', control.board_source, mode)


def is_window_due(sample: int, n_new: int) -> bool:
    """True when the 200 Hz count crossed a ...1 boundary with this tick's ``n_new`` rows: exactly sample % 10 == 1 while
    it steps by 2 from odd (the offline window ends), and still every 10 samples after a stale tick steps it by 1 or 3
    (``sample % 10 == 1`` alone then never holds again: no window, no u for the rest of the session, 2026-12-09)."""
    return (sample - 1) // 10 > (sample - n_new - 1) // 10


def offer_window(windows: queue.Queue, item: object) -> None:
    """Replace whatever the awareness thread has not picked up yet: it only ever needs the newest window."""
    try:
        windows.get_nowait()
    except queue.Empty:
        pass
    windows.put_nowait(item)


def reset_outputs(control: Control) -> None:
    """Every output and filter back to a fresh start (stream restart, JME switch): nothing carries over."""
    control.zi = np.zeros((2, 2))
    control.raw, control.sent = np.zeros(2), np.zeros(2)
    control.jme_raw, control.bio = np.full(2, np.nan), np.full(2, np.nan)
    b, a, delay_ticks = cl.build_law(control.config)
    control.law_zi, control.law_delay = cl.build_state(b, a, delay_ticks)


def restart_stream(control: Control) -> None:
    """New calibration or stale inputs: empty the windows and the awareness smoothing, restart the filters."""
    control.buffer = li.RingBuffer(control.buffer.capacity)
    reset_outputs(control)
    if control.converter is not None:
        control.converter.reset()
    if control.lab is not None:
        control.lab.reset()
    offer_window(control.windows, None)


def reset_sign_check(shared: Shared) -> None:
    """A new calibration (or Reset): the sign monitor starts over; windows of the old one can no longer set it."""
    with shared.lock:
        shared.sign_check, shared.generation = 'pending', shared.generation + 1


def reset_control(control: Control, shared: Shared) -> None:
    """The GUI's Reset: back to a fresh start with no dependency on anything before it. Deletes the saved
    calibration, drops the converter, empties every window and filter, zeroes the outputs; output is already off."""
    control.calibration_path.unlink(missing_ok = True)
    control.converter, control.calibration, control.state, control.calib = None, None, NOT_CALIBRATED, []
    control.standing, control.calib_kind, control.calib_result, control.calib_key = None, 0, 0, None
    control.sample, control.late = 0, 0
    restart_stream(control)
    reset_sign_check(shared)
    log.info('reset: calibration deleted, streams and filters emptied, output off')


def apply_calibration(control: Control, shared: Shared, jme: Jme) -> None:
    """The calibration the selected model runs on (``li.resolve_calibration``), rebuilt only when what it follows
    changed: the model's kind (pelvis or not), the saved Calibrate result, the exo. A change restarts the stream and
    the sign monitor; none available (a pelvis model before a full Calibrate, or the exo unknown) turns the output off."""
    sign = (float(control.config['angle_sign'][control.motor_ids]) if control.motor_ids in li.MOTOR_ID_SETS else None)
    key = (jme.pelvis, control.standing.created if control.standing is not None else None, sign)
    if control.fixed is not None and key != control.calib_key:
        calibration, kind = li.resolve_calibration(control.standing, control.fixed, jme.pelvis, sign,
                                                   np.asarray(control.config['nature_standing_deg'], np.float64))
        control.calib_key, control.calibration, control.calib_kind = key, calibration, kind
        control.converter = li.LiveConverter(calibration) if calibration is not None else None
        calibrating = control.state in (CALIB_STAND, CALIB_WALK)
        if calibration is None:
            with shared.lock:
                shared.output_on = False
            control.state = control.state if calibrating else NOT_CALIBRATED
        elif not calibrating:
            control.state = READY if control.state == NOT_CALIBRATED else control.state
        restart_stream(control)
        reset_sign_check(shared)
        log.info('calibration in use for %s: %s%s', jme.name, li.CALIB_KINDS[kind],
                 '' if calibration is None else f'; hip angle zero {np.round(li.get_angle_zero(calibration), 2)} deg')
    if control.fixed is not None and control.converter is None:
        with shared.lock:                                                           # an Output click with nothing to run
            shared.output_on = False                                                # on must not arm the next model


def refuse_calibration(control: Control, code: int, why: str) -> None:
    """A Calibrate that saved nothing: the previous calibration (if any) stays; the GUI's banner shows ``code``. The
    stream restarts: no rows were converted while calibrating, so no window may span that gap."""
    log.error('calibration refused: %s', why)
    control.state, control.calib_result, control.calib = ERROR, code, []
    restart_stream(control)


def finish_calibration(control: Control, shared: Shared) -> None:
    """Standing samples -> the saved Calibrate result: the per-person calibration (tilt from gravity, the mount's
    rotation about vertical, the standing angle), or, when only its IMU part fails, the standing angle alone on the
    fixed transform (the pelvis models then stay blocked). Refused (the previous one, if any, stays): a hip moved, too
    few samples, the exo unknown."""
    angle, acc = (np.stack([getattr(c, k) for c in control.calib]) for k in ('angle', 'acc'))  # (n, 2), (n, 2, 3)
    pelvis_acc = np.stack([c.pelvis[:3] for c in control.calib])                    # (n, 3)
    stand = np.zeros(len(control.calib), bool)
    stand[STAND_SKIP_TICKS:STAND_TICKS] = True
    created = datetime.datetime.now().isoformat(timespec = 'seconds')
    target = np.asarray(control.config['nature_standing_deg'], np.float64)           # (2,)
    calibration = None
    try:
        sign = li.get_angle_sign(None, control.config, motor_ids = control.motor_ids)
        li.get_standing_angle(angle, stand, sign)                                    # the refusals, before the IMUs
        try:
            calibration = li.build_standing_calibration(
                angle, acc, stand, li.load_calibration(REPO / control.config['mount_reference']), control.frames, created,
                pelvis_acc, li.build_nature_pelvis_frame(REPO / control.config['nature_frames']), angle_sign = sign,
                standing_range_deg = None, zero_angle = control.config['zero_hip_angle'], standing_target_deg = target)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError, OSError) as error:
            if control.fixed is None:
                raise
            log.error('calibration: IMU part failed, standing angle kept: %s', error)
            calibration = li.build_angle_calibration(angle, stand, control.fixed, created, angle_sign = sign,
                                                     standing_target_deg = target,
                                                     imu_result = getattr(error, 'code', li.CALIB_IMU_OTHER))
    except li.CalibrationError as error:
        refuse_calibration(control, error.code, str(error))
    except (ValueError, FloatingPointError, np.linalg.LinAlgError, OSError) as error:
        refuse_calibration(control, li.CALIB_NO_EXO if control.motor_ids is None else li.CALIB_IMU_OTHER, str(error))
    if calibration is not None:
        li.save_calibration(calibration, control.calibration_path)
        control.standing, control.calib_result, control.calib_key = calibration, calibration.imu_result, None
        if control.fixed is None:                                                    # offline: used as is
            control.converter, control.calibration = li.LiveConverter(calibration), calibration
            restart_stream(control)
            reset_sign_check(shared)
        control.state = READY
        log.info('calibration saved: %s; standing %s deg; IMU part: %s; warnings %s', control.calibration_path.name,
                 np.round(calibration.standing_deg, 1), li.CALIB_RESULTS[calibration.imu_result],
                 calibration.warnings or 'none')
    control.calib = []


def set_mode(control: Control, mode: int) -> None:
    """The GUI's SET_MODE (it turned the output off): firmware mode and its output_sign, outputs restarted; mode 2 is refused
    without ``body_mass_kg`` and ``signs_verified``, as ``load_config`` refuses it. The board must be switched to the
    same torque source (lab BLE header 8) or the output gate refuses ('firmware mode mismatch')."""
    config = control.config
    if mode == 2 and not (config['body_mass_kg'] and config['signs_verified']):
        log.error('firmware mode 2 refused: needs body_mass_kg and a signs_verified date (bench sign session)')
    else:
        config['firmware_mode'], config['output_sign'] = mode, OUTPUT_SIGN[mode]
        reset_outputs(control)
        log.info('firmware mode %d (output_sign %+.0f)', mode, config['output_sign'])


def on_tick(control: Control, sample_in: LiveSample | None, shared: Shared, feedback: Feedback | None = None) -> None:
    """One 100 Hz cycle; ``sample_in`` is None when an input frame is stale; ``feedback`` the firmware's mode-2
    feedback (None in mode 1 or when stale)."""
    with shared.lock:
        mode_request, shared.mode = shared.mode, None
        apply_request, shared.apply_u = shared.apply_u, None
        mass_request, shared.mass_kg = shared.mass_kg, None
    if mass_request is not None and mass_request != control.config['body_mass_kg']:
        log.info('body mass %.1f -> %.1f kg (mode 2: N m = N m/kg x mass)', control.config['body_mass_kg'] or np.nan,
                 mass_request)
        control.config['body_mass_kg'] = mass_request
        reset_outputs(control)                                                  # the law's filter holds N m of the old mass
    if apply_request is not None and apply_request != control.config['apply_uncertainty']:
        control.config['apply_uncertainty'] = apply_request
        log.info('awareness gain %s the command', 'scales' if apply_request else 'no longer scales')
    if mode_request is not None and mode_request != control.config['firmware_mode']:
        set_mode(control, mode_request)
    mode = control.config['firmware_mode']
    with shared.lock:
        jme_index, output_on, recalibrate = shared.jme, shared.output_on, shared.calibrate_requested
        reset, shared.calibrate_requested, shared.reset_requested = shared.reset_requested, False, False
        if recalibrate or control.state in (CALIB_STAND, CALIB_WALK):
            shared.output_on = output_on = False                                    # re-enable by hand after calibrating
        # the firmware reports its torqueSourceMode in bits 24-31 of 0x218's status word: it must match ours, and
        # mode 2 needs it (frames alone do not tell the modes apart: the draft firmware sends them in mode 1 too)
        reported = ((int(feedback.status) >> 24) & 0xF if feedback is not None and np.isfinite(feedback.status)
                    else None)
        ids = li.get_motor_ids(feedback.status) if feedback is not None else None
        saved = control.standing if control.fixed is not None else control.calibration
        exo_changed = ids is not None and ids != control.motor_ids and saved is not None \
            and saved.angle_sign != li.get_angle_sign(None, control.config, motor_ids = ids)
        if exo_changed:
            shared.output_on = output_on = False                                    # a calibration of the other exo
        refused = output_on and (reported != mode if (mode == 2 or reported is not None) else False)
        if refused:
            shared.output_on = output_on = False
        decision, decision_age_ms = shared.decision, 1e3 * (shared.now() - shared.decision_time)
        decision_end, sign_check, law = shared.decision_end, shared.sign_check, shared.law
    if refused:
        log.error('output refused: firmware mode mismatch (configured %d, firmware reports %s)', mode, reported)
    control.feedback, control.sign_check = feedback, sign_check
    control.board_source = float(reported) if reported is not None else np.nan
    if ids is not None and ids != control.motor_ids:
        log.info('exo: motor IDs %s, angle_sign %+.0f', ids, li.get_angle_sign(None, control.config, motor_ids = ids))
        control.motor_ids = ids
    if exo_changed:
        log.warning('the calibration was made with the other angle_sign (other exo): deleted, calibrate again')
        reset_control(control, shared)
    control.config['control_law'] = law or control.config['control_law']
    if reset:
        reset_control(control, shared)
    if recalibrate:
        control.state, control.calib, control.calib_ticks = CALIB_STAND, [], 0
        log.info('calibration: stand still %.0f s', STAND_TICKS / TICK_HZ)
    if jme_index != control.jme_index:                                              # JME switch: nothing carries over
        reset_outputs(control)
        control.jme_index = jme_index
    jme = control.jmes[jme_index]
    apply_calibration(control, shared, jme)
    with shared.lock:
        output_on = shared.output_on                                                # off when no calibration applies
    fresh_decision = decision is not None and decision_age_ms < control.config['decision_max_age_ms']
    control.u = decision.u if fresh_decision else np.nan
    control.regime = float(aw.REGIMES.index(decision.regime)) if fresh_decision else bp.NO_REGIME
    control.decision_end = decision_end if fresh_decision else -1
    control.jme_raw = np.full(2, np.nan)

    y = None
    if control.state in (CALIB_STAND, CALIB_WALK):
        if sample_in is not None:
            control.calib.append(sample_in)
        control.calib_ticks += 1
        if control.calib_ticks % TICK_HZ == 0:
            log.info('calibration: %d of %d still samples after %d ticks', len(control.calib), STAND_TICKS,
                     control.calib_ticks)
        if len(control.calib) >= STAND_TICKS:                                       # stand only: no walk bout
            finish_calibration(control, shared)
            apply_calibration(control, shared, jme)
        elif control.calib_ticks >= CALIB_TIMEOUT_TICKS:
            refuse_calibration(control, li.CALIB_NO_DATA, f'{len(control.calib)} fresh samples in {control.calib_ticks} ticks')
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
                                                   sample_in.pelvis, control.converter.angle_sign))
            if control.lab is not None and jme.lab and control.lab.ready():
                y = control.lab.predict()                                           # (2,)
            elif not jme.lab and control.buffer.count >= jme.window:
                y = run_jme(jme, control.buffer.latest(jme.window), control.device)  # (2,)
            if y is not None:
                control.jme_raw = y
                raw = np.zeros(2)
                for leg in range(2):                                                # mode 1's (and 0x21's) 10 Hz filter
                    out, control.zi[leg] = lfilter(control.b, control.a, y[leg:leg + 1], zi = control.zi[leg])
                    raw[leg] = out[0]
                control.raw = raw
            # one window per 50 ms, ending on the row before the newest: real samples land on even 200 Hz indices and
            # the offline windows (awareness_replay: ends 599 + 10 k) on the odd, interpolated ones
            if control.buffer.count > li.AWARENESS_WINDOW and is_window_due(control.sample, len(rows)):
                rows = control.buffer.latest(li.AWARENESS_WINDOW + 1)[:-1].copy()   # (600, 2, 22)
                with shared.lock:
                    generation = shared.generation
                offer_window(control.windows, (rows, control.sample - 2, li.get_row_standing(control.calibration),
                                               generation))
        sticky_error = control.state == ERROR and not output_on
        control.state = ERROR if sticky_error else (OUTPUT_ON if output_on else READY)

    gate = (control.state == OUTPUT_ON and sample_in is not None and fresh_decision and sign_check == 'ok'
            and (not jme.lab or lm.pelvis_ok(sample_in.pelvis))
            and (not jme.pelvis or (lm.pelvis_ok(sample_in.pelvis) and control.converter.pelvis_rotation is not None))
            and decision.regime != control.config['cutoff_regime'])
    ramp = 0.0                                                                    # the awareness gain; 1 when not applied
    if np.isfinite(control.u) and sign_check == 'ok':
        ramp = (float(aw.get_assistance(np.array(control.u), control.cutoffs, control.config['jme_floor']))
                if control.config['apply_uncertainty'] else 1.0)
    if mode == 1:
        control.gain = ramp if gate else 0.0
        control.sent = control.gain * control.raw                                   # (2,) N m/kg
    elif control.converter is not None and control.state in (READY, OUTPUT_ON, ERROR):
        subtract = (control.config['control_law'] == 'nature' and jme.moment_label == 'total'
                    and feedback is not None and y is not None)                         # no -tau into the filter
        tau = np.asarray(feedback.measured, np.float64) if feedback is not None else np.zeros(2)
        b, a, delay_ticks = cl.build_law(control.config)
        cmd, bio, control.law_zi, control.law_delay = cl.compute_command(
            (y if y is not None else np.zeros(2))[None], tau[None], np.array([ramp]),
            np.array([float(gate and y is not None)]),                                    # no JME output: no torque
            control.config['body_mass_kg'], control.config['assist_scale'], delay_ticks, b, a, control.law_zi,
            control.law_delay, tuple(control.config['torque_limits_nm']), subtract)
        control.gain, control.sent, control.bio = ramp * gate, cmd[0], bio[0]
    else:
        control.gain, control.sent = 0.0, np.zeros(2)


def build_trace_row(tick: int, control: Control, sample_in: LiveSample | None) -> dict[str, float]:
    """One ``ble_protocol.TRACE_FIELDS`` row of the tick just run; NaN where not available. ``cmd`` is what goes on
    the bus before ``output_sign`` (mode 1 N m/kg, mode 2 N m)."""
    nan2 = np.full(2, np.nan)
    angle = np.asarray(sample_in.angle, np.float64) if sample_in is not None else nan2
    sign = control.converter.angle_sign if control.converter is not None else np.nan
    cal, fb = control.calibration, control.feedback
    values = {'tick': tick, 'sample': control.sample, 'stm_time_ms': fb.stm_time_ms if fb is not None else np.nan,
              'jme': control.jme_index, 'u': control.u, 'regime': control.regime,
              'decision_end': control.decision_end if control.decision_end >= 0 else np.nan, 'gain': control.gain,
              'sign_check': li.SIGN_CHECKS.index(control.sign_check), 'firmware_mode': control.config['firmware_mode'],
              'control_law': CONTROL_LAWS.index(control.config['control_law']), 'board_source': control.board_source,
              'calib_kind': control.calib_kind, 'calib_result': control.calib_result,
              'apply_u': float(control.config['apply_uncertainty']),
              'mass_kg': control.config['body_mass_kg'] or np.nan}
    pairs = {'angle_fw': angle, 'hip_flex': -sign * angle, 'jme_raw': control.jme_raw, 'cmd': control.sent,
             'applied': fb.applied if fb is not None else nan2, 'measured': fb.measured if fb is not None else nan2,
             'bio': control.bio, 'standing': np.asarray(cal.standing_deg) if cal is not None else nan2,
             'g': np.asarray(cal.gravity_norm) if cal is not None and cal.gravity_norm else nan2}
    values.update({f'{k}_{s}': v[i] for k, v in pairs.items() for i, s in enumerate(li.SIDES)})
    return {k: float(values[k]) for k in bp.TRACE_FIELDS}


@dataclass
class SimClock:
    """A recorded stream's clock (``Shared.now``): the current tick's time, s."""
    t_s: float = 0.0

    def __call__(self) -> float:
        return self.t_s


def run_recorded(control: Control, shared: Shared, clock: SimClock, runtime: ar.AwarenessRuntime,
                 samples: list[LiveSample], feedbacks: list[Feedback | None]) -> tuple[list[dict[str, float]], list[float]]:
    """A recorded stream through ``on_tick``, the awareness layer stepped synchronously on every window it offers
    (live it runs in its own thread ~12 ms later, so its decision is used from the next tick either way), decision ages
    on ``clock``. -> one TRACE_FIELDS row per sample and each tick's time (ms, on_tick only). Used by
    ``data_processing/python/deployed_replay.py`` (laptop) and ``check_live_replay.py`` (Jetson)."""
    rows, times_ms = [], []
    for k, (sample, feedback) in enumerate(zip(samples, feedbacks)):
        clock.t_s = k / TICK_HZ
        start = time.perf_counter()
        on_tick(control, sample, shared, feedback)
        times_ms.append(1e3 * (time.perf_counter() - start))
        rows.append(build_trace_row(k, control, sample))
        if not control.windows.empty():
            step_awareness(runtime, control.windows.get_nowait(), shared)
    return rows, times_ms


def run_trace_writer(rows: queue.Queue, path: Path) -> None:
    """Writer thread: trace rows -> ``path`` (CSV, TRACE_FIELDS), flushed once a second of rows; 'stop' ends it."""
    with path.open('w', newline = '') as fh:
        writer = csv.DictWriter(fh, fieldnames = list(bp.TRACE_FIELDS))
        writer.writeheader()
        for k, row in enumerate(iter(rows.get, 'stop')):
            writer.writerow(row)
            if k % TICK_HZ == 0:
                fh.flush()


def start_session(config: dict, version: list[str], cutoffs: tuple[float, float]) -> tuple[queue.Queue, Path]:
    """The session's trace CSV, its JSON header (config, VERSION, cutoffs) and the writer thread. Calibrations stay in
    the runtime log and ``calibration_file``; the trace carries the standing angle and |g| of the one in use."""
    folder = REPO / config['session_dir']
    folder.mkdir(parents = True, exist_ok = True)
    path = folder / f'session_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
    header = {'config': config, 'version': version, 'cutoffs': list(cutoffs), 'fields': list(bp.TRACE_FIELDS),
              'units': 'cmd: mode 1 N m/kg, mode 2 N m (before output_sign); jme_raw N m/kg flexion-positive; '
                       'angle_fw firmware deg; hip_flex deg flexion-positive; decision_end / sample 200 Hz samples'}
    path.with_suffix('.json').write_text(json.dumps(header, indent = 1))
    rows: queue.Queue = queue.Queue(maxsize = TRACE_QUEUE)
    threading.Thread(target = run_trace_writer, args = (rows, path), name = 'trace', daemon = True).start()
    return rows, path


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__.split('\n')[0])
    parser.add_argument('--config', type = Path, default = REPO / 'deployment' / 'live_config.json')
    args = parser.parse_args()
    logging.basicConfig(level = logging.INFO, format = '%(asctime)s %(levelname)s %(message)s')
    config = load_config(args.config)
    version = (REPO / 'VERSION').read_text().split() if (REPO / 'VERSION').exists() else ['no VERSION']
    log.info('start: %s; config %s', ' '.join(version), json.dumps(config))   # what produced every number below

    jmes, lab = [], None
    for entry in config['jmes']:
        if entry.get('kind') == 'lab':
            jme, lab = load_lab(entry, 'cuda')
        else:
            jme = load_jme(entry['name'], REPO / entry['run'], entry['moment_label'])
        jmes.append(jme)
    runtime = ar.load_runtime(REPO, config['awareness_seed'], stem = config.get('awareness_stem', 'awareness'))
    calibration_path = REPO / config['calibration_file']
    calibration = li.load_calibration(calibration_path) if calibration_path.exists() else None
    target = np.asarray(config['nature_standing_deg'], np.float64)                  # (2,)
    expected_zero = calibration is not None and np.allclose(
        li.get_angle_zero(calibration), np.asarray(calibration.standing_deg) - target if config['zero_hip_angle'] else 0.0)
    if calibration is not None and (calibration.angle_zero_deg is None or not expected_zero):
        log.warning('saved calibration %s does not match zero_hip_angle = %s, nature_standing_deg = %s: ignored, '
                    'calibrate again', calibration.created, config['zero_hip_angle'], config['nature_standing_deg'])
        calibration = None
    fixed = li.load_calibration(REPO / config['fixed_thigh_transform'])
    log.info('JMEs %s; awareness seed %d; firmware mode %d (output_sign %+.0f); calibration %s', [j.name for j in jmes],
             config['awareness_seed'], config['firmware_mode'], config['output_sign'],
             calibration.created if calibration else 'none (calibrate from the UI)')
    trace_rows, session = start_session(config, version, tuple(runtime.bundle.cutoffs))
    log.info('session trace: %s', session)

    shared = Shared(jme = config['default_jme'])
    command_parser = bp.CommandParser()
    on_write = lambda data: handle_command(data, command_parser, shared, len(jmes))  # noqa: E731
    peripheral = (tl.TcpLink(config['tcp_host'], config['tcp_port'], on_write) if config['link'] == 'tcp'
                  else bpp.start_peripheral(on_write))                              # both: .publish(bytes)
    windows: queue.Queue = queue.Queue(maxsize = 1)
    threading.Thread(target = run_awareness, args = (runtime, windows, shared), name = 'awareness', daemon = True).start()

    b, a = butter(2, config['lowpass_hz'], fs = TICK_HZ)
    control = Control(config, jmes, li.build_nature_frames(REPO / config['nature_frames']), calibration_path, windows,
                      None, li.RingBuffer(max(li.AWARENESS_WINDOW + 1, max(j.window for j in jmes))), b, a,
                      NOT_CALIBRATED, lab = lab, cutoffs = tuple(runtime.bundle.cutoffs), fixed = fixed,
                      standing = calibration, calib_result = calibration.imu_result if calibration else 0)
    reset_outputs(control)
    latest: dict[int, bytes] = {}
    seen_tick: dict[int, int] = {}
    tick, t0 = 0, time.monotonic()
    batch: list[dict[str, float]] = []
    dropped = 0
    filters = [{'can_id': i, 'can_mask': 0x7FF, 'extended': False} for i in LISTEN_IDS]
    stale_ticks, foreign = 0, set()
    for attempt in itertools.count():                                               # reopen CAN when inputs go stale
        try:
            with can.Bus(channel = config['can_channel'], interface = 'socketcan', can_filters = filters) as bus:
                log.info('listening on %s (open %d)', config['can_channel'], attempt)
                for msg in bus:                                                     # the service loop: one CAN frame each
                    is_input = (msg.arbitration_id in LISTEN_IDS and not msg.is_extended_id
                                and not msg.is_error_frame and not msg.is_remote_frame)
                    if not is_input and msg.arbitration_id not in foreign:          # would block "fresh" forever
                        foreign.add(msg.arbitration_id)
                        log.warning('ignoring non-input frame %s', msg)
                    if is_input:
                        latest[msg.arbitration_id] = bytes(msg.data)
                        seen_tick[msg.arbitration_id] = tick
                    if is_input and msg.arbitration_id == TICK_ID:
                        start = time.perf_counter()
                        tick += 1
                        fresh = (all(i in seen_tick for i in INPUT_IDS)
                                 and min(seen_tick[i] for i in INPUT_IDS) >= tick - 1 - config['input_max_age_ticks'])
                        stale_ticks = 0 if fresh else stale_ticks + 1
                        if stale_ticks and stale_ticks % TICK_HZ == 0:                  # once a second while stale
                            log.warning('stale inputs (ticks since seen): %s',
                                        {hex(i): tick - seen_tick.get(i, -1) for i in INPUT_IDS
                                         if seen_tick.get(i, -1) < tick - 1 - config['input_max_age_ticks']})
                        sample_in = get_sample(latest) if fresh else None
                        on_tick(control, sample_in, shared,
                                get_feedback(latest, seen_tick, tick, config['input_max_age_ticks']))
                        if control.converter is not None or control.state in (CALIB_STAND, CALIB_WALK):
                            send_moments(bus, config['output_sign'] * control.sent)
                        sync_source(control, tick, lambda mode: send_source(bus, mode))
                        row = build_trace_row(tick, control, sample_in)
                        try:
                            trace_rows.put_nowait(row)
                        except queue.Full:                                          # the writer fell behind: count, go on
                            dropped += 1
                        batch.append(row)
                        if len(batch) == bp.TRACE_ROWS:
                            # ponytail: 0x22 (1.1 kB) only on the TCP link; BLE keeps 0x21. Split it if BLE needs it
                            if config['link'] == 'tcp':
                                peripheral.publish(bp.pack_trace(batch))
                            batch = []
                        control.late += time.perf_counter() - start > 1.0 / TICK_HZ
                        if tick % config['status_every_ticks'] == 0:
                            peripheral.publish(bp.pack_status(build_status(t0, shared, control.state, control.raw,
                                                                           control.sent, control.late,
                                                                           config['decision_max_age_ms'])))
                        if dropped and tick % (60 * TICK_HZ) == 0:
                            log.warning('trace writer behind: %d rows dropped so far', dropped)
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

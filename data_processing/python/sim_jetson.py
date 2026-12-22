"""The Jetson's live runtime on the laptop, fed by an SD log instead of CAN: the GUI connects and every button acts on it.

    .venv/bin/python data_processing/python/sim_jetson.py --path data/offline_from_jae/HIP006.csv [--start 10] \
        [--stand 11 15] [--mode 2 --mass 77.1]
    .venv/bin/python deployment/live_gui.py --sim          # second terminal: the GUI on localhost, with time controls

The recording's 100 Hz grid goes tick by tick, paced at real time, through ``live_runtime.on_tick``: the same
calibration (Calibrate), model switch, Reset, output gate, control law and trace rows as on the Jetson, with the
CPU models of ``deployed_replay`` (PyTorch JMEs, ``CpuAwareness``; the Lab Model is not available offline: selecting
it gives no output). The awareness layer steps synchronously on every window the tick offers (``run_recorded``), and
decision ages run on the simulated tick clock, so pausing or a slow laptop cannot age a decision. Nothing is sent to
a motor. The trace's ``stm_time_ms`` is the recording's own clock, so the GUI's time axis is the log's seconds.

Firmware mode 1 / 2 and the control law switch from the GUI (output off), as on the Jetson; mode 2's feedback is the
recording's measured torque one tick late (``deployed_replay.get_samples``), body mass from the config or ``--mass``.

Time controls (GUI ``--sim``, ``ble_protocol.SIM_*``): seek to a recording time (the stream restarts there as after
stale inputs: windows, filters and the awareness smoothing emptied; the calibration stays), pause / play, speed.
Starts calibrated, as the exo would be after the wearer stood still, on the recording's first still bout
(``exo_log.get_calibration_windows``; ``--stand A B`` to choose, ``--uncalibrated`` to start without), so the JME and
the awareness layer run from the first second. Calibrate from the GUI collects the next 5 s of the recording (seek to a
still bout first, e.g. HIP006 10.5 s). At the end the recording loops to the start. The calibration file is a
temporary one, never the deployment's.
"""
import argparse
import itertools
import logging
from pathlib import Path
import queue
import tempfile
import threading
import time

import numpy as np
from scipy.signal import butter

import deployed_replay as dr  # noqa: I001  (first: installs the Jetson-only module stubs)
import ble_protocol as bp
import exo_log
import live_inputs as li
import live_runtime as lr
import nature_frame as nf
import tcp_link as tl

log = logging.getLogger('sim_jetson')
SIM_HOST = '127.0.0.1'
PAUSED_POLL_S = 0.05


class Player:
    """Where the stream is in the recording and how fast it plays; GUI commands (TCP thread) set it, the tick loop
    reads it. Owns the lock."""

    def __init__(self, start: int, n: int, rate_hz: int) -> None:
        self.lock = threading.Lock()
        self.k, self.n, self.rate_hz = start, n, rate_hz
        self.paused, self.speed, self.seek_to = False, 1.0, None

    def handle(self, data: bytes, parser: bp.CommandParser) -> None:
        for command in parser.feed(data):
            value = float(command.values[0])
            with self.lock:
                if command.header == bp.SIM_SEEK:
                    self.seek_to = int(np.clip(round(value * self.rate_hz), 0, self.n - 1))
                elif command.header == bp.SIM_PAUSE:
                    self.paused = value >= 0.5
                elif command.header == bp.SIM_SPEED and 0.05 <= value <= 20.0:
                    self.speed = value
            if command.header in (bp.SIM_SEEK, bp.SIM_PAUSE, bp.SIM_SPEED):
                log.info('sim: %s %.2f', {bp.SIM_SEEK: 'seek s', bp.SIM_PAUSE: 'pause', bp.SIM_SPEED: 'speed'}[command.header],
                         value)


def build_jmes(config: dict) -> list[lr.Jme]:
    """Every config JME on the CPU, in config order (the GUI's indices); the Lab Model as a placeholder (no output)."""
    jmes = []
    for entry in config['jmes']:
        lab = entry.get('kind') == 'lab'
        jmes.append(lr.Jme(entry['name'], None, [], np.ones((1, 1), np.float32), lr.lm.LAB_SEQ, lab = True,
                           moment_label = entry.get('moment_label', 'unknown')) if lab else dr.load_jme_cpu(entry))
    return jmes


def get_motor_ids(config: dict, sign: float) -> str:
    """The motor-ID set whose configured angle_sign is the recording's, so the GUI's Calibrate uses that sign."""
    ids = [k for k, v in config['angle_sign'].items() if v == sign]
    if not ids:
        raise ValueError(f'no exo in angle_sign {config["angle_sign"]} has the recording\'s sign {sign:+.0f}')
    return ids[0]


def run_ticks(control: lr.Control, shared: lr.Shared, clock: lr.SimClock, runtime: dr.CpuAwareness,
              samples: list[lr.LiveSample], feedbacks: dict[int, list], t_rec: np.ndarray, player: Player, link: tl.TcpLink) -> None:
    """The service loop: one recording sample per tick at ``player.speed`` x real time, as ``live_runtime.main`` minus
    the bus. Runs until the process is stopped; loops at the end of the recording."""
    config, batch, t0 = control.config, [], time.monotonic()
    deadline, rate_check, tick = time.monotonic(), time.monotonic(), 0
    for _ in itertools.count():                                                         # the process's lifetime
        with player.lock:
            seek, player.seek_to = player.seek_to, None
            player.k = seek if seek is not None else player.k
            looped = player.k >= player.n
            player.k = 0 if looped else player.k
            k, speed, paused = player.k, player.speed, player.paused
        if seek is not None or looped:
            lr.restart_stream(control)                                                  # a jump: as after stale inputs
            log.info('sim: at %.1f s of %.1f', t_rec[k], t_rec[-1])
        if paused:
            time.sleep(PAUSED_POLL_S)
            deadline = time.monotonic()
        else:
            tick += 1
            clock.t_s = tick / lr.TICK_HZ
            lr.on_tick(control, samples[k], shared, feedbacks[control.config['firmware_mode']][k])
            if not control.windows.empty():
                lr.step_awareness(runtime, control.windows.get_nowait(), shared)
            row = {**lr.build_trace_row(tick, control, samples[k]), 'stm_time_ms': float(t_rec[k] * 1e3)}
            batch.append(row)
            if len(batch) == bp.TRACE_ROWS:
                link.publish(bp.pack_trace(batch))
                batch = []
            if tick % config['status_every_ticks'] == 0:
                link.publish(bp.pack_status(lr.build_status(t0, shared, control.state, control.raw, control.sent,
                                                            control.late, config['decision_max_age_ms'])))
            with player.lock:
                player.k += 1
            deadline += 1.0 / (lr.TICK_HZ * speed)
            behind = time.monotonic() - deadline
            control.late += behind > 1.0 / lr.TICK_HZ
            time.sleep(max(0.0, -behind))
            deadline = max(deadline, time.monotonic() - 0.1)                            # don't sprint to catch up
        if time.monotonic() - rate_check > 10.0:
            log.info('sim: recording %.1f s, %d ticks late so far', t_rec[min(k, len(t_rec) - 1)], control.late)
            rate_check = time.monotonic()


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--path', type = Path, required = True, help = '.bin SD log or .csv export')
    parser.add_argument('--start', type = float, default = 0.0, help = 'recording time to start at (s)')
    parser.add_argument('--stand', type = float, nargs = 2, metavar = ('A', 'B'),
                        help = 'calibrate on this still bout (s); default: the first one found')
    parser.add_argument('--uncalibrated', action = 'store_true', help = 'start without a calibration')
    parser.add_argument('--mode', type = int, choices = (1, 2), help = 'firmware mode (default: the config)')
    parser.add_argument('--mass', type = float, help = 'body mass kg (mode 2)')
    parser.add_argument('--jme', help = 'JME name from live_config.json to start on (default: its default_jme)')
    parser.add_argument('--law', choices = lr.CONTROL_LAWS, help = 'mode-2 control law to start on (default: the config)')
    parser.add_argument('--angle-sign', type = float, choices = (-1.0, 1.0), help = 'override the recording\'s rule')
    parser.add_argument('--config', type = Path, default = li.CONFIG)
    args = parser.parse_args()
    logging.basicConfig(level = logging.INFO, format = '%(asctime)s %(levelname)s %(message)s')
    config = dr.build_replay_config(args.config, args.mode, args.mass, law = args.law)
    names = [j['name'] for j in config['jmes']]
    if args.jme is not None and args.jme not in names:
        raise ValueError(f'--jme {args.jme}: not in live_config.json ({names})')
    config['signs_verified'] = config['signs_verified'] or 'sim: nothing sent'          # mode 2 switchable from the GUI
    records, _ = exo_log.read_log(args.path)
    raw = nf.get_raw(records)
    samples, mode2 = dr.get_samples(raw, 2)
    feedbacks = {1: [None] * len(samples), 2: mode2}                                    # by firmware mode (switchable)
    sign = li.get_angle_sign(records.dtype.names, config, args.angle_sign)
    runtime = dr.CpuAwareness(config['awareness_seed'], config.get('awareness_stem', 'awareness'))
    jmes = build_jmes(config)
    stand = args.stand or exo_log.get_calibration_windows(exo_log.get_bouts(raw['t_s'], raw['angle_fw']))['stand']
    if stand is None and not args.uncalibrated:
        raise ValueError(f'{args.path.name}: no still bout found; pass --stand A B or --uncalibrated')
    calibration = None if args.uncalibrated else nf.build_calibration(records, list(stand), args.path.stem, config, sign)
    calibration_path = Path(tempfile.mkdtemp(prefix = 'sim_jetson_')) / 'live_calibration.json'
    b, a = butter(2, config['lowpass_hz'], fs = lr.TICK_HZ)
    control = lr.Control(config, jmes, li.build_nature_frames(dr.REPO / config['nature_frames']), calibration_path,
                         queue.Queue(maxsize = 1), None,
                         li.RingBuffer(max(li.AWARENESS_WINDOW + 1, max(j.window for j in jmes))), b, a,
                         lr.NOT_CALIBRATED, device = 'cpu', cutoffs = tuple(runtime.bundle.cutoffs),
                         motor_ids = get_motor_ids(config, sign), standing = calibration,
                         fixed = li.load_calibration(dr.REPO / config['fixed_thigh_transform']),
                         calib_result = calibration.imu_result if calibration else 0)
    lr.reset_outputs(control)
    clock = lr.SimClock()
    shared = lr.Shared(jme = names.index(args.jme) if args.jme else config['default_jme'], now = clock)
    player = Player(int(np.clip(round(args.start * lr.TICK_HZ), 0, len(samples) - 1)), len(samples), lr.TICK_HZ)
    runtime_parser, sim_parser = bp.CommandParser(), bp.CommandParser()

    def on_write(data: bytes) -> None:                                                  # the runtime's commands + ours
        lr.handle_command(data, runtime_parser, shared, len(jmes))
        player.handle(data, sim_parser)

    link = tl.TcpLink(SIM_HOST, config['tcp_port'], on_write)
    log.info('%s: %.1f s, angle_sign %+.0f, firmware mode %d, %s; open the GUI with --sim', args.path.name,
             raw['t_s'][-1], sign, config['firmware_mode'],
             f'calibrated on {stand} s' if calibration else 'no Calibrate yet: power-on zero (seek to a still bout, Calibrate)')
    run_ticks(control, shared, clock, runtime, samples, feedbacks, raw['t_s'], player, link)


if __name__ == '__main__':
    main()

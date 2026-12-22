"""An SD log through the live runtime's own tick, on the laptop: what the Jetson would have computed and commanded on
that walk, row for row in the GUI's trace format (``ble_protocol.TRACE_FIELDS``).

    python data_processing/python/deployed_replay.py --path data/exo_walk/8DEC/HIP389.BIN --stand 203.1 205.7

One code path with the device: the recording's 100 Hz grid (firmware units, as the firmware relays it to the Jetson)
goes record by record through ``live_inputs.LiveConverter`` and ``live_runtime.on_tick``, with the stand-only
calibration of ``nature_frame.build_calibration`` (the same ``live_inputs.build_standing_calibration`` the runtime
calls), the config's selected JME (seed s2, PyTorch on the CPU instead of its TensorRT engine) and the awareness seed
(PyTorch instead of the GPU runtime, stepped synchronously on every window the runtime offers, as
``check_live_replay.py`` does). Decision ages run on a simulated clock (the tick), so the hard cutoff sees what it
would live. Output is simulated ON from the first tick (nothing is sent anywhere); the sign monitor still has to pass.
In firmware mode 2 the measured torque is the SD log's ``torque_measured`` one tick earlier (the previous loop's).

Writes ``--out`` (default ``data/model_output/<stem>/<stem>_deployed.csv``): TRACE_FIELDS plus ``t_s`` (the SD clock).
``plot_model_output.py --view deployed`` plots it as the GUI does.
"""
import argparse
import importlib.util
from pathlib import Path
import queue
import tempfile
import sys
import types

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.signal import lfilter
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'deployment'))


def install_jetson_stubs() -> None:
    """Placeholders for the Jetson-only imports of ``live_runtime`` (TensorRT, python-can, BlueZ) when they are not
    installed: the replay never touches them (PyTorch runners, no bus, no Bluetooth)."""
    # ponytail: module stubs; move on_tick and its helpers into a hardware-free module if the stubs grow
    missing = {name for name in ('tensorrt', 'can', 'dbus') if importlib.util.find_spec(name) is None}
    stubs = {'tensorrt': {}, 'can': {'BusABC': object, 'Message': object, 'CanError': OSError, 'Bus': None}}
    for name in missing & set(stubs):
        sys.modules[name] = types.ModuleType(name)
        sys.modules[name].__dict__.update(stubs[name])
    if 'dbus' in missing:
        sys.modules['ble_peripheral'] = types.ModuleType('ble_peripheral')


install_jetson_stubs()
import awareness as aw  # noqa: E402
import awareness_runtime as art  # noqa: E402
from encoder_model import load_encoder  # noqa: E402
import live_inputs as li  # noqa: E402
import live_runtime as lr  # noqa: E402
import moment_model as mm  # noqa: E402
import exo_log  # noqa: E402
import nature_frame as nf  # noqa: E402
import estimators as est  # noqa: E402
import awareness_replay as awr  # noqa: E402


class CpuAwareness:
    """``awareness_runtime.AwarenessRuntime`` on the CPU in PyTorch: same bundle, same encoders, same smoothing, same
    ``step`` / ``reset`` / ``bundle`` (owns the causal median's history)."""

    def __init__(self, seed: int, stem: str = 'awareness') -> None:
        self.bundle = aw.load_bundle(REPO / 'deployment' / 'artifacts' / f'{stem}_s{seed}.npz')   # 'awareness_recent': D16's
        self.detector, _ = load_encoder(REPO / self.bundle.meta['detector_run'])         # LSTM-VAE
        self.encoder, _ = load_encoder(REPO / self.bundle.meta['encoder_run'])           # TCN-VAE
        self.reset()

    def reset(self) -> None:
        self.smoother = aw.CausalMedian()

    @torch.inference_mode()
    def step(self, signals: npt.NDArray[np.float32], features: npt.NDArray[np.float32], end_sample: int) -> art.Decision:
        """(1, 16, 600), (1, 7) raw units -> the smoothed decision, as ``AwarenessRuntime.step``."""
        x, f = torch.from_numpy(signals), torch.from_numpy(features)
        lstm_mu, lstm_logvar = (t.numpy() for t in self.detector(x))                       # (1, 32) each
        tcn_mu = self.encoder(x, f)[0].numpy()                                              # (1, 32)
        novelty = aw.score_novelty(self.bundle.novelty, lstm_mu, lstm_logvar)              # (1, 2)
        recent = aw.get_recent(signals) if self.bundle.trees.n_features > aw.N_FEATURES else None   # (1, 64)
        proba = aw.get_proba(self.bundle.trees, aw.get_features(tcn_mu, novelty, features, recent))[0]   # (3,)
        smoothed = self.smoother.push(end_sample, proba)
        u = float(aw.get_uncertainty(smoothed))
        return art.Decision(smoothed, u, str(aw.get_regime(np.array([u]), self.bundle.cutoffs)[0]),
                            art.WindowOutputs(lstm_mu, lstm_logvar, tcn_mu, novelty, proba))


def load_jme_cpu(entry: dict) -> lr.Jme:
    """One config JME as ``live_runtime.Jme`` with its PyTorch weights (best.pt) instead of the TensorRT engine."""
    if entry.get('kind') == 'lab':
        raise ValueError('the deployed replay runs our JMEs only; the Lab Model has its own pipeline (estimators.predict_lab)')
    model, meta = mm.load_run(REPO / entry['run'])
    channels = meta['channels']
    return lr.Jme(entry['name'], model, [li.CHANNELS.index(c) for c in channels], mm.get_left_sign(channels)[:, None],
                  model.model.receptive_field, pelvis = any(c in li.PELVIS6 for c in channels),
                  moment_label = entry['moment_label'])


def build_replay_config(config_path: Path, mode: int | None, mass_kg: float | None,
                        standing_range_deg: list[float] | None = None, law: str | None = None) -> dict:
    """``live_config.json`` as the runtime loads it (``output_sign`` derived), with the firmware mode, body mass and
    standing-angle range and control law optionally overridden (mode 2 offline needs a mass; nothing is sent, so the bench sign session
    is not required here)."""
    config = li.read_config(config_path)
    config['standing_angle_range_deg'] = standing_range_deg or config['standing_angle_range_deg']
    config['firmware_mode'] = mode or config['firmware_mode']
    config['body_mass_kg'] = mass_kg or config['body_mass_kg']
    config['control_law'] = law or config['control_law']
    if config['firmware_mode'] == 2:
        config['signs_verified'] = config['signs_verified'] or 'offline replay: not verified, nothing sent'
    config['output_sign'] = lr.OUTPUT_SIGN[config['firmware_mode']]
    return config


def get_samples(raw: dict, mode: int) -> tuple[list[lr.LiveSample], list[lr.Feedback | None]]:
    """The recording's 100 Hz grid as the runtime receives it: one LiveSample per record; in mode 2 the feedback the
    firmware would send (measured torque of the previous loop: the SD's ``torque_measured`` one record earlier; the
    SD clock as ``stm_time_ms``; the status word with the mode in bits 24-31, as the drafted firmware's 0x218), in mode
    1 none."""
    n = len(raw['t_s'])
    pelvis = raw['pelvis'] if raw['pelvis'] is not None else np.zeros((n, 6))
    samples = [lr.LiveSample(raw['angle_fw'][k], raw['speed'][k], raw['acc'][k], raw['gyr'][k], pelvis[k]) for k in range(n)]
    torque = np.column_stack([raw['f'][f'{s}_torque_measured'] for s in exo_log.SIDES]).astype(np.float64)   # (n, 2) N m
    status = float(2 << 24)                                                                # mode 2, no status bits
    feedbacks = ([lr.Feedback(torque[max(k - 1, 0)], np.full(2, np.nan), float(raw['t_s'][k] * 1e3), status)
                  for k in range(n)] if mode == 2 else [None] * n)
    return samples, feedbacks


def build_control(records: npt.NDArray[np.void], stand_s: list[float], label: str, config: dict, name: str,
                  runtime: 'CpuAwareness', angle_sign: float | None = None) -> lr.Control:
    """The live control state, READY on the recording's own standing calibration (CPU JME)."""
    calibration = nf.build_calibration(records, stand_s, label, config, angle_sign)
    names = [j['name'] for j in config['jmes']]
    jme = load_jme_cpu(config['jmes'][names.index(name)])
    b, a, _ = lr.cl.build_law(config)
    control = lr.Control(config, [jme], li.build_nature_frames(REPO / config['nature_frames']), Path('/dev/null'),
                         queue.Queue(maxsize = 1), li.LiveConverter(calibration),
                         li.RingBuffer(max(li.AWARENESS_WINDOW + 1, jme.window)), b, a, lr.READY, device = 'cpu',
                         calibration = calibration, cutoffs = tuple(runtime.bundle.cutoffs))
    lr.reset_outputs(control)
    return control


def replay(records: npt.NDArray[np.void], stand_s: list[float], label: str, config: dict, jme_name: str | None = None,
           angle_sign: float | None = None) -> pd.DataFrame:
    """Every record through ``live_runtime.on_tick`` -> one TRACE_FIELDS row per tick, plus ``t_s``."""
    raw = nf.get_raw(records)
    names = [j['name'] for j in config['jmes']]
    name = jme_name or names[config['default_jme']]
    runtime = CpuAwareness(config['awareness_seed'], config.get('awareness_stem', 'awareness'))
    clock = lr.SimClock()
    shared = lr.Shared(jme = 0, output_on = True, now = clock)
    control = build_control(records, stand_s, label, config, name, runtime, angle_sign)
    jme = control.jmes[0]
    samples, feedbacks = get_samples(raw, config['firmware_mode'])
    rows, _ = lr.run_recorded(control, shared, clock, runtime, samples, feedbacks)
    rows = [{**row, 't_s': float(t)} for row, t in zip(rows, raw['t_s'])]
    trace = pd.DataFrame(rows)
    trace['jme'] = float(names.index(name))                                              # the config's index, as live
    print(f'{label}: {len(trace)} ticks through live_runtime.on_tick; JME {name} ({jme.moment_label}), awareness seed '
          f'{config["awareness_seed"]}, firmware mode {config["firmware_mode"]}; sign monitor '
          f'{li.SIGN_CHECKS[int(trace["sign_check"].iloc[-1])]}; gain > 0 on {np.mean(trace["gain"] > 0):.0%} of ticks')
    return trace


def check_deployed(records: npt.NDArray[np.void], stand_s: list[float], label: str, config: dict,
                   trace: pd.DataFrame, angle_sign: float | None = None) -> None:
    """Fails unless the replayed tick equals the offline research path on the same calibrated inputs: the JME
    (``estimators.predict_run``, the config's s2 run) at every tick, u (``awareness_replay.predict_awareness``, the
    config's seed) at every window end, and in mode 1 the command = the 10 Hz low-pass of the JME where the gate is on.
    Same functions on the same inputs, so float tolerance; a mismatch means a second code path."""
    inputs = nf.calibrate(records, stand_s, label, config = config, angle_sign = angle_sign)
    names = [j['name'] for j in config['jmes']]
    name = names[int(trace['jme'].iloc[-1])]                                                     # config index
    entry = config['jmes'][names.index(name)]
    x = inputs.x if inputs.pelvis is None else np.concatenate(
        [inputs.x, np.broadcast_to(inputs.pelvis[:, None], (len(inputs.x), 2, 6))], axis = 2)   # (N, 2, 16 or 22)
    have = list(nf.CHANNELS) + (list(nf.PELVIS) if inputs.pelvis is not None else [])
    want = est.predict_run(x, have, REPO / entry['run'], np.ones(len(x), bool))                   # (N, 2), NaN off ticks
    got = trace[['jme_raw_l', 'jme_raw_r']].to_numpy()                                            # (T, 2) per tick
    even = want[0::2]                                                                              # 200 Hz -> the ticks
    both = np.isfinite(got).all(axis = 1) & np.isfinite(even).all(axis = 1)
    if both.sum() < 100 or (np.isfinite(got).all(axis = 1) != np.isfinite(even).all(axis = 1)).any():
        raise AssertionError(f'JME ticks differ: {np.isfinite(got).all(1).sum()} replayed, {np.isfinite(even).all(1).sum()} offline')
    np.testing.assert_allclose(got[both], even[both], rtol = 0, atol = 1e-5, err_msg = 'jme_raw vs estimators.predict_run')
    aware = awr.predict_awareness(inputs, np.ones(len(x), bool))
    seed = awr.SEEDS.index(config['awareness_seed'])
    offline_u = dict(zip(aware['ends'].tolist(), aware['u'][seed].tolist()))
    live = trace.dropna(subset = ['decision_end']).drop_duplicates('decision_end')
    pairs = np.array([(u, offline_u[int(e)]) for e, u in zip(live['decision_end'], live['u'])])
    if len(pairs) < 10 or int(np.isfinite(aware['u'][seed]).sum()) != len(pairs):
        raise AssertionError(f'awareness windows: {len(pairs)} replayed with u, {np.isfinite(aware["u"][seed]).sum()} offline')
    np.testing.assert_allclose(pairs[:, 0], pairs[:, 1], rtol = 0, atol = 1e-5, err_msg = 'u vs predict_awareness')
    worst = 0.0
    if config['firmware_mode'] == 1:
        b, a, _ = lr.cl.build_law(config)
        filtered = lfilter(b, a, got[np.isfinite(got).all(axis = 1)], axis = 0)                 # from zero state
        cmd = trace[['cmd_l', 'cmd_r']].to_numpy()[np.isfinite(got).all(axis = 1)]
        on = trace['gain'].to_numpy()[np.isfinite(got).all(axis = 1)] > 0
        np.testing.assert_allclose(cmd[on], filtered[on], rtol = 0, atol = 1e-9, err_msg = 'mode-1 command vs lfilter(jme)')
        worst = float(np.abs(cmd[on] - filtered[on]).max(initial = 0.0))
    print(f'check_deployed: jme_raw == predict_run on {both.sum()} ticks (max {np.abs(got[both] - even[both]).max():.1e}); '
          f'u == predict_awareness seed {config["awareness_seed"]} on {len(pairs)} windows '
          f'(max {np.abs(pairs[:, 0] - pairs[:, 1]).max():.1e}); mode-1 command == lfilter(jme) (max {worst:.1e}): OK')


def check_set_law() -> None:
    """The GUI's SET_LAW switches the mode-2 law and turns the output off; a bad index changes nothing."""
    parser, shared = lr.bp.CommandParser(), lr.Shared(output_on = True)
    lr.handle_command(lr.bp.pack_command(lr.bp.SET_LAW, [1.0]), parser, shared, 1)
    assert shared.law == 'scirob' and not shared.output_on, (shared.law, shared.output_on)
    shared.output_on = True
    lr.handle_command(lr.bp.pack_command(lr.bp.SET_LAW, [7.0]), parser, shared, 1)
    assert shared.law == 'scirob' and shared.output_on, 'a bad index acted'
    print('check_set_law: OK')


def check_set_mode() -> None:
    """SET_MODE turns the output off and switches the firmware mode (and output_sign); mode 2 needs a body mass
    and signs_verified."""
    parser, shared = lr.bp.CommandParser(), lr.Shared(output_on = True)
    lr.handle_command(lr.bp.pack_command(lr.bp.SET_MODE, [2.0]), parser, shared, 1)
    assert shared.mode == 2 and not shared.output_on, (shared.mode, shared.output_on)
    control = types.SimpleNamespace(config = {'firmware_mode': 1, 'output_sign': -1.0, 'body_mass_kg': None,
                                              'signs_verified': None})
    lr.set_mode(control, 2)
    assert control.config['firmware_mode'] == 1, 'mode 2 without a mass and signs_verified'
    control.config.update(body_mass_kg = 77.1, signs_verified = '2026-12-09', lowpass_hz = 10, delay_ticks = 0)
    lr.set_mode(control, 2)                                                              # reset_outputs fills the rest
    assert (control.config['firmware_mode'], control.config['output_sign']) == (2, 1.0), control.config
    print('check_set_mode: OK')


def check_sync_source() -> None:
    """The runtime asks the board (0x617) for the firmware mode at 10 Hz until 0x218 confirms it; a board with its
    control on (as the firmware: switch or remote) refuses and the requests continue at 10 Hz, never faster; nothing
    is sent while the board's source is unknown."""
    board = types.SimpleNamespace(source = 1, control_on = False, requests = [])

    def request(mode: int) -> None:                                                      # the firmware's 0x617 rule
        board.requests.append(mode)
        board.source = mode if not board.control_on and mode in (1, 2) else board.source

    def run(ticks: int, start: int) -> None:
        for tick in range(start, start + ticks):
            control.board_source = float(board.source)                                  # on_tick: 0x218 bits 24-27
            lr.sync_source(control, tick, request)

    control = types.SimpleNamespace(config = {'firmware_mode': 2}, board_source = np.nan)
    lr.sync_source(control, 0, request)
    assert board.requests == [], 'sent with the board source unknown'
    board.control_on = True
    run(100, 1)
    assert board.source == 1 and board.requests == [2] * 10, (board.source, len(board.requests))
    board.control_on, board.requests = False, []
    run(100, 101)
    assert board.source == 2 and board.requests == [2], (board.source, board.requests)    # once, then confirmed
    control.config['firmware_mode'], board.requests = 1, []
    run(100, 201)
    assert board.source == 1 and board.requests == [1], (board.source, board.requests)
    print('check_sync_source: OK')


def check_exo_switch(records: npt.NDArray[np.void], stand_s: list[float], label: str, config: dict) -> None:
    """0x218 naming the other exo (other angle_sign) deletes the calibration and turns the output off; the same exo
    keeps both; an unresolved word changes nothing."""
    names = [j['name'] for j in config['jmes']]
    runtime = CpuAwareness(config['awareness_seed'], config.get('awareness_stem', 'awareness'))
    word = lambda ids: float((config['firmware_mode'] << 24) | {None: 0, '1,2': li.MOTOR_IDS_KNOWN,  # noqa: E731
                                                                '0,1': li.MOTOR_IDS_KNOWN | li.MOTOR_IDS_01}[ids])
    assert [li.get_motor_ids(word(i)) for i in (None, '1,2', '0,1')] + [li.get_motor_ids(np.nan)] == [None, '1,2',
                                                                                                    '0,1', None]
    for ids, kept in ((None, True), ('1,2', True), ('0,1', False)):
        control = build_control(records, stand_s, label, config, names[config['default_jme']], runtime)
        control.calibration_path = Path(tempfile.mkdtemp()) / 'calibration.json'      # reset_control unlinks it
        shared = lr.Shared(jme = 0, output_on = True, now = lr.SimClock())
        lr.on_tick(control, None, shared, lr.Feedback(np.zeros(2), np.zeros(2), 0.0, word(ids)))
        assert (control.calibration is not None) == kept and shared.output_on == kept, (ids, kept)
        assert control.motor_ids == ids, (control.motor_ids, ids)
    print('check_exo_switch: OK')


def check_window_due() -> None:
    """Awareness windows: on sample % 10 == 1 while the count steps by 2 from odd (the offline ends), and still one per
    10 samples after a step of 1 flips the parity (the bug that lost u on 2026-12-09)."""
    odd = [s for s in range(3, 200, 2) if lr.is_window_due(s, 2)]
    assert odd == [s for s in range(3, 200, 2) if s % 10 == 1], odd
    flipped = [s for s in range(4, 200, 2) if lr.is_window_due(s, 2)]                  # after one 1-row tick
    assert np.all(np.diff(flipped) == 10) and len(flipped) == len(odd), flipped
    print('check_window_due: OK')


def check_flat_window() -> None:
    """A still hip (flat angle, still thigh) gets the no-rhythm features and entropy 1, so u; a flat angle on a moving
    thigh (frozen encoder) and a window with a missing sample get NaN, so no u."""
    window = np.zeros((li.AWARENESS_WINDOW, 2, len(li.CHANNELS)), np.float32)
    window[:, :, 0] = 12.0                                                                # both hips still at 12 deg
    _, still = li.build_awareness_inputs(window)
    np.testing.assert_allclose(still[0, :6], [0, 0, 1, 1, 0, 0])                          # dominant, entropy, regularity
    assert np.isfinite(still).all(), still
    frozen = window.copy()
    frozen[:, 0, 7] = 60.0 * np.sin(np.linspace(0, 6 * np.pi, li.AWARENESS_WINDOW))      # left thigh swinging
    gap = window.copy()
    gap[300, 1, 0] = np.nan
    assert np.isnan(li.build_awareness_inputs(frozen)[1]).all() and np.isnan(li.build_awareness_inputs(gap)[1]).any()
    print('check_flat_window: OK')


def check_still_calibration() -> None:
    """Calibrate while walking (a hip swinging 40 deg) is refused before anything else is built."""
    n = 500
    walking = np.column_stack([20 * np.sin(np.linspace(0, 8 * np.pi, n)), np.zeros(n)])   # (n, 2) deg
    acc = np.tile([0.0, 0.0, 9.81], (n, 2, 1))                                               # (n, 2, 3)
    try:
        li.build_standing_calibration(walking, acc, np.ones(n, bool), None, None, 'check', angle_sign = 1.0)
        refused = False
    except ValueError as error:
        refused = 'not standing still' in str(error)
    assert refused, 'a walking calibration was accepted'
    print('check_still_calibration: OK')


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--path', type = Path, required = True, help = '.bin SD log or .csv export')
    parser.add_argument('--stand', type = float, nargs = 2, metavar = ('A', 'B'), required = True, help = 'still bout (s)')
    parser.add_argument('--jme', help = 'JME name from live_config.json (default: its default_jme)')
    parser.add_argument('--mode', type = int, choices = (1, 2), help = 'firmware mode (default: the config)')
    parser.add_argument('--mass', type = float, help = 'body mass kg (mode 2)')
    parser.add_argument('--law', choices = ('nature', 'scirob'), help = 'mode-2 control law (default: the config)')
    parser.add_argument('--angle-sign', type = float, choices = (-1.0, 1.0), help = 'override live_inputs.get_angle_sign')
    parser.add_argument('--standing-range', type = float, nargs = 2, metavar = ('LO', 'HI'),
                        help = 'override standing_angle_range_deg (diagnosis, e.g. replaying a wrong angle sign)')
    parser.add_argument('--config', type = Path, default = li.CONFIG)
    parser.add_argument('--out', type = Path)
    parser.add_argument('--check', action = 'store_true', help = 'then assert it equals the offline research path')
    args = parser.parse_args()
    config = build_replay_config(args.config, args.mode, args.mass, args.standing_range, args.law)
    records, _ = exo_log.read_log(args.path)
    trace = replay(records, list(args.stand), args.path.stem, config, args.jme, args.angle_sign)
    out = args.out or REPO / 'data' / 'model_output' / args.path.stem / f'{args.path.stem}_deployed.csv'
    out.parent.mkdir(parents = True, exist_ok = True)
    trace.to_csv(out, index = False, float_format = '%.9g')
    print(out)
    if args.check:
        check_set_law()
        check_set_mode()
        check_sync_source()
        check_window_due()
        check_flat_window()
        check_still_calibration()
        check_exo_switch(records, list(args.stand), args.path.stem, config)
        check_deployed(records, list(args.stand), args.path.stem, config, trace, args.angle_sign)


if __name__ == '__main__':
    main()

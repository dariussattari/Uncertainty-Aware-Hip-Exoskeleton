"""Fails unless a recorded lab-exo walk gives the same Nature-frame inputs three ways: streamed sample by sample
through ``live_inputs.LiveConverter`` (the Jetson), ``live_inputs.convert_legs`` (its vectorized twin) and the offline
``nature_frame.calibrate`` (plot_model_output's path), all with the one stand-only calibration; and unless the angle sign
and the sign monitor behave on the walk.

    .venv/bin/python deployment/check_live_inputs.py --path data/exo_walk/8DEC/HIP389.BIN --stand 203.1 205.7 --walk 183.5 192.1
    .venv/bin/python deployment/check_live_inputs.py --path data/exo_walk/2026-11-05_pelvis/raw/HIP014.bin   # legacy -1

Without --stand / --walk the windows are detected (``exo_log.get_calibration_windows``). On recordings with a pelvis
IMU the Lab Model stream is also checked against ``estimators.predict_lab``.
"""
import argparse
import dataclasses
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'deployment'))
sys.path.insert(0, str(REPO / 'data_processing' / 'python'))
import live_inputs as li  # noqa: E402
import nature_frame as nf  # noqa: E402
import exo_log  # noqa: E402
import awareness_replay as ar  # noqa: E402
import estimators as es  # noqa: E402
import live_lab_model as lm  # noqa: E402


def check_lab_stream(raw: dict, t2: np.ndarray, walk_s: tuple, angle_sign: float) -> float:
    """The Lab Model streamed through ``live_lab_model`` vs ``estimators.predict_lab`` at every 100 Hz tick of the
    walk (CPU, PyTorch). Returns the largest difference, N m/kg."""
    estimator = next(e for e in es.ESTIMATORS if e.lab)
    span = (t2 >= walk_s[0]) & (t2 < walk_s[1])
    want = es.predict_lab(raw['t_s'], raw['f'], estimator, span, angle_sign)[0]          # (N, 2), NaN off the ticks
    model = lm.load_lab_model(es.LAB_REPO / 'models.py', es.LAB_WEIGHTS, 'cpu')
    scaler = np.load(REPO / 'deployment' / 'artifacts' / 'lab_model' / 'fixed_scaler.npz')
    stream = lm.LabStream(model, scaler['mean'], scaler['scale'], 'cpu')
    diffs = []
    for k in range(len(raw['t_s'])):
        stream.push(lm.build_lab_rows(raw['angle_fw'][k], raw['speed'][k], raw['acc'][k], raw['gyr'][k], raw['pelvis'][k],
                                      angle_sign))
        if np.isfinite(want[2 * k]).all():                                               # a tick predict_lab scored
            diffs.append(np.abs(stream.predict() - want[2 * k]).max())
    if not diffs or max(diffs) > 1e-4:
        raise AssertionError(f'Lab Model stream vs predict_lab: {len(diffs)} ticks, max diff {max(diffs, default = np.nan):.2e}')
    return float(max(diffs))


def check_sign_monitor(raw: dict, calibration: li.Calibration, walk2: np.ndarray) -> str:
    """``check_motion`` on 600-row windows across the walk: 'ok' (never a failure) with the calibration's sign, and
    'angle sign wrong' (never 'ok') with the sign flipped."""
    flipped = dataclasses.replace(calibration, angle_sign = -calibration.angle_sign,
                                  standing_deg = (-np.asarray(calibration.standing_deg)).tolist(),
                                  angle_zero_deg = (-li.get_angle_zero(calibration)).tolist())
    found = {}
    for label, cal in (('right', calibration), ('flipped', flipped)):
        legs = li.convert_legs(raw['angle_fw'], raw['acc'], raw['gyr'], cal)              # (N, 2, 8)
        ends = np.arange(walk2[0] + li.AWARENESS_WINDOW - 1, walk2[-1] + 1, 100)        # every 0.5 s of the walk
        found[label] = [li.check_motion(legs[e - li.AWARENESS_WINDOW + 1:e + 1], li.get_row_standing(cal)) for e in ends]
    right, flip = (set(found[k]) for k in ('right', 'flipped'))
    if 'ok' not in right or right - {'ok', 'pending'} or 'angle sign wrong' not in flip or 'ok' in flip:
        raise AssertionError(f'sign monitor: configured sign {sorted(right)}, flipped {sorted(flip)}')
    return (f'sign monitor ok on {found["right"].count("ok")} of {len(found["right"])} walking windows, '
            f'"angle sign wrong" on {found["flipped"].count("angle sign wrong")} with the sign flipped')


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--path', type = Path, default = REPO / 'data' / 'exo_walk' / '2026-11-05_pelvis' / 'raw' / 'HIP014.bin')
    parser.add_argument('--stand', type = float, nargs = 2, metavar = ('A', 'B'))
    parser.add_argument('--walk', type = float, nargs = 2, metavar = ('A', 'B'), help = 'walk for the sign checks')
    args = parser.parse_args()
    records, n_dropped = exo_log.read_log(args.path)
    raw = nf.get_raw(records)
    windows = exo_log.get_calibration_windows(exo_log.get_bouts(raw['t_s'], raw['angle_fw']))
    stand_s, walk_s = tuple(args.stand or windows['stand']), tuple(args.walk or windows['walk'])
    config = li.read_config()

    calibration = nf.build_calibration(records, list(stand_s), args.path.stem, config)
    offline = nf.calibrate(records, list(stand_s), args.path.stem, n_dropped, walk_s = list(walk_s), config = config)
    np.testing.assert_array_equal(np.stack([offline.calibration['thigh_rotations'][s] for s in li.SIDES]),
                                  np.asarray(calibration.rotations), err_msg = 'two calibrations of one recording')
    converter = li.LiveConverter(calibration)
    pelvis = raw['pelvis'] if raw['pelvis'] is not None else np.zeros((len(raw['t_s']), 6))
    streamed = np.concatenate([li.to_bilateral(converter.push(raw['angle_fw'][k], raw['acc'][k], raw['gyr'][k]),
                                               converter.push_pelvis(pelvis[k])) for k in range(len(raw['t_s']))])
    batch = li.convert_legs(raw['angle_fw'], raw['acc'], raw['gyr'], calibration)         # (N, 2, 8)
    batch_pelvis = li.convert_pelvis(pelvis, calibration)                                  # (N, 6) or None
    batch = li.to_bilateral(batch, batch_pelvis)                                           # (N, 2, 22)
    if streamed.shape != batch.shape or batch.shape[0] != len(offline.x):
        raise ValueError(f'streamed {streamed.shape}, batch {batch.shape}, offline {offline.x.shape}')
    for c, name in enumerate(li.CHANNELS):
        np.testing.assert_allclose(streamed[:, :, c], batch[:, :, c], rtol = 0, atol = 1e-9,
                                   err_msg = f'LiveConverter vs convert_legs: {name}')
    np.testing.assert_array_equal(offline.x, batch[:, :, :16].astype(np.float32), err_msg = 'nature_frame.calibrate inputs')
    if offline.pelvis is not None:
        np.testing.assert_array_equal(offline.pelvis, batch[:, 0, 16:].astype(np.float32), err_msg = 'pelvis inputs')

    walk2 = np.flatnonzero((offline.t_s >= walk_s[0]) & (offline.t_s < walk_s[1]))        # 200 Hz walking samples
    contract = batch[walk2, :, 0]                                                          # (n, 2) deg flexion-negative
    nf.check_angle_sign(contract - np.asarray(calibration.standing_deg), args.path.stem)
    sign_note = check_sign_monitor(raw, calibration, walk2)
    span = np.zeros(len(batch), bool)
    span[walk2] = True
    signals, ends, features = ar.get_inputs(offline.x, span)                               # (N, 16), (T,), (T, 7)
    for k in np.linspace(0, len(ends) - 1, 25).astype(int):                                 # 25 windows across the walk
        live_signals, live_features = li.build_awareness_inputs(streamed[ends[k] - li.AWARENESS_WINDOW + 1:ends[k] + 1])
        np.testing.assert_allclose(live_signals[0].T, signals[ends[k] - li.AWARENESS_WINDOW + 1:ends[k] + 1],
                                   rtol = 1e-4, atol = 1e-3, err_msg = f'awareness signals at end {ends[k]}')
        np.testing.assert_allclose(live_features[0], features[k], rtol = 1e-3, atol = 1e-3,
                                   err_msg = f'rhythm features at end {ends[k]}')
    lab_note = (f'Lab Model stream within {check_lab_stream(raw, offline.t_s, walk_s, calibration.angle_sign):.1e} N m/kg '
                'of estimators.predict_lab over the walk' if raw['pelvis'] is not None else 'no pelvis IMU: Lab Model not checked')
    p1, p99 = np.percentile(contract, [1, 99], axis = 0)
    print(f'{args.path.name}: angle sign {calibration.angle_sign:+.0f}, standing {np.round(calibration.standing_deg, 1)} deg, '
          f'walking hip angle p1..p99 L {p1[0]:+.0f}..{p99[0]:+.0f} R {p1[1]:+.0f}..{p99[1]:+.0f} deg (flexion negative); '
          f'{len(raw["t_s"]):,} samples streamed == convert_legs (1e-9) == nature_frame.calibrate (float32, bit-exact); '
          f'walk-solved vs mount mediolateral axis {offline.calibration["walk_vs_mount_ml_deg"]} deg; {sign_note}; '
          f'awareness inputs match awareness_replay on 25 walking windows; {lab_note}')


if __name__ == '__main__':
    main()

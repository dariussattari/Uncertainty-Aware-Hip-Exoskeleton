"""Fails unless a recorded lab-exo walk, streamed sample by sample through ``live_inputs``, gives the same calibration
and the same Nature-frame inputs as the offline ``nature_frame.calibrate`` (D09-D11's path) on that recording.

    .venv/bin/python deployment/check_live_inputs.py [data/exo_walk/2026-11-05_pelvis/raw/HIP014.bin]

The default recording uses the 51-float layout, the firmware the board runs now (flexion-positive motor position).
"""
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

DEFAULT = REPO / 'data' / 'exo_walk' / '2026-11-05_pelvis' / 'raw' / 'HIP014.bin'


def check_lab_stream(t_s: np.ndarray, f: dict, t2: np.ndarray, walk_s: tuple) -> float:
    """The Lab Model streamed through ``live_lab_model`` vs ``estimators.predict_lab`` at every 100 Hz tick of the
    calibration walk (CPU, PyTorch). Returns the largest difference, N m/kg."""
    estimator = next(e for e in es.ESTIMATORS if e.lab)
    span = (t2 >= walk_s[0]) & (t2 < walk_s[1])
    want = es.predict_lab(t_s, f, estimator, span)[0]                                    # (N, 2), NaN off the ticks
    model = lm.load_lab_model(es.LAB_REPO / 'models.py', es.LAB_WEIGHTS, 'cpu')
    scaler = np.load(REPO / 'deployment' / 'artifacts' / 'lab_model' / 'fixed_scaler.npz')
    stream = lm.LabStream(model, scaler['mean'], scaler['scale'], 'cpu')
    pelvis = np.column_stack([f[f'pelvis_{k}_{a}'] for k in ('acc', 'gyro') for a in 'xyz'])   # (n, 6)
    side = lambda key: np.column_stack([f[f'{s}_{key}'] for s in li.SIDES])                  # noqa: E731  (n, 2)
    angle, speed = side('motor_pos'), side('motor_speed')
    acc = np.stack([np.column_stack([f[f'{s}_imu_acc_{a}'] for a in 'xyz']) for s in li.SIDES], axis = 1)
    gyr = np.stack([np.column_stack([f[f'{s}_imu_gyro_{a}'] for a in 'xyz']) for s in li.SIDES], axis = 1)
    diffs = []
    for k in range(len(t_s)):
        stream.push(lm.build_lab_rows(angle[k], speed[k], acc[k], gyr[k], pelvis[k]))
        if np.isfinite(want[2 * k]).all():                                               # a tick predict_lab scored
            diffs.append(np.abs(stream.predict() - want[2 * k]).max())
    if not diffs or max(diffs) > 1e-4:
        raise AssertionError(f'Lab Model stream vs predict_lab: {len(diffs)} ticks, max diff {max(diffs, default = np.nan):.2e}')
    return float(max(diffs))


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    records, n_dropped = exo_log.read_sd_log(path)
    t_s, f, _ = exo_log.get_uniform(records)
    angle = np.column_stack([f[f'{s}_motor_pos'] for s in li.SIDES])                     # (n, 2) firmware sign
    windows = exo_log.get_calibration_windows(exo_log.get_bouts(t_s, angle))
    stand_s, walk_s = windows['stand'], windows['walk']
    offline = nf.calibrate(records, list(stand_s), list(walk_s), path.stem, n_dropped)

    acc = np.stack([np.column_stack([f[f'{s}_imu_acc_{a}'] for a in 'xyz']) for s in li.SIDES], axis = 1)   # (n, 2, 3)
    gyr = np.stack([np.column_stack([f[f'{s}_imu_gyro_{a}'] for a in 'xyz']) for s in li.SIDES], axis = 1)  # rad/s
    stand = (t_s >= stand_s[0]) & (t_s < stand_s[1])
    walk = (t_s >= walk_s[0]) & (t_s < walk_s[1])
    frames = li.build_nature_frames(REPO / 'deployment' / 'artifacts' / 'nature_thigh_frames.npz')
    calibration = li.build_calibration(angle, acc, gyr, stand, walk, frames, 'check')
    want = np.stack([np.asarray(offline.calibration['thigh_rotations'][s]) for s in li.SIDES])
    np.testing.assert_allclose(np.asarray(calibration.rotations), want, atol = 2e-3,
                               err_msg = 'live calibration rotations differ from nature_frame.calibrate')

    converter = li.LiveConverter(li.Calibration(want.tolist(), [], [], 'offline rotations'))   # inputs given equal rotations
    live = np.concatenate([converter.push(angle[k], acc[k], gyr[k]) for k in range(len(t_s))])  # (2n - 1, 2, 8)
    x = li.to_bilateral(live)                                                                # (N, 2, 16)
    if x.shape != offline.x.shape:
        raise ValueError(f'live inputs {x.shape} vs offline {offline.x.shape}')
    for c, name in enumerate(li.CHANNELS[:8]):
        scale = np.abs(offline.x[:, :, c]).max()
        np.testing.assert_allclose(x[:, :, c], offline.x[:, :, c], atol = 1e-4 * scale + 1e-5,
                                   err_msg = f'streamed {name} differs from nature_frame.calibrate')
    walk2 = np.flatnonzero((offline.t_s >= walk_s[0]) & (offline.t_s < walk_s[1]))      # 200 Hz walking samples
    span = np.zeros(len(x), bool)
    span[walk2] = True
    signals, ends, features = ar.get_inputs(offline.x, span)                              # (N, 16), (T,), (T, 7)
    for k in np.linspace(0, len(ends) - 1, 25).astype(int):                                # 25 windows across the walk
        live_signals, live_features = li.build_awareness_inputs(x[ends[k] - li.AWARENESS_WINDOW + 1:ends[k] + 1])
        np.testing.assert_allclose(live_signals[0].T, signals[ends[k] - li.AWARENESS_WINDOW + 1:ends[k] + 1],
                                   rtol = 1e-4, atol = 1e-3, err_msg = f'awareness signals at end {ends[k]}')
        np.testing.assert_allclose(live_features[0], features[k], rtol = 1e-3, atol = 1e-3,
                                   err_msg = f'rhythm features at end {ends[k]}')
    lab_max = check_lab_stream(t_s, f, offline.t_s, walk_s)
    max_rot = np.abs(np.asarray(calibration.rotations) - want).max()
    print(f'{path.name}: {len(t_s):,} samples streamed -> {x.shape}; rotations within {max_rot:.1e} of offline; '
          f'inputs match offline per channel (1e-4 of range); awareness signals + rhythm features match awareness_replay on 25 walking windows; Lab Model stream within '
          f'{lab_max:.1e} N m/kg of estimators.predict_lab over the calibration walk; warnings {calibration.warnings or "none"}')


if __name__ == '__main__':
    main()

"""Lab-exo SD recordings -> the joint-moment estimators' input contract, and PyTorch predictions on the laptop.

    python deployment/exo_sd_replay.py convert data/exo_walk/2026-11-05
    python deployment/exo_sd_replay.py predict data/exo_walk/2026-11-05 ml/nature/estimator/runs/d08/scirob_bilateral_s*

``convert`` reads ``<session>/annotations.json`` (recording, segments, calibration bouts) and writes
``<session>/converted/<stem>.npz`` in ``replay_runner.py``'s format, so the Jetson streams the same arrays:
``x_calibrated`` (N, 2, 16) legs (left, right) unmirrored, ``channels`` (the bilateral 16), ``start`` / ``length`` (one
trial), plus ``t_s`` (N,) seconds after power-on, ``filled`` (N,) samples interpolated over recording gaps, and the
calibration. ``predict`` runs each run's best.pt (fp32, CPU, as deployed) at every second sample (100 Hz) of the 200 Hz
stream, left leg mirrored, and writes ``<session>/predictions/laptop/<run>.npz`` with ``pred`` (N, 2) N m/kg, NaN where
the 249-sample window is not complete.

Conversion (firmware fields from read_sd_log.py, all checked on the 2026-11-05 recording):
- hip angle: motor position, deg, flexion-negative as the contract (Sci-Rob's encoders are extension-positive): squats
  reach -38 deg. The lab Jetson's ``_remap_buffer`` negates it; the contract does not. Zeroed on a quiet standing bout,
  where Sci-Rob reads ~0 deg (ST medians -2.2..+1.4).
- thigh IMU: accel m/s^2 (|g| = 9.5 at rest), gyro rad/s (fitting gyro to the encoder velocity gives 51-59 deg per
  unit). Rotated into the average Nature thigh frame per leg (E41 / D08; every D08 model, Sci-Rob-trained ones
  included, was trained on Nature-frame IMUs): "up" from the quiet standing bout that zeroes the angle (the first
  seconds of a recording), the rotation about it from the walking bout (gyro axis vs encoder velocity).
- 100 Hz -> 200 Hz by linear interpolation (the models' rate; main.py upsamples the same way); recording gaps are
  interpolated too and flagged in ``filled``.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import numpy.typing as npt
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import read_sd_log as rsl  # noqa: E402
import moment_model as mm  # noqa: E402
import scirob_replay as sr  # noqa: E402  (puts ml/nature and ml/common on the path)
import features as ft  # noqa: E402

SIDES = ('l', 'r')
NATURE_SIDES = ('l', 'r')                              # nature_data.SIDES order: left, right
RATE_HZ = 200
STRIDE = 2                                               # predict at 100 Hz, as replay_runner.py
LEG8 = ['hip_angle_<leg>', 'hip_angle_<leg> (causal derivative)', *[f'thigh_imu_<leg>_{k}_{a}' for k in ('accel', 'gyro')
                                                                    for a in 'xyz']]
CHANNELS = LEG8 + [c.replace('<leg>', '<other>') for c in LEG8]                       # the bilateral 16
LAB_WEIGHTS = HERE / 'artifacts' / 'lab_model' / 'current_best_TCN.pt'
LAB_SEQ = 186                                            # interleaved rows: 93 samples of each leg
ERPM_TO_RAD_S = (1 / 32) * (np.pi / 180)                 # can_rx.py
PELVIS = slice(8, 14)
LAB_TO_FLEXION = -1.0                                    # the Lab Model outputs Sci-Rob's extension-positive moment


def get_uniform(records: npt.NDArray[np.void]) -> tuple[npt.NDArray[np.float64], dict[str, npt.NDArray], npt.NDArray[np.bool_]]:
    """Records on a gap-free 10 ms grid: time (n,) s, every field (n,) interpolated over gaps, and which were filled."""
    t_ms = records['time_ms'].astype(np.float64)
    grid = np.arange(t_ms[0], t_ms[-1] + 1, 10.0)                                     # (n,)
    fields = {k: np.interp(grid, t_ms, records[k].astype(np.float64)) for k in records.dtype.names if k not in ('head', 'foot')}
    filled = ~np.isin(grid, t_ms)
    return grid / 1e3, fields, filled


def get_legs(f: dict[str, npt.NDArray], zero_deg: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """Per leg (left, right): hip angle (n, 2) rad flexion-negative zeroed, thigh accel (n, 2, 3) m/s^2 and gyro
    (n, 2, 3) rad/s, IMU axes as recorded."""
    angle = np.deg2rad(np.column_stack([f[f'{s}_motor_pos'] for s in SIDES]) - zero_deg)
    acc = np.stack([np.column_stack([f[f'{s}_imu_acc_{a}'] for a in 'xyz']) for s in SIDES], axis = 1)
    gyr = np.stack([np.column_stack([f[f'{s}_imu_gyro_{a}'] for a in 'xyz']) for s in SIDES], axis = 1)
    return angle, acc, gyr


def upsample(t_s: npt.NDArray, x: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
    """100 Hz -> 200 Hz by linear interpolation along axis 0: (n, ...) -> (2n - 1, ...)."""
    t2 = np.arange(2 * len(t_s) - 1) / RATE_HZ + t_s[0]
    flat = x.reshape(len(t_s), -1)
    out = np.column_stack([np.interp(t2, t_s, flat[:, j]) for j in range(flat.shape[1])])
    return t2, out.reshape((len(t2),) + x.shape[1:])


def convert(session: Path) -> Path:
    """One annotated SD recording -> replay arrays (see module docstring)."""
    notes = json.loads((session / 'annotations.json').read_text())
    path = session / notes['recording']
    records, n_dropped = rsl.read_sd_log(path)
    arrays = convert_records(records, notes['calibration']['hip_angle_zero_stand'], notes['calibration']['thigh_imu_walk'],
                             path.stem, n_dropped)
    out = session / 'converted' / f'{path.stem}.npz'
    out.parent.mkdir(parents = True, exist_ok = True)
    np.savez(out, **arrays)
    print(out)
    return out


def convert_records(records: npt.NDArray[np.void], stand_s: list[float], walk_s: list[float], label: str,
                    n_dropped: int = 0) -> dict[str, npt.NDArray]:
    """SD records -> the replay arrays ``convert`` saves: angle zero and gravity "up" on the still bout ``stand_s``
    (start, end s), the rotation about gravity on the walking bout ``walk_s``."""
    t_s, f, filled = get_uniform(records)
    stand = (t_s >= stand_s[0]) & (t_s < stand_s[1])
    zero_deg = np.array([f[f'{s}_motor_pos'][stand].mean() for s in SIDES])            # (2,)
    angle, acc, gyr = get_legs(f, zero_deg)
    t2, angle = upsample(t_s, angle)                                                     # (N, 2)
    _, acc = upsample(t_s, acc)                                                          # (N, 2, 3)
    _, gyr = upsample(t_s, gyr)
    filled2 = np.interp(t2, t_s, filled.astype(float)) > 0
    a, b = walk_s
    walk = (t2 >= a) & (t2 < b)
    quiet = (t2 >= stand_s[0]) & (t2 < stand_s[1])                                       # the same still bout as the zero
    nature = sr.get_nature_frames()
    legs, rotations, warnings, walk_tilt = [], {}, [], {}
    for i, s in enumerate(NATURE_SIDES):
        # up from quiet standing (the deployment design); the heading about gravity needs walking: gyro vs encoder
        frame = sr.sg.solve_imu_frame(acc[:, i], gyr[:, i], ft.get_causal_velocity(angle[:, i]), quiet, walk)
        rotations[s] = nature[s].T @ frame                                              # recorded IMU -> Nature thigh frame
        walk_x = sr.convert_leg(angle[walk, i], acc[walk, i], gyr[walk, i], rotations[s])
        warnings += sr.check_converted(walk_x, f'{label} {s}', None)                   # Nature's up came from walking,
        g = walk_x[:, 2:5].mean(0)                                                      # ours from standing: report the gap
        walk_tilt[s] = float(np.rad2deg(np.arccos(np.clip(g @ nature[s][0] / np.linalg.norm(g), -1, 1))))
        legs.append(sr.convert_leg(angle[:, i], acc[:, i], gyr[:, i], rotations[s]))   # (N, 8)
    x = np.stack([np.concatenate([legs[0], legs[1]], axis = 1),                        # left: own leg, then the other
                  np.concatenate([legs[1], legs[0]], axis = 1)], axis = 1)             # (N, 2, 16), unmirrored
    if not np.isfinite(x).all():
        raise FloatingPointError(f'{label}: non-finite converted inputs')
    calibration = {'zero_deg': zero_deg.tolist(), 'rotations': {s: r.tolist() for s, r in rotations.items()},
                   'up_from_stand_s': list(stand_s), 'heading_from_walk_s': [a, b], 'walk_gravity_to_nature_up_deg': walk_tilt,
                   'warnings': warnings, 'dropped_unframed_records': n_dropped, 'filled_fraction_100hz': float(filled.mean())}
    print(f'{label}: {len(x):,} samples at {RATE_HZ} Hz, {t2[0]:.2f}-{t2[-1]:.2f} s; zero {np.round(zero_deg, 2)} deg; '
          f'{filled.mean():.1%} of 100 Hz samples filled; walking gravity vs Nature up '
          f'{ {k: round(v, 1) for k, v in walk_tilt.items()} } deg; {warnings or "no warnings"}')
    return {'x_calibrated': x.astype(np.float32), 'channels': np.array(CHANNELS), 'start': np.array([0]),
            'length': np.array([len(x)]), 't_s': t2, 'filled': filled2, 'calibration': np.array(json.dumps(calibration))}


@torch.inference_mode()
def predict(session: Path, runs: list[Path]) -> None:
    """Every run on every converted recording of the session, fp32 on the CPU (see module docstring)."""
    for data_path in sorted((session / 'converted').glob('*.npz')):
        data = np.load(data_path)
        for run in runs:
            pred, window = predict_run(data['x_calibrated'], [str(c) for c in data['channels']], run)
            out = session / 'predictions' / 'laptop' / f'{data_path.stem}__{run.name}.npz'
            out.parent.mkdir(parents = True, exist_ok = True)
            np.savez(out, pred = pred, t_s = data['t_s'], run = run.name, window = window, stride = STRIDE)
            print(f'{out.name}: {np.isfinite(pred[:, 0]).sum():,} ticks per leg')


@torch.inference_mode()
def predict_run(x_calibrated: npt.NDArray[np.float32], have: list[str], run: Path) -> tuple[npt.NDArray[np.float32], int]:
    """One run's best.pt on converted inputs (N, 2, 16) with channel names ``have``, fp32 CPU, every ``STRIDE``-th
    sample, left leg mirrored: (N, 2) N m/kg flexion-positive, NaN off the ticks and before a full window; and the window."""
    x = torch.from_numpy(x_calibrated)                                                    # (N, 2, 16)
    model, meta = mm.load_run(run)
    missing = [c for c in meta['channels'] if c not in have]
    if missing:
        raise ValueError(f'{run.name}: channels {missing} are not in the converted {have}')
    cols = [have.index(c) for c in meta['channels']]                                     # e.g. own leg only (8)
    window = model.model.receptive_field
    sign = torch.from_numpy(mm.get_left_sign(meta['channels']))                          # (C,)
    ends = np.arange(window - 1, len(x), STRIDE)                                          # 100 Hz ticks
    idx = torch.from_numpy(ends)[:, None] - torch.arange(window - 1, -1, -1)              # (T, W) oldest first
    pred = np.full((len(x), 2), np.nan, np.float32)
    for leg in range(2):
        w = x[idx, leg][..., cols] * (sign if leg == 0 else 1.0)                          # (T, W, C), left mirrored
        pred[ends, leg] = torch.cat([model(b.transpose(1, 2).contiguous())[:, 0]
                                     for b in w.split(1024)]).numpy()                     # (T, C, W) -> (T,)
    if not np.isfinite(pred[ends]).all():
        raise FloatingPointError(f'{run.name}: non-finite predictions')
    return pred, window


def load_lab_model(lab_repo: Path) -> tuple[torch.nn.Module, npt.NDArray, npt.NDArray]:
    """The Lab Model's PyTorch weights (the engine's source: matches it to 2e-4 N m/kg, D08) in eval mode, and the
    deployed scaler's mean and scale (14,)."""
    import importlib.util
    import pickle
    spec = importlib.util.spec_from_file_location('lab_models', lab_repo / 'models.py')   # ours is also `models`
    lab_models = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lab_models)
    model = lab_models.TCNModel(14, 1, [186, 50, 50, 50, 50], 4, 0.2)                                # export_onnx.py's hyperparameters
    model.load_state_dict(torch.load(LAB_WEIGHTS, map_location = 'cpu', weights_only = False)['model_state_dict'])
    with open(lab_repo / 'online_deployed' / 'model' / 'fixed_scaler.pkl', 'rb') as fh:
        scaler = pickle.load(fh)
    return model.eval(), scaler.mean_.astype(np.float64), scaler.scale_.astype(np.float64)


@torch.inference_mode()
def run_lab_interleaved(model: torch.nn.Module, left: npt.NDArray, right: npt.NDArray, ticks: npt.NDArray) -> npt.NDArray:
    """The Lab Model on scaled 200 Hz rows (n, 14) per leg, interleaved L, R, L, R as main.py's window_mode
    'interleaved': at sample k the left window ends on row 2k, the right on 2k + 1. (T, 2), Sci-Rob sign."""
    inter = np.empty((2 * len(left), 14), np.float32)
    inter[0::2], inter[1::2] = left, right                                                # (2n, 14)
    win = np.lib.stride_tricks.sliding_window_view(inter, LAB_SEQ, axis = 0)               # (2n - 185, 14, 186)
    out = np.empty((len(ticks), 2), np.float32)
    for leg in range(2):
        rows = 2 * ticks + leg - (LAB_SEQ - 1)
        out[:, leg] = torch.cat([model(torch.from_numpy(np.ascontiguousarray(win[c])))[:, 0]
                                 for c in np.array_split(rows, max(1, len(rows) // 4096))]).numpy()
    return out


def get_pelvis(f: dict[str, npt.NDArray], held: npt.NDArray, require: bool) -> tuple[npt.NDArray, str]:
    """The Lab Model's 6 pelvis features (n, 6) and where they came from. The 51-float firmware logs the pelvis IMU:
    accel then gyro x, y, z, as ``can_rx._remap_buffer`` (identity, unmirrored on both legs). The 39-float firmware
    does not: held at ``held`` (6,) (the scaler mean), or an error when ``require``."""
    keys = [f'pelvis_{k}_{a}' for k in ('acc', 'gyro') for a in 'xyz']
    if all(k in f for k in keys):
        out = np.column_stack([f[k] for k in keys]), 'recorded'
    elif require:
        raise ValueError('this recording has no pelvis IMU (39-float firmware); the Lab Model with the recorded pelvis '
                         'needs the 51-float layout (HipExoController 7ae7593 onward)')
    else:
        out = np.broadcast_to(held, (len(f['time_ms']), 6)), 'held at the scaler mean (no pelvis IMU logged)'
    return out


def get_lab_rows(f: dict[str, npt.NDArray], angle_sign: float, pelvis: npt.NDArray) -> npt.NDArray:
    """SD fields -> the Lab Model's 14 raw features per leg at 100 Hz, as ``can_rx._remap_buffer`` (n, 2, 14).
    ``angle_sign`` -1 is the deployed remap; the velocity keeps the deployed signs (left +, right -, both equal to
    +d(motor_pos)/dt on the 2026-11-05 recording). ``pelvis`` (n, 6) from ``get_pelvis``, the same for both legs."""
    rows = []
    for s, velo_sign in (('l', 1.0), ('r', -1.0)):
        acc = np.column_stack([-f[f'{s}_imu_acc_y'], f[f'{s}_imu_acc_x'], f[f'{s}_imu_acc_z']])
        gyr = np.column_stack([-f[f'{s}_imu_gyro_y'], f[f'{s}_imu_gyro_x'], f[f'{s}_imu_gyro_z']])
        rows.append(np.column_stack([angle_sign * np.deg2rad(f[f'{s}_motor_pos']), velo_sign * f[f'{s}_motor_speed'] * ERPM_TO_RAD_S,
                                     acc, gyr, pelvis]))
    return np.stack(rows, axis = 1)                                                       # (n, 2, 14)


def predict_lab(session: Path, lab_repo: Path, require_pelvis: bool = False) -> None:
    """The Lab Model through main.py's deployed pipeline on every converted recording: remap, 10 Hz encoder-velocity
    low-pass at 100 Hz, fixed scaler, 2x upsample (linear midpoints), interleaved window, at every 100 Hz sample.
    Writes ``predictions/laptop/<stem>__lab_model{,_angle_flipped}.npz``: ``pred`` (N, 2) N m/kg flexion-positive on
    the converted 200 Hz grid, raw (main.py's 6 Hz output filter is applied at comparison time, to every model), and
    ``pelvis`` (its source, ``get_pelvis``)."""
    for data_path in sorted((session / 'converted').glob('*.npz')):
        notes = json.loads((session / 'annotations.json').read_text())
        records, _ = rsl.read_sd_log(session / notes['recording'])
        t_s, f, _ = get_uniform(records)
        t2 = np.load(data_path)['t_s']
        if len(t2) != 2 * len(t_s) - 1:
            raise ValueError(f'{data_path.name}: {len(t2)} converted samples, expected {2 * len(t_s) - 1}')
        preds, source = predict_lab_fields(t_s, f, lab_repo, require_pelvis)
        print(f'{data_path.stem}: pelvis IMU {source}')
        for name, pred in preds.items():
            out = session / 'predictions' / 'laptop' / f'{data_path.stem}__{name}.npz'
            out.parent.mkdir(parents = True, exist_ok = True)
            np.savez(out, pred = pred, t_s = t2, run = name, window = LAB_SEQ, stride = STRIDE, pelvis = source)
            print(f'{out.name}: {np.isfinite(pred[:, 0]).sum():,} ticks per leg')


def predict_lab_fields(t_s: npt.NDArray, f: dict[str, npt.NDArray], lab_repo: Path, require_pelvis: bool = False
                       ) -> tuple[dict[str, npt.NDArray[np.float32]], str]:
    """``predict_lab`` on ``get_uniform`` output: {'lab_model', 'lab_model_angle_flipped'} -> (2n - 1, 2) N m/kg
    flexion-positive on the converted 200 Hz grid, NaN off the ticks; and where the pelvis IMU came from."""
    from scipy.signal import butter, lfilter, lfilter_zi
    model, mean, scale = load_lab_model(lab_repo)
    b, a = butter(2, 10.0, fs = 100)
    pelvis, source = get_pelvis(f, mean[PELVIS], require_pelvis)                        # (n, 6)
    preds = {}
    for name, angle_sign in (('lab_model', -1.0), ('lab_model_angle_flipped', 1.0)):
        raw = get_lab_rows(f, angle_sign, pelvis)                                          # (n, 2, 14)
        v = raw[:, :, 1]
        raw[:, :, 1] = np.stack([lfilter(b, a, v[:, k], zi = lfilter_zi(b, a) * v[0, k])[0] for k in range(2)], 1)
        _, up = upsample(t_s, (raw - mean) / scale)                                       # (N, 2, 14) at 200 Hz
        ticks = np.arange(0, len(up), 2)                                                  # every 100 Hz sample
        ticks = ticks[2 * ticks >= LAB_SEQ]                                               # full interleaved window
        pred = np.full((len(up), 2), np.nan, np.float32)
        pred[ticks] = LAB_TO_FLEXION * run_lab_interleaved(model, up[:, 0].astype(np.float32), up[:, 1].astype(np.float32), ticks)
        if not np.isfinite(pred[ticks]).all():
            raise FloatingPointError(f'{name}: non-finite predictions')
        preds[name] = pred
    return preds, source


def check_lab_pelvis(lab_repo: Path, data_root: Path, stride: int = 40) -> None:
    """The cost of holding the pelvis IMU at the scaler mean: Lab Model RMSE on Sci-Rob test level walking
    (AB25-AB34, LG, unmirrored as deployed, interleaved, at the present sample), real pelvis vs frozen."""
    sys.path.insert(0, str(lab_repo / 'offline_validation'))
    import dataset
    model, mean, scale = load_lab_model(lab_repo)
    err: dict[str, list[npt.NDArray]] = {'real pelvis': [], 'pelvis held at the scaler mean': []}
    trials = dataset.find_trials(str(data_root), modes = ('LG',), participants = [f'AB{i}' for i in range(25, 35)])
    for _, _, tdir in trials:
        trial = dataset.load_trial(tdir, mirror_left = False)
        legs = [((trial[s] - mean) / scale).astype(np.float32) for s in ('left', 'right')]
        gt = np.column_stack([trial['gt_l'], trial['gt_r']])                              # (n, 2) Sci-Rob sign
        ticks = np.arange(LAB_SEQ // 2 + 1, len(gt), stride)
        for key in err:
            if key != 'real pelvis':
                legs = [np.concatenate([x[:, :8], np.zeros_like(x[:, 8:])], axis = 1) for x in legs]
            ok_rows = np.isfinite(np.concatenate(legs, axis = 1)).all(1)
            p = run_lab_interleaved(model, np.nan_to_num(legs[0]), np.nan_to_num(legs[1]), ticks)
            ok = np.isfinite(gt[ticks]) & np.array([ok_rows[max(0, k - LAB_SEQ // 2):k + 1].all() for k in ticks])[:, None]
            err[key].append((p - gt[ticks])[ok])
    for key, e in err.items():
        e = np.concatenate(e)
        print(f'{key}: RMSE {np.sqrt(np.mean(e ** 2)):.3f} N m/kg over {len(e):,} windows ({len(trials)} LG trials)')


def collect_jetson(session: Path) -> None:
    """``replay_runner.py --data <session>/converted --out jetson_<run>`` outputs, pulled back to the same place, ->
    ``predictions/jetson/<stem>__<run>.npz`` (``pred``, ``t_s``, ``run``, ``engine_ms``, ``step_ms``), the laptop layout."""
    found = sorted((session / 'converted' / 'predictions').glob('jetson_*/*.npz'))
    if not found:
        raise FileNotFoundError(f'no Jetson outputs in {session / "converted" / "predictions"}')
    for f in found:
        run = f.parent.name.removeprefix('jetson_')
        d = np.load(f)
        t_s = np.load(session / 'converted' / f.name)['t_s']
        out = session / 'predictions' / 'jetson' / f'{f.stem}__{run}.npz'
        out.parent.mkdir(parents = True, exist_ok = True)
        np.savez(out, pred = d['pred_calibrated'], t_s = t_s, run = run, engine_ms = d['engine_ms'], step_ms = d['step_ms'])
        print(f'{out.name}: step p99 {np.percentile(d["step_ms"], 99):.2f} ms')


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__.split('\n')[0])
    parser.add_argument('step', choices = ('convert', 'predict', 'lab', 'lab-check', 'collect'))
    parser.add_argument('session', type = Path, help = 'session folder; for lab-check, the Molinaro raw data root')
    parser.add_argument('runs', nargs = '*', type = Path)
    parser.add_argument('--lab-repo', type = Path, default = HERE.parents[1] / 'HipExoGPUCode')
    parser.add_argument('--require-pelvis', action = 'store_true', help = 'lab: fail unless the recording logs the pelvis IMU')
    args = parser.parse_args()
    if args.step == 'convert':
        convert(args.session)
    elif args.step == 'predict':
        predict(args.session, args.runs)
    elif args.step == 'collect':
        collect_jetson(args.session)
    elif args.step == 'lab':
        predict_lab(args.session, args.lab_repo, args.require_pelvis)
    else:
        check_lab_pelvis(args.lab_repo, args.session)


if __name__ == '__main__':
    main()

"""Joint-moment estimator dataset ablation (D08): the Nature and Sci-Rob data in one input contract, so every model can
be trained on either dataset and scored on both.

    .venv/bin/python ml/nature/estimator/jme_data.py nature     # data/processed_nature/jme22/ (needs moment_data.py's arrays)
    .venv/bin/python ml/nature/estimator/jme_data.py scirob     # data/processed_scirob/jme22/ (reads data/molinaro-raw)

The contract is B1's (Nature conventions: hip angle deg, extension-positive as published, its causal derivative deg/s,
IMU accel m/s^2 and gyro deg/s in the average Nature IMU frame), widened to 22 channels per estimated leg:

    own leg     hip angle, its derivative, thigh accel xyz, thigh gyro xyz   (8, names as train_moment.INPUTS['hip_thigh'])
    pelvis      pelvis accel xyz, gyro xyz                                   (6)
    other leg   the same 8 channels of the other leg                         (8)

For the left leg the whole body is mirrored in the sagittal plane (moment_data.MIRRORED: accel z, gyro x and gyro y of
every IMU negated), so one unilateral model serves both legs: the left leg looks like a right leg, the right leg like a
left one. ``train_moment.INPUTS`` picks subsets: hip_thigh (8), hip_thigh_pelvis (14, the Science Robotics model's
sensors), bilateral (16, both legs without the pelvis).

Both directories have moment_data's layout (inputs.npy (n, 2, 22), targets.npy (n, 2, 2) hip and knee, estimate.npy,
windows.parquet, meta.json), so ``train_moment.load_data`` reads either. Targets: total hip moment 10 samples (50 ms)
behind the window's end, N m/kg, OpenSim flexion-positive. ``estimate``: the study's own estimator (Nature Estimator /
Sci Robotics Estimator; the Nature one kept as published, hip extension-positive: flip with
``score_moment.DEPLOYED_SIGN``), shifted by the same 10 samples so that it is scored against the same target sample as each
model, i.e. at its own time (D03's rule).

Nature: built from ``data/processed_nature/moment`` (same samples, targets and windows, the 14 / 4 / 4 split) plus the
pelvis IMU from each recording's Virtual_IMUs.csv (Nature's IMUs are all virtual, from motion capture). Windows whose
22 channels are not all finite are dropped.

Sci-Rob: the custom exo, AB10-AB34 (GEMS AB01-AB09 left out), every mode with inverse dynamics. Split fixed before
training: ``TEST`` = AB25-AB34, the participants the Lab Model (HipExoTraining's split) never saw; ``VAL`` = four of the
rest, one per phase-2 / phase-3 block, for early stopping and model selection; the other 11 train. IMUs are rotated into
the average Nature frame per person on their slowest level-walking trial: the thighs as in ``deployment/scirob_replay.py``
(E41's calibration); the pelvis by ``get_pelvis_frame``.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys

import numpy as np
import numpy.typing as npt
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / 'deployment'))
sys.path.insert(0, str(HERE.parent / 'awareness'))
import scirob_replay as sr  # noqa: E402  (puts ml/nature and ml/common on the path)
import nature_data as nt  # noqa: E402
import features as ft  # noqa: E402
import signals as sg  # noqa: E402
import ae_data as ad  # noqa: E402
from moment_data import HIP_DELAY, STRIDE, WINDOW, get_valid_ends, shift_back  # noqa: E402

NATURE_MOMENT = REPO / 'data' / 'processed_nature' / 'moment'
OUT = {'nature': REPO / 'data' / 'processed_nature' / 'jme22', 'scirob': REPO / 'data' / 'processed_scirob' / 'jme22'}
LEG8 = ['hip_angle_{s}', 'hip_angle_{s} (causal derivative)', *[f'thigh_imu_{{s}}_{k}_{a}' for k in ('accel', 'gyro') for a in 'xyz']]
PELVIS = [f'pelvis_imu_{k}_{a}' for k in ('accel', 'gyro') for a in 'xyz']
CHANNELS = [c.format(s = '<leg>') for c in LEG8] + PELVIS + [c.format(s = '<other>') for c in LEG8]
MIRRORED = ('accel_z', 'gyro_x', 'gyro_y')
SIGN22 = np.array([-1.0 if c.endswith(MIRRORED) else 1.0 for c in CHANNELS], np.float32)   # whole-body mirror
SIGN8, SIGN6 = SIGN22[:8], SIGN22[8:14]
TEST = tuple(f'AB{i}' for i in range(25, 35))
VAL = ('AB12', 'AB15', 'AB19', 'AB22')
SCIROB_PHASES = (2, 3, 4)
SCIROB_SIGN = -1.0                       # Sci-Rob moment and trq_est are extension-positive (D03)
SCIROB_EXO = ['enc_angle_l', 'enc_angle_r', *nt.SCIROB_16[:6], *nt.SCIROB_16[8:14], *[f'pelvis_{k}_{a}' for k in ('accel', 'gyro')
                                                                                         for a in 'xyz'], 'trq_est_l', 'trq_est_r']
SCIROB_FILES = {'exo': {c: c for c in SCIROB_EXO}, 'moment': {f'hip_moment_{s}': f'moment_{s}' for s in nt.SIDES}}
MIN_PELVIS_CORR = 0.3                    # below this the pelvis mediolateral axis falls back to the cohort's
WORKERS = 8


# ----------------------------------------------------------------------------- the contract

def assemble(legs: npt.NDArray[np.float32], pelvis: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Per-leg 22-channel inputs from unmirrored per-leg 8-channel signals and the pelvis.
    legs (n, 2, 8) [left, right], pelvis (n, 6) -> (n, 2, 22), the left leg's row whole-body mirrored."""
    right = np.concatenate([legs[:, 1], pelvis, legs[:, 0]], axis = 1)                    # (n, 22)
    left = np.concatenate([legs[:, 0], pelvis, legs[:, 1]], axis = 1) * SIGN22            # (n, 22)
    return np.stack([left, right], axis = 1).astype(np.float32)


def get_pelvis_frame(acc: npt.NDArray, gyr: npt.NDArray, thigh_ml_rate: npt.NDArray, hip_velocity: npt.NDArray
                     ) -> tuple[npt.NDArray[np.float64], float]:
    """Pelvis anatomical axes (rows: up, mediolateral, anterior) in pelvis-IMU coordinates from one walking bout, and
    how well the mediolateral axis is determined.

    up: the mean accelerometer reading. Mediolateral: a thigh's sagittal angular rate is the pelvis's plus the hip
    joint's, so regressing each thigh's (Nature-frame) sagittal gyro on its hip encoder velocity leaves the pelvis's
    sagittal rate as the residual (averaged over legs); the pelvis gyro direction that best reproduces it is the
    mediolateral axis. Defined the same way on both datasets, so the axes agree in sign.
    acc, gyr (n, 3) in IMU coordinates, gyr deg/s; thigh_ml_rate, hip_velocity (n, 2) deg/s -> (3, 3), correlation.
    """
    ok = np.isfinite(acc).all(1) & np.isfinite(gyr).all(1) & np.isfinite(thigh_ml_rate).all(1) & np.isfinite(hip_velocity).all(1)
    up = acc[ok].mean(0)
    up = up / np.linalg.norm(up)
    residuals = []
    for leg in range(2):
        a = np.column_stack([hip_velocity[ok, leg], np.ones(ok.sum())])
        coef = np.linalg.lstsq(a, thigh_ml_rate[ok, leg], rcond = None)[0]
        residuals.append(thigh_ml_rate[ok, leg] - a @ coef)
    r = np.mean(residuals, axis = 0)
    g = gyr[ok] - gyr[ok].mean(0)
    w = np.linalg.lstsq(g, r - r.mean(), rcond = None)[0]
    ml = w - (w @ up) * up
    ml = ml / np.linalg.norm(ml)
    return np.vstack([up, ml, np.cross(up, ml)]), float(sg.get_corr(g @ ml, r))


def get_nature_walks(n_subjects: int | None = None) -> pd.DataFrame:
    """The first normal_walk recording of each Nature training participant (the calibration reference)."""
    split = json.loads((NATURE_MOMENT / 'meta.json').read_text())['split']
    inv = pd.read_parquet(nt.CACHE / 'samples_inventory.parquet')
    walks = inv[(inv['task'] == 'normal_walk') & inv['subject'].isin(split['train'])].groupby('subject').head(1)
    return walks.head(n_subjects) if n_subjects else walks


def get_nature_pelvis_frame() -> tuple[npt.NDArray[np.float64], list[float]]:
    """Average Nature pelvis anatomical frame over the training participants' walking, and each one's correlation."""
    frames, corrs = [], []
    for r in get_nature_walks().itertuples():
        folder = nt.NATURE / r.path
        v = pd.read_csv(folder / 'Virtual_IMUs.csv', usecols = PELVIS)
        e = pd.read_csv(folder / 'Exo.csv', usecols = [f'thigh_imu_{s}_gyro_z' for s in nt.SIDES] + [f'hip_angle_{s}' for s in nt.SIDES])
        rate = e[[f'thigh_imu_{s}_gyro_z' for s in nt.SIDES]].to_numpy(float)
        vel = np.column_stack([ft.get_causal_velocity(e[f'hip_angle_{s}'].to_numpy(float)) for s in nt.SIDES])
        frame, c = get_pelvis_frame(v[PELVIS[:3]].to_numpy(float), v[PELVIS[3:]].to_numpy(float), rate, vel)
        frames.append(frame)
        corrs.append(c)
    return sr.get_mean_rotation(frames), corrs


# ----------------------------------------------------------------------------- Nature

def read_nature_pelvis(job: tuple[str, int]) -> npt.NDArray[np.float32]:
    """Worker: one recording's pelvis IMU (n, 6)."""
    path, n = job
    p = pd.read_csv(nt.NATURE / path / 'Virtual_IMUs.csv', usecols = PELVIS)[PELVIS].to_numpy(np.float32)
    if len(p) != n:
        raise ValueError(f'{path}: Virtual_IMUs has {len(p)} rows; the inventory says {n}')
    return p


def get_window_mask(x: npt.NDArray[np.float32], starts: npt.NDArray[np.int64], legs: npt.NDArray[np.int64], window: int
                    ) -> npt.NDArray[np.bool_]:
    """Windows whose every channel is finite. x (n, 2, C), starts / legs (k,) -> (k,)."""
    keep = np.zeros(len(starts), bool)
    for leg in range(2):
        bad = np.r_[0, np.cumsum(~np.isfinite(x[:, leg]).all(axis = 1))]       # (n + 1,) running count
        m = legs == leg
        keep[m] = (bad[starts[m] + window] - bad[starts[m]]) == 0
    return keep


def build_nature(out: Path, workers: int = WORKERS) -> None:
    meta = json.loads((NATURE_MOMENT / 'meta.json').read_text())
    inputs = np.load(NATURE_MOMENT / 'inputs.npy', mmap_mode = 'r')                       # (n, 2, 25), left mirrored
    idx = [meta['channels'].index(c.format(s = '<leg>')) for c in LEG8]
    inventory = pd.read_parquet(nt.CACHE / 'samples_inventory.parquet')
    offsets = np.r_[0, np.cumsum(inventory['n_samples'].to_numpy())]
    if offsets[-1] != meta['n_samples']:
        raise ValueError(f'inventory has {offsets[-1]} samples; {NATURE_MOMENT} was built from {meta["n_samples"]}')
    out.mkdir(parents = True, exist_ok = True)
    x = np.lib.format.open_memmap(out / 'inputs.npy', mode = 'w+', dtype = np.float32, shape = (meta['n_samples'], 2, len(CHANNELS)))
    estimate = np.load(NATURE_MOMENT / 'estimate.npy')
    shifted = np.full_like(estimate, np.nan)
    jobs = [(r.path, int(r.n_samples)) for r in inventory.itertuples()]
    with ProcessPoolExecutor(workers) as pool:
        for rec, pelvis in enumerate(pool.map(read_nature_pelvis, jobs, chunksize = 4)):
            a, b = offsets[rec], offsets[rec + 1]
            legs = np.asarray(inputs[a:b][:, :, idx])                                    # (n, 2, 8)
            legs[:, 0] *= SIGN8                                                           # unmirror the stored left leg
            x[a:b] = assemble(legs, pelvis)
            for leg in range(2):
                for j in range(2):
                    shifted[a:b, leg, j] = shift_back(estimate[a:b, leg, j].astype(float), HIP_DELAY)
    x.flush()
    windows = pd.read_parquet(NATURE_MOMENT / 'windows.parquet')
    keep = get_window_mask(x, windows['start'].to_numpy(np.int64), windows['leg'].to_numpy(np.int64), meta['window'])
    del x
    windows = windows[keep].reset_index(drop = True)
    for name in ('targets.npy',):
        target = out / name
        if target.exists():
            target.unlink()
        os.link(NATURE_MOMENT / name, target)                                             # same targets, no copy
    np.save(out / 'estimate.npy', shifted)
    windows.to_parquet(out / 'windows.parquet', index = False)
    _, corrs = get_nature_pelvis_frame()
    write_meta(out, {**{k: meta[k] for k in ('window', 'stride', 'hip_delay', 'rate_hz', 'split', 'n_samples')},
                     'source': str(NATURE_MOMENT.relative_to(REPO)), 'source_version': meta['data_version'],
                     'dropped_windows': int((~keep).sum()), 'nature_pelvis_ml_corr': corrs,
                     'estimate': 'Nature Estimator (Exo.csv *_torque_estimated) shifted back hip_delay samples'})
    print(f'Nature: {len(windows):,} windows ({int((~keep).sum()):,} dropped for a non-finite channel) -> {out}')


# ----------------------------------------------------------------------------- Sci-Rob

def read_scirob(path: str) -> pd.DataFrame:
    return nt.read_columns(nt.SCIROB / path, SCIROB_FILES)


def get_scirob_signals(d: pd.DataFrame) -> dict[str, npt.NDArray]:
    """One trial's signals as recorded: per leg (left, right) angle (n, 2) rad, thigh accel / gyro (n, 2, 3); pelvis."""
    legs = [sr.get_leg(d, s) for s in nt.SIDES]
    return {'angle': np.column_stack([l[0] for l in legs]), 'acc': np.stack([l[1] for l in legs], 1),
            'gyr': np.stack([l[2] for l in legs], 1), 'pacc': d[[f'pelvis_accel_{a}' for a in 'xyz']].to_numpy(float),
            'pgyr': np.rad2deg(d[[f'pelvis_gyro_{a}' for a in 'xyz']].to_numpy(float))}


def convert_trial(sig: dict[str, npt.NDArray], thigh_rot: dict[str, npt.NDArray], pelvis_rot: npt.NDArray) -> npt.NDArray[np.float32]:
    """The 22-channel contract for one trial: (n, 2, 22)."""
    legs = np.stack([sr.convert_leg(sig['angle'][:, i], sig['acc'][:, i], sig['gyr'][:, i], thigh_rot[s])
                     for i, s in enumerate(nt.SIDES)], axis = 1)                            # (n, 2, 8)
    pelvis = np.column_stack([sig['pacc'] @ pelvis_rot.T, sig['pgyr'] @ pelvis_rot.T]).astype(np.float32)
    return assemble(legs, pelvis)


def get_split(subject: str) -> str:
    return 'test' if subject in TEST else 'val' if subject in VAL else 'train'


def build_scirob(out: Path, workers: int = WORKERS) -> None:
    inventory = nt.build_scirob_inventory(phases = SCIROB_PHASES)
    inventory = inventory[inventory['subject'].str[2:].astype(int) >= 10].reset_index(drop = True)   # custom exo only
    nature_thigh = sr.get_nature_frames()
    nature_pelvis, nature_corrs = get_nature_pelvis_frame()
    with ProcessPoolExecutor(workers) as pool:
        trials = dict(zip(inventory['rec'], pool.map(read_scirob, inventory['path'], chunksize = 4)))
    # per person: thigh rotations (E41) and the pelvis frame on the slowest level-walking trial
    calib, frames = {}, {}
    for subject, rows in inventory.groupby('subject'):
        rec = int(rows[rows['mode'] == 'LG'].sort_values(['speed', 'rec']).iloc[0]['rec'])
        sig = get_scirob_signals(trials[rec])
        thigh = {}
        for i, s in enumerate(nt.SIDES):
            frame = sr.get_frame(sig['acc'][:, i], sig['gyr'][:, i], ft.get_causal_velocity(sig['angle'][:, i]))
            thigh[s] = nature_thigh[s].T @ frame
            sr.check_converted(sr.convert_leg(sig['angle'][:, i], sig['acc'][:, i], sig['gyr'][:, i], thigh[s]),
                               f'{subject} {s}', nature_thigh[s][0])
        legs = np.stack([sr.convert_leg(sig['angle'][:, i], sig['acc'][:, i], sig['gyr'][:, i], thigh[s])
                         for i, s in enumerate(nt.SIDES)], axis = 1)                       # (n, 2, 8)
        pframe, corr = get_pelvis_frame(sig['pacc'], sig['pgyr'], legs[:, :, 7], legs[:, :, 1])
        calib[subject] = {'rec': rec, 'thigh': thigh}
        frames[subject] = (pframe, corr)
    good = [f for f, c in frames.values() if c >= MIN_PELVIS_CORR]
    if not good:
        raise ValueError(f'no participant\'s pelvis mediolateral axis is determined (corr >= {MIN_PELVIS_CORR})')
    cohort_ml = sr.get_mean_rotation(good)[1]
    report = {}
    for subject, (pframe, corr) in frames.items():
        if corr < MIN_PELVIS_CORR:                                                        # keep own up, cohort mediolateral
            up = pframe[0]
            ml = cohort_ml - (cohort_ml @ up) * up
            ml = ml / np.linalg.norm(ml)
            pframe = np.vstack([up, ml, np.cross(up, ml)])
        calib[subject]['pelvis'] = nature_pelvis.T @ pframe
        report[subject] = {'calibration_rec': calib[subject]['rec'], 'pelvis_ml_corr': round(corr, 3),
                           'pelvis_fallback': bool(corr < MIN_PELVIS_CORR),
                           'rotations': {**{f'thigh_{s}': calib[subject]['thigh'][s].tolist() for s in nt.SIDES},
                                         'pelvis': calib[subject]['pelvis'].tolist()}}   # Sci-Rob IMU -> Nature frame
    # arrays
    xs, ys, est, rows, offset = [], [], [], [], 0
    for r in inventory.itertuples():
        d = trials[r.rec]
        c = calib[r.subject]
        x = convert_trial(get_scirob_signals(d), c['thigh'], c['pelvis'])                  # (n, 2, 22)
        y = np.full((len(d), 2, 2), np.nan, np.float32)
        e = np.full((len(d), 2, 2), np.nan, np.float32)
        for leg, s in enumerate(nt.SIDES):
            y[:, leg, 0] = SCIROB_SIGN * shift_back(d[f'moment_{s}'].to_numpy(float), HIP_DELAY)
            e[:, leg, 0] = SCIROB_SIGN * shift_back(d[f'trq_est_{s}'].to_numpy(float), HIP_DELAY)
            ends = get_valid_ends(x[:, leg], np.ones(len(d), bool), y[:, leg])
            rows.append(pd.DataFrame({'start': offset + ends - (WINDOW - 1), 'rec': np.int32(r.rec), 'end': ends.astype(np.int32),
                                      'leg': np.int8(leg), 'subject': r.subject, 'phase': str(r.phase), 'task': r.mode,
                                      'trial': r.trial, 'speed': r.speed}))
        xs.append(x)
        ys.append(y)
        est.append(e)
        offset += len(d)
    windows = pd.concat(rows, ignore_index = True)
    windows['direction'] = 'none'
    windows['controller_class'] = 'scirob'
    windows['split'] = windows['subject'].map(get_split)
    windows['paper_train'] = True                                                           # every mode trains
    for col in ('subject', 'phase', 'task', 'trial', 'direction', 'controller_class', 'split'):
        windows[col] = windows[col].astype('category')
    out.mkdir(parents = True, exist_ok = True)
    np.save(out / 'inputs.npy', np.concatenate(xs))
    np.save(out / 'targets.npy', np.concatenate(ys))
    np.save(out / 'estimate.npy', np.concatenate(est))
    windows.to_parquet(out / 'windows.parquet', index = False)
    split = {k: sorted(windows.loc[windows['split'] == k, 'subject'].unique().astype(str)) for k in ('train', 'val', 'test')}
    write_meta(out, {'window': WINDOW, 'stride': STRIDE, 'hip_delay': HIP_DELAY, 'rate_hz': nt.RATE_HZ, 'split': split,
                     'n_samples': offset, 'phases': list(SCIROB_PHASES), 'calibration': report,
                     'nature_pelvis_ml_corr': nature_corrs, 'target_sign': SCIROB_SIGN,
                     'estimate': 'Sci Robotics Estimator (exo.csv trq_est), sign flipped, shifted back hip_delay samples'})
    print(f'Sci-Rob: {len(windows):,} windows, {offset / nt.RATE_HZ / 3600:.2f} h -> {out}')
    print(windows.pivot_table(index = 'task', columns = 'split', values = 'start', aggfunc = 'size', observed = True))
    print('pelvis calibration:', json.dumps({k: {q: v[q] for q in ('pelvis_ml_corr', 'pelvis_fallback')} for k, v in report.items()}))


def write_meta(out: Path, extra: dict) -> None:
    version = ad.get_data_version(*(out / f for f in ('inputs.npy', 'targets.npy', 'windows.parquet')))
    meta = {'channels': CHANNELS, 'mirrored_on_left': 'whole body: ' + ', '.join(MIRRORED) + ' of every IMU',
            'legs': list(nt.SIDES), 'targets': ['total hip moment (t - hip_delay)', 'total knee moment (t)'],
            'units': 'N m/kg, OpenSim signs', **extra, 'data_version': version}
    (out / 'meta.json').write_text(json.dumps(meta, indent = 2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = __doc__.split('\n')[0])
    parser.add_argument('dataset', choices = list(OUT))
    a = parser.parse_args()
    (build_nature if a.dataset == 'nature' else build_scirob)(OUT[a.dataset])

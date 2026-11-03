"""D08: the Lab Model (dev/lucien TCN engine) on exactly the Sci-Rob test windows D08 scores, on the Jetson.

    # on the Mac: the requested rows (D08's window ends minus HIP_DELAY), and the script, to the Jetson
    .venv/bin/python deployment/lab_model_windows.py --requests-out data/replay/scirob/lab_model_requests.npz
    # on the Jetson (TensorRT 10.7 venv; the engine does not load under the system 10.3)
    . ~/venvs/lab107/env.sh && python ~/hip-exo/deployment/lab_model_windows.py --requests ~/d08_lab/requests.npz \\
        --config ~/d08_lab/config.yaml --out ~/d08_lab/windows
    # anywhere, PyTorch weights (same model as the engine, see run_streams_torch)
    .venv/bin/python deployment/lab_model_windows.py --streams data/replay/scirob/lab_model_nature_streams.npz \\
        --config <config.yaml> --weights <current_best_TCN.pt> --out data/replay/scirob/lab_model_nature.npz

The lab's own offline path does the input work (``HipExoGPUCode/offline_validation``: ``dataset.load_trial`` with the
config's mirroring, its fixed scaler, ``online_deployed/engine.run_on_window``), so the model sees what its own
validation fed it; only the rows run are D08's instead of every sample. Output per trial: ``<subject>/<trial>.csv.gz``
with ``pred_l``, ``pred_r`` (NaN where not requested), ``gt_l``, ``gt_r`` (Sci-Rob signs), the files
``analyze_d08.load_lab`` reads.

Cross-dataset, approximate (``--nature-out`` on the Mac, ``--streams`` on the Jetson): the Nature test recordings mapped
into the Lab Model's raw Sci-Rob inputs: hip angle and velocity in rad and rad/s (velocity = sample difference of the
angle, low-passed causally at 10 Hz, 2nd order: reproduces Sci-Rob's ``enc_velo`` to nRMSE 0.12), each IMU rotated from the Nature frame back by the Sci-Rob cohort's average
calibration rotation (``jme_data.py`` meta), gyro in rad/s, left leg unmirrored (the deployed config). An average
mounting, not each Nature person's: flagged approximate in D08.
"""
import argparse
import os
from pathlib import Path
import sys
import time

import numpy as np

LAB_REPO = Path(os.environ.get('HIPEXO_LAB_REPO', Path.home() / 'HipExoGPUCode'))


def write_requests(out: Path) -> None:
    """Every Sci-Rob test window of D08 as (subject, trial, leg, row): the Lab Model's window ends HIP_DELAY earlier."""
    import pandas as pd
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ml' / 'nature' / 'estimator'))
    from jme_data import OUT
    from moment_data import HIP_DELAY
    w = pd.read_parquet(OUT['scirob'] / 'windows.parquet', columns = ['subject', 'trial', 'leg', 'end', 'split'])
    w = w[w['split'] == 'test']
    np.savez(out, subject = np.array(w['subject'].astype(str), dtype = str), trial = np.array(w['trial'].astype(str), dtype = str),
             leg = w['leg'].to_numpy(np.int8), row = (w['end'] - HIP_DELAY).to_numpy(np.int64))
    print(f'{len(w):,} windows, {w.groupby(["subject", "trial"], observed = True).ngroups} trials -> {out}')


def write_nature_streams(out: Path) -> None:
    """Nature test recordings as the Lab Model's 14 raw features per leg, and the D08 test windows' rows in them."""
    import json
    import pandas as pd
    from scipy.signal import butter, lfilter
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ml' / 'nature' / 'estimator'))
    from jme_data import OUT, SIGN22
    from moment_data import HIP_DELAY
    import scirob_replay as sr
    meta = json.loads((OUT['scirob'] / 'meta.json').read_text())
    rot = {k: sr.get_mean_rotation([np.array(c['rotations'][k]) for c in meta['calibration'].values()])
           for k in ('thigh_l', 'thigh_r', 'pelvis')}                         # Sci-Rob IMU -> Nature, cohort average
    x = np.load(OUT['nature'] / 'inputs.npy', mmap_mode = 'r')               # (n, 2, 22)
    w = pd.read_parquet(OUT['nature'] / 'windows.parquet', columns = ['start', 'rec', 'leg', 'split'])
    rows = np.flatnonzero((w['split'] == 'test').to_numpy())
    w = w.iloc[rows]
    b, a = butter(2, 10, fs = 200)
    feats, req_row, offset = [], np.empty(len(w), np.int64), 0
    for rec, idx in w.groupby('rec').indices.items():
        lo = int(w['start'].to_numpy()[idx].min())
        hi = int(w['start'].to_numpy()[idx].max()) + 249                    # this recording's span the windows need
        right = np.asarray(x[lo:hi, 1]).astype(float)                       # unmirrored right-leg rows
        left = np.asarray(x[lo:hi, 0]).astype(float) * SIGN22               # unmirror the left-leg rows
        per_leg = []
        for row22, side in ((left, 'l'), (right, 'r')):
            angle = np.deg2rad(row22[:, 0])
            vel = lfilter(b, a, np.nan_to_num(np.r_[0, np.diff(angle)] * 200))   # Sci-Rob enc_velo: nRMSE 0.12 on 3 trials
            thigh = rot[f'thigh_{side}']
            per_leg.append(np.column_stack([angle, vel, row22[:, 2:5] @ thigh, np.deg2rad(row22[:, 5:8] @ thigh),
                                            row22[:, 8:11] @ rot['pelvis'], np.deg2rad(row22[:, 11:14] @ rot['pelvis'])]))
        feats.append(np.stack(per_leg, axis = 1).astype(np.float32))         # (m, 2, 14); v_scirob = R^T v_nature
        req_row[idx] = offset + w['start'].to_numpy()[idx] - lo + 248 - HIP_DELAY
        offset += hi - lo
    np.savez(out, feats = np.concatenate(feats), row = req_row, leg = w['leg'].to_numpy(np.int8), window = rows)
    print(f'{len(rows):,} Nature test windows, {offset / 200 / 3600:.2f} h of streams -> {out}')


def run_streams(streams: Path, config_path: Path, out: Path) -> None:
    """The Lab Model on prepared feature streams: writes ``out`` (npz: window, pred)."""
    import yaml
    sys.path.insert(0, str(LAB_REPO / 'offline_validation'))
    sys.path.insert(0, str(LAB_REPO / 'online_deployed'))
    import dataset
    import engine
    config = yaml.safe_load(config_path.read_text())
    seq_len = int(config['sequence_length'])
    eng = engine.get_engine(str(LAB_REPO / config['engine_path']))
    ctx = eng.create_execution_context()
    inputs, outputs, bindings, stream = engine.allocate_buffers(eng)
    scaler = dataset.load_fixed_scaler(str(LAB_REPO / config['scaler_path']))
    d = np.load(streams)
    pred = np.full(len(d['row']), np.nan)
    t0 = time.time()
    for leg in (0, 1):
        features = scaler.transform(d['feats'][:, leg]).astype(np.float32, copy = False)
        valid = dataset.valid_window_mask(features, seq_len)
        for k in np.flatnonzero(d['leg'] == leg):
            i = d['row'][k]
            if valid[i]:
                pred[k] = engine.run_on_window(features[i - seq_len + 1:i + 1], eng, ctx, inputs, outputs, bindings, stream)
            if k % 100_000 == 0:
                print(f'{k:,}/{len(pred):,} windows, {(time.time() - t0) / 60:.1f} min', flush = True)
    np.savez(out, window = d['window'], pred = pred)
    print(f'done: {np.isfinite(pred).sum():,} windows in {(time.time() - t0) / 60:.1f} min -> {out}', flush = True)
    del ctx, eng


def run_streams_torch(streams: Path, config_path: Path, weights: Path, out: Path, device: str) -> None:
    """The Lab Model's PyTorch weights on prepared streams, anywhere (no TensorRT): writes ``out`` (npz: window, pred).

    ``current_best_TCN.pt`` (holylabs ``ppalanivelurajmohan/results/model``) is the engine's source (``export_onnx.py``):
    on 27,172 Sci-Rob test windows it matches the fp16 engine to median 2.3e-4 N m/kg (p99 2.0e-3), R^2 0.7923 vs 0.7924.
    """
    import torch
    import yaml
    sys.path[:0] = [str(LAB_REPO), str(LAB_REPO / 'offline_validation')]
    import dataset
    from models import TCNModel
    config = yaml.safe_load(config_path.read_text())
    seq_len = int(config['sequence_length'])
    model = TCNModel(14, 1, [186, 50, 50, 50, 50], 4, 0.2)                    # export_onnx.py's hyperparameters
    ck = torch.load(weights, map_location = 'cpu')
    model.load_state_dict(ck.get('model_state_dict', ck))
    model.to(device).eval()
    scaler = dataset.load_fixed_scaler(str(LAB_REPO / config['scaler_path']))
    d = np.load(streams)
    pred = np.full(len(d['row']), np.nan)
    t0 = time.time()
    for leg in (0, 1):
        features = scaler.transform(d['feats'][:, leg]).astype(np.float32)   # (n, 14)
        valid = dataset.valid_window_mask(features, seq_len)
        win = np.lib.stride_tricks.sliding_window_view(features, seq_len, axis = 0)   # (n - seq + 1, 14, seq)
        k = np.flatnonzero(d['leg'] == leg)
        k = k[valid[d['row'][k]]]
        for c in np.array_split(k, max(1, len(k) // 8192)):
            x = torch.from_numpy(np.ascontiguousarray(win[d['row'][c] - seq_len + 1]))  # (b, 14, seq)
            with torch.inference_mode():
                pred[c] = model(x.to(device)).squeeze(1).cpu().numpy()
        print(f'leg {leg}: {len(k):,} windows, {(time.time() - t0) / 60:.1f} min', flush = True)
    np.savez(out, window = d['window'], pred = pred)
    print(f'done: {np.isfinite(pred).sum():,} windows in {(time.time() - t0) / 60:.1f} min -> {out}', flush = True)


def run(requests: Path, config_path: Path, out: Path) -> None:
    import pandas as pd
    import yaml
    sys.path.insert(0, str(LAB_REPO / 'offline_validation'))
    sys.path.insert(0, str(LAB_REPO / 'online_deployed'))
    import dataset
    import engine
    config = yaml.safe_load(config_path.read_text())
    seq_len = int(config['sequence_length'])
    if config.get('window_mode', 'single_leg') != 'single_leg':
        raise ValueError('only the deployed single_leg window is supported')
    eng = engine.get_engine(str(LAB_REPO / config['engine_path']))
    ctx = eng.create_execution_context()
    inputs, outputs, bindings, stream = engine.allocate_buffers(eng)
    scaler = dataset.load_fixed_scaler(str(LAB_REPO / config['scaler_path']))
    r = np.load(requests)
    keys = pd.DataFrame({'subject': r['subject'], 'trial': r['trial'], 'leg': r['leg'], 'row': r['row']})
    t0, n_done = time.time(), 0
    groups = keys.groupby(['subject', 'trial']).indices
    for k, ((subject, trial_name), idx) in enumerate(groups.items(), 1):
        path = out / subject / f'{trial_name}.csv.gz'
        if path.exists():
            continue
        trial = dataset.load_trial(str(Path(config['data_root']) / subject / trial_name), mirror_left = config.get('mirror_left', True),
                                   mirror_left_thigh = config.get('mirror_left_thigh'), mirror_left_pelvis = config.get('mirror_left_pelvis'))
        n = len(trial['time'])
        pred = {}
        for leg, side in ((0, 'left'), (1, 'right')):
            features = scaler.transform(trial[side]).astype(np.float32, copy = False)
            valid = dataset.valid_window_mask(features, seq_len)
            o = np.full(n, np.nan)
            for i in keys['row'].to_numpy()[idx][keys['leg'].to_numpy()[idx] == leg]:
                if 0 <= i < n and valid[i]:
                    o[i] = engine.run_on_window(features[i - seq_len + 1:i + 1], eng, ctx, inputs, outputs, bindings, stream)
                    n_done += 1
            pred[side] = o
        path.parent.mkdir(parents = True, exist_ok = True)
        tmp = path.with_suffix('.tmp.gz')
        pd.DataFrame({'time': trial['time'], 'pred_l': pred['left'], 'pred_r': pred['right'], 'gt_l': trial['gt_l'],
                      'gt_r': trial['gt_r']}).to_csv(tmp, index = False, compression = 'gzip')
        os.replace(tmp, path)
        if k % 50 == 0:
            print(f'{k}/{len(groups)} trials, {n_done:,} windows, {(time.time() - t0) / 60:.1f} min', flush = True)
    print(f'done: {n_done:,} windows in {(time.time() - t0) / 60:.1f} min -> {out}', flush = True)
    del ctx, eng                                  # before pycuda's context goes at exit


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = __doc__.split('\n')[0])
    parser.add_argument('--requests-out', type = Path, help = 'Mac: write the requested rows here and exit')
    parser.add_argument('--nature-out', type = Path, help = 'Mac: write the Nature test streams here and exit')
    parser.add_argument('--streams', type = Path, help = 'Jetson: run on prepared streams (writes --out as npz)')
    parser.add_argument('--weights', type = Path, help = 'with --streams: PyTorch weights instead of the engine')
    parser.add_argument('--requests', type = Path)
    parser.add_argument('--config', type = Path)
    parser.add_argument('--out', type = Path)
    a = parser.parse_args()
    if a.requests_out:
        write_requests(a.requests_out)
    elif a.nature_out:
        write_nature_streams(a.nature_out)
    elif a.streams and a.weights:
        import torch
        run_streams_torch(a.streams, a.config, a.weights, a.out, 'cuda' if torch.cuda.is_available() else 'cpu')
    elif a.streams:
        run_streams(a.streams, a.config, a.out)
    else:
        run(a.requests, a.config, a.out)

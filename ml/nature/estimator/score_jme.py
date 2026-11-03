"""D08: every joint-moment estimator run on every validation and test window of both datasets (cross-dataset scoring).

    python ml/nature/estimator/score_jme.py ml/nature/estimator/runs/d08/* ml/nature/estimator/runs/hip_thigh_s0 ...

For each run (its best.pt: weights, standardization, channel names) and each dataset of ``jme_data.py`` (Nature,
Sci-Rob), writes ``<run>/d08_<dataset>.npz``: ``rows`` (index into that dataset's windows.parquet: its validation and
test windows, every task) and ``pred`` (N,) hip moment, N m/kg, fp32 without autocast (as deployed). Inputs as recorded,
no randomization. Metrics are computed on the laptop by ``deployment/analyze_d08.py``.
"""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'common'))
from models.moment_tcn import MomentTCN  # noqa: E402

DATASETS = {'nature': Path(os.environ.get('HIPEXO_JME_NATURE', HERE.parents[2] / 'data' / 'processed_nature' / 'jme22')),
            'scirob': Path(os.environ.get('HIPEXO_JME_SCIROB', HERE.parents[2] / 'data' / 'processed_scirob' / 'jme22'))}
BATCH = 2048


@torch.inference_mode()
def predict(model: MomentTCN, raw: torch.Tensor, starts: torch.Tensor, legs: torch.Tensor, idx: list[int], mean: torch.Tensor,
            std: torch.Tensor, window: int) -> np.ndarray:
    """Hip predictions (N,) for windows starting at ``starts`` on leg ``legs``; raw (n, 2, 22) unstandardized."""
    model.eval()
    offsets = torch.arange(window, device = raw.device)
    out = []
    for s, l in zip(starts.split(BATCH), legs.split(BATCH)):
        x = raw[s[:, None] + offsets, l[:, None]][:, :, idx]                   # (B, W, 22) -> (B, W, C)
        x = ((x - mean) / std).transpose(1, 2).contiguous()                     # (B, W, C) -> (B, C, W)
        out.append(model(x)[:, 0].float())
    pred = torch.cat(out).cpu().numpy()
    if not np.isfinite(pred).all():
        raise FloatingPointError('non-finite predictions')
    return pred


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__.split('\n')[0])
    parser.add_argument('runs', nargs = '+', type = Path)
    parser.add_argument('--device', default = 'cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--force', action = 'store_true')
    a = parser.parse_args()
    device = torch.device(a.device)
    runs = [r for r in a.runs if (r / 'summary.json').exists()]             # finished runs only (preempted ones have best.pt)
    for name, data_dir in DATASETS.items():
        meta = json.loads((data_dir / 'meta.json').read_text())
        windows = pd.read_parquet(data_dir / 'windows.parquet', columns = ['start', 'leg', 'split'])
        rows = np.flatnonzero(windows['split'].isin(['val', 'test']).to_numpy())
        raw = torch.from_numpy(np.load(data_dir / 'inputs.npy')).to(device)    # (n, 2, 22)
        starts = torch.from_numpy(windows['start'].to_numpy(np.int64)[rows]).to(device)
        legs = torch.from_numpy(windows['leg'].to_numpy(np.int64)[rows]).to(device)
        for run in runs:
            out = run / f'd08_{name}.npz'
            if out.exists() and not a.force:
                continue
            ckpt = torch.load(run / 'best.pt', map_location = 'cpu', weights_only = True)
            idx = [meta['channels'].index(c) for c in ckpt['channels']]
            model = MomentTCN(len(idx), n_outputs = len(ckpt['joints'])).to(device)
            model.load_state_dict(ckpt['model'])
            pred = predict(model, raw, starts, legs, idx, ckpt['mean'].to(device), ckpt['std'].to(device), int(meta['window']))
            np.savez(out, rows = rows, pred = pred.astype(np.float32), data_version = meta['data_version'])
            print(f'{run.name} {name}: {len(rows):,} windows', flush = True)
        del raw


if __name__ == '__main__':
    main()

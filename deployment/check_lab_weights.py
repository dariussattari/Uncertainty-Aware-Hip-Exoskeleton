"""Does current_best_TCN.pt reproduce the Jetson engine's Lab Model predictions on D08's Sci-Rob test windows?"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
import yaml

LAB = Path('/Users/dariussattari/Documents/thesis/HipExoGPUCode')
sys.path[:0] = [str(LAB), str(LAB / 'offline_validation')]
import dataset  # noqa: E402
from models import TCNModel  # noqa: E402

T = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "artifacts" / "lab_model"
config = yaml.safe_load((T / 'config.yaml').read_text())
seq = int(config['sequence_length'])
model = TCNModel(14, 1, [186, 50, 50, 50, 50], 4, 0.2)
ck = torch.load(T / 'current_best_TCN.pt', map_location = 'cpu')
model.load_state_dict(ck.get('model_state_dict', ck))
model.eval()
scaler = dataset.load_fixed_scaler(str(LAB / config['scaler_path']))
root = Path('data/molinaro-raw')
pred_dir = Path('data/replay/scirob/lab_model')
files = sorted(pred_dir.glob('*/*.csv.gz'))
rng = np.random.default_rng(0)
pick = [files[i] for i in rng.choice(len(files), 24, replace = False)]   # 24 random trials across subjects/modes
diffs, eng_all, pt_all, gt_all = [], [], [], []
for f in pick:
    e = pd.read_csv(f)
    trial = dataset.load_trial(str(root / f.parent.name / f.name.removesuffix('.csv.gz')), mirror_left = config.get('mirror_left', True),
                               mirror_left_thigh = config.get('mirror_left_thigh'), mirror_left_pelvis = config.get('mirror_left_pelvis'))
    for side, col, g in (('left', 'pred_l', 'gt_l'), ('right', 'pred_r', 'gt_r')):
        rows = np.flatnonzero(np.isfinite(e[col].to_numpy()))
        feats = scaler.transform(trial[side]).astype(np.float32)                      # (n, 14)
        win = np.lib.stride_tricks.sliding_window_view(feats, seq, axis = 0)        # (n - seq + 1, 14, seq)
        x = torch.from_numpy(np.ascontiguousarray(win[rows - seq + 1]))              # (m, 14, seq)
        with torch.inference_mode():
            p = torch.cat([model(b) for b in x.split(4096)]).squeeze(1).numpy()      # (m,)
        eng = e[col].to_numpy()[rows]
        diffs.append(np.abs(p - eng)); eng_all.append(eng); pt_all.append(p); gt_all.append(e[g].to_numpy()[rows])
d = np.concatenate(diffs); eng = np.concatenate(eng_all); pt = np.concatenate(pt_all); gt = np.concatenate(gt_all)
ok = np.isfinite(gt)
r2 = lambda y, t: 1 - np.sum((y - t) ** 2) / np.sum((t - t.mean()) ** 2)
print(f'{len(pick)} trials, {len(d):,} windows; |pytorch - engine|: median {np.median(d):.2e}, p99 {np.quantile(d, 0.99):.2e}, max {d.max():.2e}; '
      f'engine std {eng.std():.3f}; corr {np.corrcoef(pt, eng)[0, 1]:.6f}')
print(f'R2 vs truth: engine {r2(eng[ok], gt[ok]):.4f}, pytorch {r2(pt[ok], gt[ok]):.4f}')

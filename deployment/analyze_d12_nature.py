"""Ground truth for the calibration question, on Nature people the models never trained on (val + test).

Per subject: quiet upright standing (both hips still, angle in the live range, |accel| ~ g) gives the standing hip angle
and each thigh IMU's standing "up". Walking windows (normal_walk) then go through the deployed JMEs with:
  native               the inputs as recorded (what the models were trained on)
  angle -> 0           hip angles shifted so this person's standing reads 0 (the runtime's zero_hip_angle)
  angle -> c           shifted so standing reads c = the TRAIN subjects' median standing angle
  tilt                 each thigh IMU rotated (minimal rotation) so its standing up = the train subjects' mean up
                       (what the per-person standing calibration does on the exo)
  tilt + angle -> 0    the full current runtime analogue
Bias = mean(prediction - ground truth), N m/kg; RMSE. Mean over the 3 seeds per subject, then mean +- SD over subjects.

    .venv/bin/python -I deployment/analyze_d12_nature.py   # D12, ~25 min on the Apple GPU (MPS)
"""
from pathlib import Path
import json
import sys

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch

REPO = Path('/Users/dariussattari/Documents/thesis/Uncertainty-Aware-Hip-Exoskeleton')
sys.path[:0] = [str(REPO / 'deployment')]
import moment_model as mm  # noqa: E402

DATA = REPO / 'data' / 'processed_nature' / 'jme22'
RUNS = REPO / 'ml' / 'nature' / 'estimator' / 'runs' / 'd08'
MODELS = ('nature_bilateral_aug', 'ft_nature_bilateral_aug')
SEEDS = (0, 1, 2)
W = 249
PROBES = np.array([0, 62, 124, 186, 248])           # samples checked for stillness inside a window
ANGLE = {'own': 0, 'other': 14}
ACC = {'own': slice(2, 5), 'other': slice(16, 19)}
GYR = {'own': slice(5, 8), 'other': slice(19, 22)}
VEL = {'own': 1, 'other': 15}
MAX_WALK = 3000                                      # walking windows per subject and leg
rng = np.random.default_rng(0)

meta = json.loads((DATA / 'meta.json').read_text())
CH = meta['channels']
x_all = np.load(DATA / 'inputs.npy', mmap_mode = 'r')        # (n, 2, 22), left row whole-body mirrored
y_all = np.load(DATA / 'targets.npy', mmap_mode = 'r')       # (n, 2, 2) hip, knee N m/kg
win = pd.read_parquet(DATA / 'windows.parquet')


def get_standing(subject: str) -> dict:
    """Per leg row: standing angle (own, other), standing up of each thigh IMU block (own, other), GT standing moment."""
    rows = win[(win.subject == subject)].iloc[::4]
    out = {}
    for leg in range(2):
        r = rows[rows.leg == leg]
        idx = r.start.to_numpy()[:, None] + PROBES                                            # (K, 5)
        x = x_all[idx.ravel(), leg].reshape(len(r), len(PROBES), -1)                          # (K, 5, 22)
        still = (np.abs(x[..., VEL['own']]).max(1) < 5) & (np.abs(x[..., VEL['other']]).max(1) < 5)
        upright = np.ones(len(r), bool)
        for side in ('own', 'other'):
            a = x[:, -1, ANGLE[side]]
            g = np.linalg.norm(x[:, -1, ACC[side]], axis = 1)
            upright &= (a >= -20) & (a <= 5) & (np.abs(g - 9.81) < 0.5)
        keep = still & upright
        xs = x[keep, -1]                                                                       # (k, 22) window ends
        ends = r.start.to_numpy()[keep] + W - 1
        out[leg] = {'n': int(keep.sum()),
                    'angle': {s: float(np.median(xs[:, ANGLE[s]])) for s in ANGLE},
                    'up': {s: xs[:, ACC[s]].mean(0) / np.linalg.norm(xs[:, ACC[s]].mean(0)) for s in ACC},
                    'gt': float(np.nanmean(y_all[ends, leg, 0])),
                    'ends': ends}
    return out


def get_min_rotation(a: npt.NDArray, b: npt.NDArray) -> npt.NDArray[np.float64]:
    """Smallest rotation taking unit vector a onto unit vector b (Rodrigues)."""
    v, c = np.cross(a, b), float(a @ b)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def apply_variant(x: npt.NDArray, stand: dict, ref: dict, name: str) -> npt.NDArray[np.float32]:
    """x (B, W, 22) one leg row -> the variant's inputs."""
    x = np.array(x, np.float64)
    for side in ('own', 'other'):
        if 'angle -> 0' in name:
            x[..., ANGLE[side]] -= stand['angle'][side]
        if 'angle -> c' in name:
            x[..., ANGLE[side]] += ref['angle'][side] - stand['angle'][side]
        if 'tilt' in name:
            r = get_min_rotation(stand['up'][side], ref['up'][side])
            x[..., ACC[side]] = x[..., ACC[side]] @ r.T
            x[..., GYR[side]] = x[..., GYR[side]] @ r.T
    return x.astype(np.float32)


@torch.inference_mode()
def predict(model: torch.nn.Module, cols: list[int], x: npt.NDArray, device: torch.device) -> npt.NDArray:
    xt = torch.from_numpy(x[..., cols]).transpose(1, 2).contiguous()                           # (B, W, C) -> (B, C, W)
    return torch.cat([model(b.to(device))[:, 0].cpu() for b in xt.split(1024)]).numpy()


def resolve_device() -> torch.device:
    return torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')


def main() -> None:
    split = meta['split']
    print('standing (train subjects, for the population reference)...')
    train = {s: get_standing(s) for s in split['train']}
    ref = {leg: {'angle': {s: float(np.median([t[leg]['angle'][s] for t in train.values() if t[leg]['n'] > 20]))
                           for s in ANGLE},
                 'up': {s: (lambda m: m / np.linalg.norm(m))(np.mean([t[leg]['up'][s] for t in train.values()
                                                                      if t[leg]['n'] > 20], axis = 0)) for s in ACC}}
           for leg in range(2)}
    print(f"train standing angle (own) median: left row {ref[0]['angle']['own']:.1f}, right row {ref[1]['angle']['own']:.1f} deg; "
          f"train standing GT hip moment: {np.mean([t[l]['gt'] for t in train.values() for l in range(2)]):+.3f} N m/kg")
    variants = ('native', 'angle -> 0', 'angle -> c', 'tilt', 'tilt + angle -> 0', 'tilt + angle -> c')
    device = resolve_device()
    models = {m: [mm.load_run(RUNS / f'{m}_s{s}') for s in SEEDS] for m in MODELS}
    model0, meta0 = models[MODELS[0]][0]
    cols0 = [CH.index(c) for c in meta0['channels']]
    probe = np.asarray(x_all[np.arange(64)[:, None] * 997 + np.arange(W), 1], np.float32)       # (64, W, 22)
    ref_cpu = predict(model0, cols0, probe, torch.device('cpu'))
    models = {m: [(model.to(device), meta_r) for model, meta_r in runs] for m, runs in models.items()}
    got = predict(model0, cols0, probe, device)
    np.testing.assert_allclose(got, ref_cpu, rtol = 0, atol = 1e-4)
    print(f'device {device}: matches CPU to {np.abs(got - ref_cpu).max():.1e} N m/kg')
    rows = []
    for subject in split['val'] + split['test']:
        stand = get_standing(subject)
        for leg in range(2):
            st = stand[leg]
            if st['n'] < 20:
                print(f'{subject} leg {leg}: only {st["n"]} standing windows, skipped')
                continue
            tilt = {s: float(np.degrees(np.arccos(np.clip(st['up'][s] @ ref[leg]['up'][s], -1, 1)))) for s in ACC}
            walk = win[(win.subject == subject) & (win.leg == leg) & (win.task == 'normal_walk')]
            walk = walk.iloc[np.sort(rng.choice(len(walk), min(MAX_WALK, len(walk)), replace = False))]
            sets = {'walk': walk.start.to_numpy(), 'stand': st['ends'][:500] - (W - 1)}
            for kind, starts in sets.items():
                x = x_all[(starts[:, None] + np.arange(W)).ravel(), leg].reshape(len(starts), W, -1)   # (B, W, 22)
                gt = np.asarray(y_all[starts + W - 1, leg, 0], np.float64)
                for v in variants:
                    xv = apply_variant(x, st, ref[leg], v)
                    for m, runs in models.items():
                        preds = [predict(model, [CH.index(c) for c in meta_r['channels']], xv, device) for model, meta_r in runs]
                        for seed, p in zip(SEEDS, preds):
                            ok = np.isfinite(gt)
                            e = p[ok] - gt[ok]
                            rows.append({'subject': subject, 'split': 'val' if subject in split['val'] else 'test',
                                         'leg': leg, 'kind': kind, 'variant': v, 'model': m, 'seed': seed,
                                         'bias': e.mean(), 'rmse': np.sqrt((e ** 2).mean()), 'pred_mean': p[ok].mean(),
                                         'gt_mean': gt[ok].mean(), 'stand_angle': st['angle']['own'],
                                         'tilt_deg': tilt['own']})
            print(f"{subject} leg {leg}: standing angle {st['angle']['own']:+.1f} deg, tilt from mean up {tilt['own']:.1f} deg, "
                  f"standing GT {st['gt']:+.3f}, {len(walk)} walk windows")
    df = pd.DataFrame(rows)
    out = REPO / 'deployment' / 'results' / 'd12_nature.csv'
    df.to_csv(out, index = False)
    per_subject = df.groupby(['kind', 'model', 'variant', 'subject', 'leg'])[['bias', 'rmse']].mean().reset_index()
    summary = per_subject.groupby(['kind', 'model', 'variant'])[['bias', 'rmse']].agg(['mean', 'std']).round(3)
    print(summary.to_string())
    print(f'saved {out}')


if __name__ == '__main__':
    main()

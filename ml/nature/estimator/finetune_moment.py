"""Fine-tune B1 on Sci-Rob exo data (Sci-Rob custom hip exo), D06: does B1 close the cross-device gap of D03?

    .venv/bin/python deployment/scirob_replay.py [--pool ft]                       # once: the replay streams
    python ml/nature/estimator/finetune_moment.py --index 0                        # one cell of GRID (0-17)
    python ml/nature/estimator/finetune_moment.py --arm head --tasks all --seed 0 --smoke   # wiring check
    python ml/nature/estimator/finetune_moment.py --arm full --seed 0 --pretrained nature_bilateral_aug \
        --scirob-data data/processed_scirob/jme22 --prefix ft     # D08: any parent, jme_data.py's split (runs/d08)

D08 (``--scirob-data``): the parent is any Nature run (``--pretrained`` without its seed suffix), its sensor set taken
from its config; Sci-Rob training and early stopping use the split in ``jme_data.py`` (train 11, validation 4), every
mode. A parent trained without IMU randomization is fine-tuned without any (no fits, gain or encoder-zero errors): the
perturbation ablation.

Starts from B1 (``runs/hip_thigh_aug_s<seed>``, E41) and trains on AB10-AB14: phase 2 of the Science Robotics study, the
same custom exo as the 20 participants D03 scored, outside that pool and never used. Inputs are the calibrated replay
streams (``scirob_replay.py``: B1's channels, the thigh IMU rotated into the Nature frame per person), the left leg
mirrored as on the device, standardized with B1's own training statistics. Target: Sci-Rob's inverse-dynamics hip moment
10 samples behind the window's end (B1's convention), sign flipped to OpenSim flexion-positive (``SCIROB_SIGN``, read off
the dev participants in D03 and re-checked here on the fine-tuning pool before training).

The grid (``GRID``, 3 arms x 2 task sets x 3 seeds), every cell with B1's thigh-IMU fit randomization plus two new ones:
accelerometer scale (AB11, AB13, AB14, AB28 and AB29 read gravity 0.9-10.8 m/s^2) and a hip-encoder zero offset (E40):
  arm    head    the output layer only (80 -> 1)
         first   the first residual block (the sensor-facing one) and the head
         full    every weight at a lower learning rate, half of each batch Nature training windows (rehearsal)
  tasks  all     every mode with inverse dynamics (LG, RA, RD, SA, SD, ST)
         lg      level walking only: device adaptation without seeing the tasks it is scored on
Early stopping and the choice of cell use the dev participants (AB15, AB19, AB25, AB29, already spent on D03's
decisions); the Nature validation participants are logged every epoch to watch forgetting. The 16 final participants are
not read here: ``deployment/analyze_finetune.py`` scores them once, for the cell chosen on dev.

Outputs, under ``<out-root>/ft_<arm>_<tasks>_s<seed>/``: the same files as ``train_moment.py`` (best.pt loads with
``deployment/moment_model.load_run``, so the replay and the Jetson engine take it unchanged; preds_*.npz are the Nature
validation and test participants), and history.json starts with epoch -1, B1 before fine-tuning.
"""
import argparse
from dataclasses import asdict, dataclass, replace
import hashlib
import itertools
import json
import logging
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import train_moment as tm  # noqa: E402  (puts ml/common on the path)
from moment_data import HIP_DELAY  # noqa: E402
from models.moment_tcn import MomentTCN  # noqa: E402

LOG = logging.getLogger('finetune_moment')
SCIROB_SIGN = -1.0                  # Sci-Rob moment and trq_est are extension-positive; B1 is OpenSim flexion-positive (D03)
MIRRORED = ('accel_z', 'gyro_x', 'gyro_y')        # channel suffixes negated on the left leg (moment_data.MIRRORED)
STRIDE = 5                          # samples between window ends, as moment_data.STRIDE
# arm -> parameter-name prefixes that train (None = all), learning rate, share of each batch from Nature training windows
ARMS = {'head': {'train': ('head',), 'lr': 5e-5, 'rehearsal': 0.0},
        'first': {'train': ('blocks.0.', 'head'), 'lr': 5e-5, 'rehearsal': 0.0},
        'full': {'train': None, 'lr': 1e-5, 'rehearsal': 0.5}}
TASKS = {'all': ('LG', 'RA', 'RD', 'SA', 'SD', 'ST'), 'lg': ('LG',)}
GRID = list(itertools.product(ARMS, TASKS, range(3)))                 # index -> (arm, tasks, seed), 18 cells
SMOKE = {'max_epochs': 2, 'patience': 1, 'max_train_windows': 2_048}


@dataclass
class FinetuneConfig:
    """Everything that defines a fine-tuning run; written to config.json and best.pt."""

    arm: str = 'head'
    tasks: str = 'all'
    seed: int = 0
    pretrained: str = ''                         # run directory of the B1 seed it starts from
    lr: float = 5e-5
    rehearsal: float = 0.0
    accel_scale: float = 0.10                    # accelerometer gain uniform in 1 +- this, per window
    encoder_offset_deg: float = 15.0             # hip encoder zero uniform in +- this, per window (E40)
    batch_size: int = 256
    max_epochs: int = 100
    patience: int = 10
    bf16_on_cuda: bool = True
    max_train_windows: int | None = None         # smoke runs only


# ----------------------------------------------------------------------------- data

def get_window_ends(x: npt.NDArray[np.float32], window: int, stride: int) -> npt.NDArray[np.int64]:
    """Window ends on the stride grid of one trial whose window is all finite (both legs), as the replay predicts.
    (n, 2, C) -> (k,)."""
    bad = np.r_[0, np.cumsum(~np.isfinite(x).all(axis = (1, 2)))]               # running count of incomplete samples
    ends = np.arange(window - 1, len(x), stride)
    return ends[(bad[ends + 1] - bad[ends + 1 - window]) == 0]


def get_lagged(moment: npt.NDArray[np.float32], starts: npt.NDArray, lengths: npt.NDArray) -> npt.NDArray[np.float32]:
    """moment[t - HIP_DELAY] at t within each trial, NaN for a trial's first HIP_DELAY samples. (n, 2) -> (n, 2)."""
    t_in_trial = np.arange(len(moment)) - np.repeat(starts, lengths)
    lagged = np.full_like(moment, np.nan)
    ok = t_in_trial >= HIP_DELAY
    lagged[ok] = moment[np.flatnonzero(ok) - HIP_DELAY]
    return lagged


def load_scirob(files: list[Path], train_subjects: set[str], val_subjects: set[str], tasks: tuple[str, ...],
                channels: list[str], mean: npt.NDArray[np.float32], std: npt.NDArray[np.float32], window: int,
                device: torch.device) -> tm.MomentData:
    """The replay streams of some participants as a MomentData: calibrated inputs, left leg mirrored, standardized with
    B1's statistics; target SCIROB_SIGN * moment(t - HIP_DELAY). Training rows: ``train_subjects`` in ``tasks`` with a
    target; validation rows: ``val_subjects``, every mode, with a target."""
    xs, ys, est, frames, offset = [], [], [], [], 0
    left_sign = np.array([-1.0 if c.endswith(MIRRORED) else 1.0 for c in channels], np.float32)
    for f in files:
        d = np.load(f)
        if list(d['channels']) != channels:
            raise ValueError(f'{f}: channels {list(d["channels"])} are not B1\'s {channels}')
        x = d['x_calibrated'].copy()                                          # (n, 2, C), legs unmirrored
        x[:, 0] *= left_sign                                                  # mirror the left leg, as the device does
        y = SCIROB_SIGN * get_lagged(d['moment'], d['start'], d['length'])   # (n, 2)
        for trial, (start, length) in enumerate(zip(d['start'], d['length'])):
            ends = start + get_window_ends(x[start:start + length], window, STRIDE)
            for leg in (0, 1):
                frames.append(pd.DataFrame({'subject': f.stem, 'mode': str(d['mode'][trial]), 'leg': leg,
                                            'end': offset + ends, 'labeled': np.isfinite(y[ends, leg])}))
        xs.append(x)
        ys.append(y)
        est.append(np.stack([SCIROB_SIGN * d['trq_est'], np.full_like(d['trq_est'], np.nan)], axis = 2))   # (n, 2, 2)
        offset += len(x)
    windows = pd.concat(frames, ignore_index = True)
    windows['start'] = windows['end'] - window + 1
    raw = np.concatenate(xs)
    inputs = (raw - mean) / std                                               # (n, 2, C)
    if not np.isfinite(inputs[windows['end'].to_numpy()]).all():
        raise ValueError('a window end has a non-finite standardized input')
    pick = lambda keep: torch.from_numpy(np.flatnonzero(keep.to_numpy())).to(device)   # noqa: E731
    train = windows['subject'].isin(train_subjects) & windows['mode'].isin(tasks) & windows['labeled']
    val = windows['subject'].isin(val_subjects) & windows['labeled']
    as_device = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype = np.float32)).to(device)   # noqa: E731
    version = hashlib.sha256(b''.join(f.read_bytes() for f in files)).hexdigest()[:16]
    return tm.MomentData(as_device(inputs), as_device(np.concatenate(ys)[:, :, None]), as_device(np.concatenate(est)),
                         torch.from_numpy(windows['start'].to_numpy(np.int64)).to(device),
                         torch.from_numpy(windows['leg'].to_numpy(np.int64)).to(device), windows, pick(train), pick(val),
                         mean, std, channels, window, 200.0, version)


# ----------------------------------------------------------------------------- training

def apply_sensor_errors(data: tm.MomentData, x: torch.Tensor, cfg: FinetuneConfig, generator: torch.Generator) -> torch.Tensor:
    """x (B, C, W) standardized, with each window's accelerometer gain and hip-encoder zero drawn at random."""
    n = len(x)
    mean = torch.from_numpy(data.mean).to(x.device)[:, None]                  # (C, 1)
    std = torch.from_numpy(data.std).to(x.device)[:, None]
    raw = x * std + mean
    imus = data.get_imus()
    angles = [data.channels.index(c) for c in ('hip_angle_<leg>', 'hip_angle_<other>') if c in data.channels]
    raw = raw.clone()
    for i, (accel_i, _) in enumerate(imus):                    # the first IMU draws exactly what D06 drew
        scale = (1 + (2 * torch.rand(n, 1, 1, generator = generator) - 1) * cfg.accel_scale).to(x.device)    # (B, 1, 1)
        if i == 0:
            zero = ((2 * torch.rand(n, 1, generator = generator) - 1) * cfg.encoder_offset_deg).to(x.device)    # (B, 1)
            raw[:, angles[0]] = raw[:, angles[0]] + zero
        raw[:, accel_i] = raw[:, accel_i] * scale
    for angle_i in angles[1:]:
        raw[:, angle_i] = raw[:, angle_i] + ((2 * torch.rand(n, 1, generator = generator) - 1) * cfg.encoder_offset_deg).to(x.device)
    return (raw - mean) / std


def get_training_batch(data: tm.MomentData, rows: torch.Tensor, cfg: FinetuneConfig, mcfg: tm.MomentConfig,
                       generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One randomized batch: B1's IMU fits, then accelerometer gain and encoder zero; as recorded if the parent was not
    trained with randomization."""
    if not mcfg.augment:
        return tm.get_batch(data, rows)
    x, y, mask = tm.get_batch(data, rows, tm.draw_fits(len(rows), mcfg, generator, rows.device, len(data.get_imus())))
    return apply_sensor_errors(data, x, cfg, generator), y, mask


def evaluate(model: MomentTCN, scirob: tm.MomentData, nature: tm.MomentData, mcfg: tm.MomentConfig) -> dict[str, float]:
    """Dev (Sci-Rob) and Nature validation metrics, inputs as recorded."""
    dev = tm.get_metrics(*tm.predict(model, scirob, scirob.val, mcfg), ['hip'])
    nat = tm.get_metrics(*tm.predict(model, nature, nature.val, mcfg), ['hip'])
    return {**{f'dev_{k}': v for k, v in dev.items()}, **{f'nature_val_{k}': v for k, v in nat.items()}}


def finetune(model: MomentTCN, scirob: tm.MomentData, nature: tm.MomentData, cfg: FinetuneConfig, mcfg: tm.MomentConfig,
             out: Path, generator: torch.Generator) -> list[dict]:
    """Adam on the arm's parameters, early stopping on the dev MSE; best weights left in ``model`` and saved to best.pt."""
    device = scirob.train.device
    trainable = ARMS[cfg.arm]['train']
    for name, p in model.named_parameters():
        p.requires_grad_(trainable is None or name.startswith(trainable))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr = cfg.lr)
    n_scirob = max(1, round(cfg.batch_size * (1 - cfg.rehearsal)))
    record = {'epoch': -1, 'train_mse': float('nan'), **evaluate(model, scirob, nature, mcfg), 'seconds': 0.0}
    LOG.info('B1 before fine-tuning: dev hip R2 %.3f, Nature val hip R2 %.3f', record['dev_hip_r2'], record['nature_val_hip_r2'])
    history, best, best_state, stale = [record], float('inf'), None, 0
    for epoch in range(cfg.max_epochs):
        t0 = time.perf_counter()
        model.train()
        order = scirob.train[torch.randperm(len(scirob.train), generator = generator).to(device)]
        total, steps = torch.zeros((), device = device), 0
        for batch in order.split(n_scirob):
            x, y, mask = get_training_batch(scirob, batch, cfg, mcfg, generator)
            if cfg.rehearsal > 0:
                rows = nature.train[torch.randint(len(nature.train), (cfg.batch_size - len(batch),), generator = generator).to(device)]
                xn, yn, mn = get_training_batch(nature, rows, cfg, mcfg, generator)
                x, y, mask = torch.cat([x, xn]), torch.cat([y, yn]), torch.cat([mask, mn])
            with tm.get_autocast(device, mcfg):
                pred = model(x)
            loss = tm.get_masked_mse(pred.float(), y, mask)
            opt.zero_grad(set_to_none = True)
            loss.backward()
            opt.step()
            total, steps = total + loss.detach(), steps + 1
        train_mse = (total / max(steps, 1)).item()
        if not math.isfinite(train_mse):
            raise FloatingPointError(f'epoch {epoch}: training loss is not finite ({train_mse}); lower the learning rate.')
        record = {'epoch': epoch, 'train_mse': train_mse, **evaluate(model, scirob, nature, mcfg),
                  'seconds': round(time.perf_counter() - t0, 2)}
        history.append(record)
        if record['dev_mse'] < best:
            best, stale = record['dev_mse'], 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            tm.save_atomic({'model': best_state, 'mean': torch.from_numpy(scirob.mean), 'std': torch.from_numpy(scirob.std),
                            'channels': scirob.channels, 'joints': ['hip'], 'epoch': epoch, 'config': asdict(cfg)}, out / 'best.pt')
        else:
            stale += 1
        tm.save_atomic({'model': model.state_dict(), 'optimizer': opt.state_dict(), 'epoch': epoch,
                        'torch_rng': torch.get_rng_state(), 'generator': generator.get_state()}, out / 'last.pt')
        (out / 'history.json').write_text(json.dumps(history, indent = 2))
        LOG.info('epoch %3d  train %.5f  dev %.5f (R2 %.3f)  Nature val R2 %.3f%s  %.1fs', epoch, train_mse, record['dev_mse'],
                 record['dev_hip_r2'], record['nature_val_hip_r2'], '  *' if stale == 0 else '', record['seconds'])
        if stale >= cfg.patience:
            LOG.info('early stop: no improvement for %d epochs', cfg.patience)
            break
    model.load_state_dict(best_state)
    return history


def check_sign(model: MomentTCN, scirob: tm.MomentData, mcfg: tm.MomentConfig) -> float:
    """B1's correlation with the signed target on the fine-tuning rows: SCIROB_SIGN must hold for phase 2 as on dev."""
    pred, target = tm.predict(model, scirob, scirob.train, mcfg)
    r = float(np.corrcoef(pred[:, 0].cpu().numpy(), target[:, 0].cpu().numpy())[0, 1])
    if r < 0.3:
        raise ValueError(f'B1 correlates r = {r:.2f} with the signed fine-tuning target: the sign or lag convention differs from D03')
    return r


def get_run_name(cfg: FinetuneConfig) -> str:
    return f'ft_{cfg.arm}_{cfg.tasks}_s{cfg.seed}'


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--index', type = int, help = f'cell of GRID, 0-{len(GRID) - 1}; or give --arm, --tasks, --seed')
    parser.add_argument('--arm', choices = list(ARMS), default = 'head')
    parser.add_argument('--tasks', choices = list(TASKS), default = 'all')
    parser.add_argument('--seed', type = int, default = 0)
    parser.add_argument('--name-only', action = 'store_true', help = 'print the run name and exit')
    parser.add_argument('--data-dir', type = Path,
                        default = Path(os.environ.get('HIPEXO_NATURE_MOMENT_DATA', REPO / 'data' / 'processed_nature' / 'moment')))
    parser.add_argument('--scirob-ft-dir', type = Path, default = REPO / 'data' / 'replay' / 'scirob_ft')
    parser.add_argument('--scirob-dir', type = Path, default = REPO / 'data' / 'replay' / 'scirob')
    parser.add_argument('--runs', type = Path, default = HERE / 'runs', help = 'where the B1 runs are and the new ones go')
    parser.add_argument('--pretrained', default = None, help = 'D08: parent run name without _s<seed> (default B1, hip_thigh_aug)')
    parser.add_argument('--scirob-data', type = Path, default = None, help = 'D08: jme_data.py Sci-Rob arrays')
    parser.add_argument('--parent-runs', type = Path, default = None, help = 'where the parent runs are (default --runs)')
    parser.add_argument('--prefix', default = '', help = 'D08 run-name prefix: <prefix>_<pretrained>_s<seed>')
    parser.add_argument('--device', default = None)
    parser.add_argument('--smoke', action = 'store_true')
    parser.add_argument('--force', action = 'store_true', help = 'retrain a run whose summary.json exists')
    a = parser.parse_args(argv)
    arm, tasks, seed = GRID[a.index] if a.index is not None else (a.arm, a.tasks, a.seed)
    cfg = replace(FinetuneConfig(arm = arm, tasks = tasks, seed = seed, pretrained = f'{a.pretrained or "hip_thigh_aug"}_s{seed}',
                                 lr = ARMS[arm]['lr'], rehearsal = ARMS[arm]['rehearsal']), **(SMOKE if a.smoke else {}))
    name = f'{a.prefix}_{cfg.pretrained}' if a.prefix else get_run_name(cfg)
    out = a.runs / f'{name}{"_smoke" if a.smoke else ""}'
    if a.name_only:
        print(out.name)
        return
    if (out / 'summary.json').exists() and not a.force:
        print(f'already complete: {out} (--force to retrain)')
        return
    out.mkdir(parents = True, exist_ok = True)
    logging.basicConfig(level = logging.INFO, format = '%(asctime)s %(message)s', datefmt = '%H:%M:%S',
                        handlers = [logging.StreamHandler(sys.stdout), logging.FileHandler(out / 'train.log', mode = 'w')])
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    generator = torch.Generator().manual_seed(cfg.seed)
    device = tm.resolve_device(a.device)
    t0 = time.time()

    ckpt = torch.load((a.parent_runs or a.runs) / cfg.pretrained / 'best.pt', map_location = 'cpu', weights_only = True)
    mean, std = ckpt['mean'].numpy(), ckpt['std'].numpy()
    pre = ckpt['config']
    mcfg = tm.MomentConfig(inputs = pre['inputs'], augment = pre['augment'], max_rotation_deg = pre['max_rotation_deg'],
                           lever_along_m = pre['lever_along_m'], lever_across_m = pre['lever_across_m'], seed = cfg.seed,
                           batch_size = cfg.batch_size, bf16_on_cuda = cfg.bf16_on_cuda, max_train_windows = cfg.max_train_windows)
    nature = tm.load_data(a.data_dir, mcfg, device, rng, stats = (mean, std))
    if nature.channels != ckpt['channels']:
        raise ValueError(f'Nature channels {nature.channels} differ from {cfg.pretrained}\'s {ckpt["channels"]}')
    if a.scirob_data is not None:                                             # D08: jme_data.py's split, every mode
        scirob = tm.load_data(a.scirob_data, mcfg, device, rng, stats = (mean, std))
        split = json.loads((a.scirob_data / 'meta.json').read_text())['split']
        ft_names, dev_names = split['train'], split['val']
    else:
        ft_files = sorted(a.scirob_ft_dir.glob('AB*.npz'))
        dev_files = [f for f in sorted(a.scirob_dir.glob('AB*.npz')) if bool(np.load(f)['dev'])]
        if len(ft_files) != 5 or len(dev_files) != 4:
            raise FileNotFoundError(f'expected AB10-AB14 in {a.scirob_ft_dir} and the 4 dev participants in {a.scirob_dir}; '
                                    f'found {[f.stem for f in ft_files]} and {[f.stem for f in dev_files]}. Run deployment/scirob_replay.py.')
        scirob = load_scirob(ft_files + dev_files, {f.stem for f in ft_files}, {f.stem for f in dev_files}, TASKS[cfg.tasks],
                             nature.channels, mean, std, nature.window, device)
        ft_names, dev_names = [f.stem for f in ft_files], [f.stem for f in dev_files]
    if cfg.max_train_windows is not None:
        keep = torch.randperm(len(scirob.train), generator = generator)[:cfg.max_train_windows].to(device)
        scirob = replace(scirob, train = scirob.train[keep.sort().values], val = scirob.val[::50])

    model = MomentTCN(len(nature.channels), n_outputs = 1).to(device)
    model.load_state_dict(ckpt['model'])
    sign_r = check_sign(model, scirob, mcfg)
    provenance = {'git_sha': tm.get_git_sha(), 'nature_data_version': nature.data_version, 'scirob_data_version': scirob.data_version,
                  'device': str(device), 'torch': torch.__version__, 'pretrained_epoch': ckpt['epoch'], 'joints': ['hip'],
                  'ft_subjects': ft_names, 'dev_subjects': dev_names, 'parent_inputs': pre['inputs'], 'parent_augment': pre['augment'],
                  'n_train': len(scirob.train), 'n_dev': len(scirob.val), 'n_nature_val': len(nature.val),
                  'trainable_params': sum(p.numel() for n, p in model.named_parameters()
                                          if ARMS[cfg.arm]['train'] is None or n.startswith(ARMS[cfg.arm]['train'])),
                  'sign_check_r': sign_r}
    (out / 'config.json').write_text(json.dumps({**asdict(cfg), **provenance}, indent = 2))
    LOG.info('%s from %s | %s trainable params | %s | train %d windows (%s), dev %d | sign check r %.2f | code %s',
             get_run_name(cfg), cfg.pretrained, f'{provenance["trainable_params"]:,}', device, len(scirob.train),
             '+'.join(TASKS[cfg.tasks]), len(scirob.val), sign_r, provenance['git_sha'])
    history = finetune(model, scirob, nature, cfg, mcfg, out, generator)
    best = min(history[1:], key = lambda h: h['dev_mse'])
    counts = tm.export_predictions(model, nature, mcfg, out)
    summary = {**provenance, 'seed': cfg.seed, 'epochs_run': len(history) - 1, 'best_epoch': best['epoch'],
               **{k: v for k, v in best.items() if k.startswith(('dev_', 'nature_val_'))},
               **{f'b1_{k}': v for k, v in history[0].items() if k.startswith(('dev_', 'nature_val_'))},
               'exported_windows': counts, 'minutes': round((time.time() - t0) / 60, 2)}
    (out / 'summary.json').write_text(json.dumps(summary, indent = 2))
    LOG.info('done in %.1f min: best epoch %d, dev hip R2 %.3f (B1 %.3f), Nature val hip R2 %.3f (B1 %.3f) -> %s', summary['minutes'],
             best['epoch'], best['dev_hip_r2'], summary['b1_dev_hip_r2'], best['nature_val_hip_r2'], summary['b1_nature_val_hip_r2'], out)


if __name__ == '__main__':
    main()

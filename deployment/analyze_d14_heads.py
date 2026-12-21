"""D14: is the head the wait? Three heads on D13's delay tables, each without and with transitions in its training set.

    .venv/bin/python deployment/analyze_d14_heads.py --seeds 0 1 2

D13 part H refitted the deployed head (boosted trees on 41 features) with walking-to-task transitions in its training
set: sit to stand and ball toss came off within 1 s, step ups did not (the class is named in 0.5 s but *u* does not hold
above the exo-off cutoff). This experiment asks what the head adds to that, with the encoders left as deployed.

  tree   the deployed head: ``HistGradientBoostingClassifier`` on the 41 features (D13 part H's 3.0 s arm).
  sngp   E48's smooth head on the same 41 features: a spectral-normalized residual MLP with a random-feature
         Gaussian-process output layer (``models.regime_head.SNGPHead``, E48's settings).
  conv   a 1-D convolutional head on the TCN-VAE encoder's outputs before they are pooled into the latent:
         64 channels at 30 steps of 0.1 s (the latent the other heads read is 4 channels at 8 steps of 0.375 s), with
         the 2 novelty scores and the 7 rhythm features joined after the convolutions.

Windows, transition windows (``analyze_d13_transitions``), cutoffs (each validation participant's chosen on the
others), the 0.5 s median and the three sources of the response time (``analyze_d13_delay.decompose``) are D13's.
The two networks stop on two training participants held out of their fit, as in E48; the trees use all of them.

``d14_refit.csv`` (one row per seed, head and training set), ``d14_delay.csv`` (per spliced bout), ``d14_summary.csv``,
``d14_tasks.csv`` (per task: the share of its steady validation windows in each band, no splice and no median).
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_d13 as d13  # noqa: E402
import analyze_d13_delay as dd  # noqa: E402
import analyze_d13_layer as dl  # noqa: E402
import analyze_d13_tcn as dt  # noqa: E402
import analyze_d13_transitions as dh  # noqa: E402
import awareness as aw  # noqa: E402
from encoder_model import WINDOW, StandardizedEncoder  # noqa: E402
from export_awareness import CLASSIFIER  # noqa: E402
from models.regime_head import SNGPHead  # noqa: E402

ARM = dt.Arm('deployed lengths')
HEADS = ('tree', 'sngp', 'conv')
SEQ_STEPS = 30                                  # the encoder's 600 outputs averaged to 0.1 s steps
SNGP = {'width': 256, 'blocks': 3, 'n_random': 512, 'lengthscale': 1.0, 'residual_scale': 0.9, 'ridge': 1.0}   # E48's
CONV = {'filters': 32, 'hidden': 64, 'dropout': 0.1}
TRAINING = {'lr': 1e-3, 'batch': 1024, 'max_epochs': 40, 'patience': 4, 'stop_people': 2}   # E48's head training
CLIP = 10.0                                     # standardized inputs are clipped here (the Mahalanobis score is heavy-tailed)


class ConvHead(nn.Module):
    """(B, 64, 30) encoder outputs and (B, 9) window features -> (B, 3) logits. Two strided convolutions keep the
    order of time (30 -> 15 -> 8 steps), so the head can tell the newest part of the window from the rest."""

    def __init__(self, channels: int, steps: int, n_static: int, n_classes: int = 3, filters: int = 32, hidden: int = 64,
                 dropout: float = 0.1):
        super().__init__()
        self.convs = nn.Sequential(nn.Conv1d(channels, filters, 5, stride = 2, padding = 2), nn.ReLU(),
                                   nn.Conv1d(filters, filters, 3, stride = 2, padding = 1), nn.ReLU())
        kept = (((steps + 1) // 2) + 1) // 2
        self.out = nn.Sequential(nn.Linear(filters * kept + n_static, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, n_classes))

    def forward(self, sequence: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        return self.out(torch.cat([self.convs(sequence).flatten(1), static], dim = 1))   # (B, filters * 8 + 9) -> (B, 3)


@torch.inference_mode()
def encode_sequence(encoder: StandardizedEncoder, part: dt.Part, rhythm: npt.NDArray[np.float32], device: torch.device,
                    steps: int = SEQ_STEPS) -> npt.NDArray[np.float32]:
    """The TCN-VAE encoder's outputs over each 3 s window, averaged to ``steps`` steps: what ``dt.pool_latent``
    averages to 8 steps and maps to the latent. -> (N, 64, steps)"""
    out = []
    for i, x in enumerate(d13.iter_windows(part.signals, part.starts, device)):               # (B, 16, 600)
        held = torch.from_numpy(np.nan_to_num(rhythm[i * d13.BATCH:i * d13.BATCH + len(x)])).to(device)
        outputs = encoder.vae.encoder(dt.get_tcn_input(encoder, x, held))                     # (B, 64, 600)
        out.append(F.avg_pool1d(outputs, outputs.shape[2] // steps).cpu().numpy())            # (B, 64, steps)
    return np.concatenate(out)


def get_scaler(x: npt.NDArray, axes: tuple[int, ...]):
    """Standardize on ``x`` over ``axes`` and clip: returns ``array -> float32 tensor``."""
    mean, std = x.mean(axis = axes, keepdims = True), x.std(axis = axes, keepdims = True) + 1e-6
    return lambda a: torch.from_numpy(np.clip((a - mean) / std, -CLIP, CLIP).astype(np.float32))


def train_network(model: nn.Module, inputs: tuple[torch.Tensor, ...], codes: torch.Tensor, stop: npt.NDArray[np.bool_],
                  seed: int, device: torch.device, penalty = None) -> int:
    """E48's head training: Adam on the class-balanced cross-entropy (plus ``penalty(n)``), stopped on the held-out
    people's loss, the best epoch's weights kept. ``inputs`` are (N, ...) tensors on the CPU. -> epochs run."""
    counts = torch.bincount(codes[~stop], minlength = len(aw.REGIMES)).double()
    weight = torch.where(counts > 0, (~stop).sum() / (len(aw.REGIMES) * counts.clamp(min = 1)), 0.0).float().to(device)
    fit, held = np.flatnonzero(~stop), torch.from_numpy(np.flatnonzero(stop))
    opt = torch.optim.Adam(model.parameters(), lr = TRAINING['lr'])
    generator = torch.Generator().manual_seed(seed)
    best, best_state, stale, epochs, stopped = float('inf'), None, 0, 0, False
    for epoch in range(TRAINING['max_epochs']):
        if not stopped:
            model.train()
            for batch in torch.from_numpy(fit)[torch.randperm(len(fit), generator = generator)].split(TRAINING['batch']):
                loss = F.cross_entropy(model(*(t[batch].to(device) for t in inputs)), codes[batch].to(device), weight = weight)
                loss = loss + (penalty(len(fit)) if penalty else 0.0)
                opt.zero_grad(set_to_none = True)
                loss.backward()
                opt.step()
            epochs = epoch + 1
            if len(held):
                model.eval()
                with torch.no_grad():
                    lost = sum(F.cross_entropy(model(*(t[b].to(device) for t in inputs)), codes[b].to(device), weight = weight,
                                               reduction = 'sum').item() for b in held.split(8 * TRAINING['batch']))
                lost = lost / float(weight[codes[held]].sum())
                if not np.isfinite(lost):
                    raise FloatingPointError(f"epoch {epoch}: the head's held-out loss is not finite")
                if lost < best:
                    best, stale, best_state = lost, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
                else:
                    stale += 1
                    stopped = stale >= TRAINING['patience']
    if best_state is not None:
        model.load_state_dict(best_state)
    return epochs


def get_stop(subject: npt.NDArray) -> npt.NDArray[np.bool_]:
    """The windows of the last ``stop_people`` participants (sorted): held out to stop a network's training. (N,)"""
    people = np.unique(subject)
    return np.isin(subject, people[-TRAINING['stop_people']:]) if len(people) > TRAINING['stop_people'] else np.zeros(len(subject), bool)


def get_codes(y: npt.NDArray) -> torch.Tensor:
    codes = pd.Categorical(y, categories = list(aw.REGIMES)).codes.astype(np.int64)
    if (codes < 0).any():
        raise ValueError(f'labels outside {aw.REGIMES}')
    return torch.from_numpy(codes)


def fit_tree(inputs: dict, y: npt.NDArray, subject: npt.NDArray, seed: int, device: torch.device):
    """The deployed head. -> ``predict(inputs) -> (M, 3)`` in REGIMES order, epochs (none)."""
    trees = HistGradientBoostingClassifier(**CLASSIFIER, random_state = seed).fit(inputs['x'], y)
    return (lambda new: dt.get_proba(trees, new['x'])), 0


def fit_sngp(inputs: dict, y: npt.NDArray, subject: npt.NDArray, seed: int, device: torch.device):
    """E48's SNGP head on the 41 features, on the CPU (its Laplace covariance is float64)."""
    torch.manual_seed(seed)
    stop = get_stop(subject)
    scale = get_scaler(inputs['x'][~stop], (0,))
    x, cpu = scale(inputs['x']), torch.device('cpu')
    model = SNGPHead(x.shape[1], len(aw.REGIMES), seed = seed, **SNGP)
    epochs = train_network(model, (x,), get_codes(y), stop, seed, cpu, model.get_prior_penalty)
    kept = x[torch.from_numpy(np.flatnonzero(~stop))]
    model.fit_covariance(kept[b] for b in torch.arange(len(kept)).split(8 * TRAINING['batch']))

    def predict(new: dict) -> npt.NDArray[np.float64]:
        xn = scale(new['x'])
        return np.concatenate([model.predict_proba(xn[b]).numpy() for b in torch.arange(len(xn)).split(8 * TRAINING['batch'])]).astype(np.float64)

    return predict, epochs


def fit_conv(inputs: dict, y: npt.NDArray, subject: npt.NDArray, seed: int, device: torch.device):
    """The convolutional head on the encoder's outputs and the 9 window features."""
    torch.manual_seed(seed)
    stop = get_stop(subject)
    scale_seq, scale_static = get_scaler(inputs['sequence'][~stop], (0, 2)), get_scaler(inputs['static'][~stop], (0,))
    model = ConvHead(inputs['sequence'].shape[1], inputs['sequence'].shape[2], inputs['static'].shape[1], len(aw.REGIMES), **CONV).to(device)
    epochs = train_network(model, (scale_seq(inputs['sequence']), scale_static(inputs['static'])), get_codes(y), stop, seed, device)

    @torch.inference_mode()
    def predict(new: dict) -> npt.NDArray[np.float64]:
        model.eval()
        seq, static = scale_seq(new['sequence']), scale_static(new['static'])
        return np.concatenate([torch.softmax(model(seq[b].to(device), static[b].to(device)), dim = 1).cpu().numpy()
                               for b in torch.arange(len(seq)).split(8 * TRAINING['batch'])]).astype(np.float64)

    return predict, epochs


FIT = {'tree': fit_tree, 'sngp': fit_sngp, 'conv': fit_conv}


def get_inputs(layer: dl.Layer, parts: dict[str, dt.Part], fit: dt.Part, device: torch.device) -> dict[str, dict]:
    """Per part, what the heads read: ``x`` (N, 41), ``sequence`` (N, 64, 30) and ``static`` (N, 9) = novelty, rhythm."""
    encoded = dt.encode_parts(layer, parts, fit, (ARM,), device)
    out = {}
    for name, part in parts.items():
        x = dt.get_features(encoded[name], ARM)                                                # (N, 41)
        static = x[:, aw.LATENT_DIM:]                                                          # (N, 9)
        out[name] = {'x': x, 'static': static,
                     'sequence': encode_sequence(layer.regime_encoder, part, encoded[name]['rhythm'][WINDOW], device)}
    return out


def join_inputs(a: dict, b: dict) -> dict:
    return {k: np.concatenate([a[k], b[k]]) for k in a}


def get_task_rates(proba: npt.NDArray[np.float64], true: npt.NDArray, person: npt.NDArray, task: npt.NDArray,
                   cutoffs: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """Per task of the steady windows: the share in each band of the unsmoothed u, each window judged with its
    participant's cutoffs. (N, 3), (N,) x 3 -> one row per task."""
    u = aw.get_uncertainty(proba)                                                             # (N,)
    band = np.full(len(u), -1, dtype = np.int64)
    for who, pair in cutoffs.items():
        band = np.where(person == who, dd.get_band(u, pair), band)
    frame = pd.DataFrame({'task': task, 'controller_class': true,
                          **{f'{name} (%)': 100.0 * (band == i) for i, name in enumerate(aw.REGIMES)}})
    grouped = frame.groupby(['task', 'controller_class'])
    return grouped.mean().assign(n = grouped.size()).reset_index()


def run_seed(seed: int, layer: dl.Layer, table: pd.DataFrame, signals: npt.NDArray[np.float32], sets: d13.SampleSets,
             context: npt.NDArray[np.bool_], stride: int, device: torch.device, training: tuple, onsets: tuple,
             heads: tuple[str, ...]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """One seed: the refit table (one row per head, without and with transitions), the per-bout times on ``onsets``
    and the per-task band shares of the steady validation windows."""
    starts = table['start'].to_numpy()
    stored = table[list(aw.RHYTHM)].to_numpy(dtype = np.float32)
    subject = table['subject'].astype(str).to_numpy()
    rows = {'train': dl.get_refit_rows(table, 'train', stride, context, sets.fit_rows),
            'val': dl.get_refit_rows(table, 'val', stride, context, np.array([], dtype = np.int64))}
    true = {k: table['controller_class'].astype(str).to_numpy()[r] for k, r in rows.items()}
    person = subject[rows['val']]
    val_task = table['task'].astype(str).to_numpy()[rows['val']]
    pieces, piece_labels = onsets
    grid = dd.get_splice_starts(pieces)                                                       # (pairs, T)
    train_pieces, train_labels = training
    moved, moved_true = dh.get_transition_windows(table, train_pieces, train_labels, dh.EVERY)
    moved_subject = train_labels['subject'].astype(str).to_numpy()[moved // train_pieces.shape[1]]
    parts = {**{k: dt.Part(signals, starts[r], stored[r]) for k, r in rows.items()},
             'onsets': dt.Part(pieces.reshape(-1, pieces.shape[2]), grid.ravel(), history = False),
             'moved': dt.Part(train_pieces.reshape(-1, train_pieces.shape[2]), moved, history = False)}
    inputs = get_inputs(layer, parts, dt.Part(signals, starts[sets.fit_rows]), device)
    refit, delay, tasks = [], [], []
    for head in heads:
        for with_transitions in (False, True):
            fit_x = join_inputs(inputs['train'], inputs['moved']) if with_transitions else inputs['train']
            fit_y = np.concatenate([true['train'], moved_true]) if with_transitions else true['train']
            fit_who = np.concatenate([subject[rows['train']], moved_subject]) if with_transitions else subject[rows['train']]
            t0 = time.time()
            predict, epochs = FIT[head](fit_x, fit_y, fit_who, seed, device)
            proba = predict(inputs['val'])
            begun = predict(inputs['onsets']).reshape(*grid.shape, -1)                        # (pairs, T, 3)
            if not (np.isfinite(proba).all() and np.isfinite(begun).all()):
                raise FloatingPointError(f'{head}: non-finite probabilities')
            cutoffs = dt.get_person_cutoffs(aw.get_uncertainty(proba), true['val'], person)
            about = {'head': head, 'transitions_in_training': with_transitions}
            timed = dt.time_onsets(begun, cutoffs, piece_labels).assign(left_jme1_in_3s = dh.count_left(begun, cutoffs, piece_labels), **about)
            delay.append(timed)
            tasks.append(get_task_rates(proba, true['val'], person, val_task, cutoffs).assign(**about))
            control = timed['task'] == dd.CONTROL
            refit.append({**about, 'n_train': len(fit_y), 'n_transition_windows': len(moved_true) if with_transitions else 0,
                          'n_val': len(rows['val']), 'epochs': epochs, 'fit_s': time.time() - t0,
                          **dl.score_refit(proba, true['val'], person),
                          'control: left JME 1.0 within 3 s (%)': 100 * timed.loc[control, 'left_jme1_in_3s'].mean(),
                          'control: exo off (%)': 100 * timed.loc[control, 'response_s'].notna().mean()})
    return pd.DataFrame(refit), pd.concat(delay, ignore_index = True), pd.concat(tasks, ignore_index = True)


def main(argv: list[str] | None = None, sizes: d13.Sizes = d13.Sizes(), train_sizes: dd.Sizes = dh.TRAIN,
         onset_sizes: dd.Sizes = dd.Sizes(), safe_sizes: dd.Sizes = dh.SAFE) -> None:
    parser = argparse.ArgumentParser(description = __doc__.split('\n')[0])
    parser.add_argument('--seeds', type = int, nargs = '+', default = [0], help = 'awareness bundles (the deployed candidates: 0 1 2)')
    parser.add_argument('--heads', nargs = '+', default = list(HEADS), choices = HEADS)
    parser.add_argument('--data-dir', type = Path, default = d13.DATA)
    parser.add_argument('--repo', type = Path, default = dl.REPO, help = "the root the bundles' run paths are relative to")
    parser.add_argument('--bundles', type = Path, default = dl.BUNDLES)
    parser.add_argument('--out', type = Path, default = d13.RESULTS)
    parser.add_argument('--device', default = None)
    a = parser.parse_args(argv)
    t0 = time.time()
    device = d13.resolve_device(a.device)
    table = pd.read_parquet(a.data_dir / d13.TABLE, columns = ['start', 'rec', 'end', 'subject', 'task', 'in_task', 'controller_class',
                                                                'split', *aw.RHYTHM])
    signals = np.load(a.data_dir / 'signals.npy', mmap_mode = 'r')                          # (n_samples, 16) raw units
    context = d13.get_context(table)
    training = dd.build_splices(table, signals, train_sizes, np.random.default_rng(0), 'train', dh.ALL)   # D13 part H's
    dangerous = dd.build_splices(table, signals, onset_sizes, np.random.default_rng(0))     # D13 part G's transitions
    safe = dd.build_splices(table, signals, safe_sizes, np.random.default_rng(1), regimes = (aw.SAFE,))
    kept = (safe[1]['task'] != dd.CONTROL).to_numpy()
    onsets = (np.concatenate([dangerous[0], safe[0][kept]]), pd.concat([dangerous[1], safe[1][kept]], ignore_index = True))
    refits, delays, rates = [], [], []
    for seed in a.seeds:
        layer = dl.load_layer(a.repo, a.bundles, seed, device)
        sets, _ = d13.get_sample_sets(seed, a.repo / layer.bundle.meta['detector_run'], table, signals, sizes, context)
        refit, delay, rate = run_seed(seed, layer, table, signals, sets, context, sizes.refit_stride, device, training, onsets, tuple(a.heads))
        refits.append(refit.assign(seed = seed))
        delays.append(delay.assign(seed = seed))
        rates.append(rate.assign(seed = seed))
        print(f'seed {seed} ({time.time() - t0:.0f} s)\n{refit.round(4).to_string()}', flush = True)
    delay = pd.concat(delays, ignore_index = True)
    keys = ['seed', 'head', 'transitions_in_training']
    frames = {'refit': pd.concat(refits, ignore_index = True), 'delay': delay, 'tasks': pd.concat(rates, ignore_index = True),
              'summary': pd.concat([dd.summarize(g).assign(**dict(zip(keys, key))) for key, g in delay.groupby(keys, sort = False)],
                                   ignore_index = True)}
    a.out.mkdir(parents = True, exist_ok = True)
    for name, frame in frames.items():
        frame.insert(0, 'seed', frame.pop('seed'))
        frame.to_csv(a.out / f'd14_{name}.csv', index = False, float_format = '%.6g')
    meta = json.loads((a.data_dir / 'meta.json').read_text()) if (a.data_dir / 'meta.json').exists() else {}
    (a.out / 'd14.json').write_text(json.dumps(
        {'git_sha': d13.get_git_sha(), 'data_version': meta.get('data_version'), 'device': str(device), 'torch': torch.__version__,
         'seeds': a.seeds, 'heads': a.heads, 'classifier': CLASSIFIER, 'sngp': SNGP, 'conv': CONV, 'training': TRAINING,
         'sequence_steps': SEQ_STEPS, 'clip': CLIP, 'every': dh.EVERY, 'train_sizes': vars(train_sizes), 'safe_sizes': vars(safe_sizes)},
        indent = 2, default = str))
    print(f'wrote d14_refit.csv, d14_delay.csv, d14_summary.csv, d14_tasks.csv and d14.json to {a.out} in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()

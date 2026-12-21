"""D13, part F: the truncation test on the regime path, the TCN-VAE and the rhythm features.

    .venv/bin/python deployment/analyze_d13_tcn.py --seeds 0 1 2

Parts D and E found the LSTM-VAE's window is not what holds the exo-off decision: the trees wait for the TCN-VAE latent
and the rhythm features, both read from 3 s. This part shortens those, with the deployed weights:

  TCN-VAE          its encoder is causal convolutions with left zero padding and a mean over 8 equal segments, so the
                   same weights encode the newest 1.0 to 3.0 s (``encode_tcn``). Its receptive field (1,021 samples) is
                   longer than the 3 s window, so a deployed window already starts on padding. *Carried*: the
                   convolutions run on from 3 s before the window (real history in place of padding) and the newest
                   1.0 to 3.0 s of outputs are pooled, which is what a streaming TCN would give.
  rhythm features  from the newest 2.0 or 2.4 s of the window (``analyze_d13_layer.get_rhythm``). Not shorter: the
                   stride search runs to lags of 1.6 s. They feed the trees and the TCN-VAE's 7 held channels.

Each arm (``ARMS``) is one choice of the three lengths. Per arm the trees are refitted with the deployed settings on
the same windows as part E (every ``refit_stride``-th window of the training participants) and scored on the
validation participants with each participant's two *u* cutoffs chosen on the others (``d13_tcn_refit.csv``). Then the
refitted layer is run over part A's spliced transitions to 3 s after the cut, and the two decisions are timed with
the cutoffs chosen without the transition's participant: *u* reaching cutoff 1 (the JME leaves 1.0) and cutoff 2 (exo
off), before and after the 0.5 s median (``d13_tcn_onset.csv``, ``d13_tcn_latency.csv``). The control splices (ID-safe
onto ID-safe) say what the cut alone does; part D found that it moves *u* past cutoff 1 by itself, so the exo-off
decision is the one to read. The carried arms are scored but not timed (a splice has no history before its context).

Added after part G, which found that walking cut onto the repetitive dangerous tasks waits 1.3 to 2.3 s for the
window to fill: every timed arm is also run over part G's transitions (``analyze_d13_delay.build_splices``: walking,
then 10 s of each dangerous task's recording from the bout's onset) and its exo-off time split into the same three
sources (``d13_tcn_delay.csv``, ``d13_tcn_delay_summary.csv``).
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_d13 as d13  # noqa: E402
import analyze_d13_delay as dd  # noqa: E402
import analyze_d13_layer as dl  # noqa: E402
import awareness as aw  # noqa: E402
from encoder_model import WINDOW, StandardizedEncoder  # noqa: E402
from export_awareness import CLASSIFIER  # noqa: E402
import _regime_classifier as rc  # noqa: E402  (on the path through analyze_d13_layer)

LATENT_STEPS = 8
RHYTHM_WINDOWS = (400, 480, WINDOW)              # samples: the stride search needs lags to 1.6 s (320)
TIMED = (('raw', False), ('0.5 s median', True))


@dataclass(frozen = True)
class Arm:
    """The samples each part of the layer reads."""
    name: str
    tcn: int = WINDOW
    rhythm: int = WINDOW
    lstm: int = WINDOW
    carried: bool = False                        # the TCN run on from 3 s before the window


ARMS = (Arm('deployed lengths'),
        *(Arm('TCN-VAE shorter', tcn = w) for w in (480, 400, 320, 200)),
        *(Arm('TCN-VAE carried', tcn = w, carried = True) for w in sorted(d13.WINDOWS, reverse = True)),
        *(Arm('rhythm features shorter', rhythm = w) for w in (480, 400)),
        *(Arm('TCN-VAE and rhythm features shorter', tcn = w, rhythm = w) for w in (480, 400)),
        *(Arm('whole layer shorter', tcn = w, rhythm = w, lstm = w) for w in (480, 400)))


@dataclass(frozen = True)
class Part:
    """Windows to encode: 3 s windows starting at ``starts`` in ``signals`` (n, 16)."""
    signals: npt.NDArray[np.float32]
    starts: npt.NDArray[np.int64]
    rhythm: npt.NDArray[np.float32] | None = None    # the stored 3 s features (N, 7), where the table has them
    history: bool = True                             # 3 s of the same recording before every window


def get_tcn_input(encoder: StandardizedEncoder, signals: torch.Tensor, rhythm: torch.Tensor) -> torch.Tensor:
    """The TCN-VAE's standardized input: the signals and the 7 rhythm features held over time, as
    ``StandardizedEncoder.forward`` builds it. (B, 16, T), (B, 7) -> (B, 23, T)."""
    x = (signals - encoder.signal_mean) / encoder.signal_std
    held = ((rhythm - encoder.feature_mean) / encoder.feature_std)[:, :, None]
    return torch.cat([x, held.expand(-1, -1, x.shape[2])], dim = 1)


def pool_latent(encoder: StandardizedEncoder, outputs: torch.Tensor) -> torch.Tensor:
    """The posterior mean from the encoder's outputs over a window. (B, 64, W) -> (B, 32)."""
    if outputs.shape[2] % LATENT_STEPS:
        raise ValueError(f'a window of {outputs.shape[2]} samples does not divide into {LATENT_STEPS} latent steps')
    return encoder.vae.mu_head(F.avg_pool1d(outputs, outputs.shape[2] // LATENT_STEPS)).flatten(1)


@torch.inference_mode()
def encode_tcn(encoder: StandardizedEncoder, part: Part, rhythm: npt.NDArray[np.float32], windows: tuple[int, ...],
               device: torch.device, carried: bool = False) -> dict[int, npt.NDArray[np.float32]]:
    """The TCN-VAE's posterior mean on the newest ``window`` samples of each 3 s window, per window length, with
    ``rhythm`` (N, 7) in its held channels. Carried: one pass over the 3 s before and the window, the newest ``window``
    outputs pooled. -> {window: (N, 32)}"""
    out = {w: [] for w in windows}
    first, length = (part.starts - WINDOW, 2 * WINDOW) if carried else (part.starts, WINDOW)
    for i, x in enumerate(d13.iter_windows(part.signals, first, device, length = length)):      # (B, 16, length)
        z = get_tcn_input(encoder, x, torch.from_numpy(np.nan_to_num(rhythm[i * d13.BATCH:i * d13.BATCH + len(x)])).to(device))
        whole = encoder.vae.encoder(z) if carried else None                                    # (B, 64, 1200)
        for w in windows:
            outputs = whole[:, :, -w:] if carried else encoder.vae.encoder(z[:, :, -w:])       # (B, 64, w)
            out[w].append(pool_latent(encoder, outputs).cpu().numpy())
    return {w: np.concatenate(v) for w, v in out.items()}


def get_part_rhythm(part: Part, length: int, chunk: int = 512) -> npt.NDArray[np.float32]:
    """The rhythm features of each window's newest ``length`` samples; the stored ones at 3 s where there are any.
    -> (N, 7)"""
    if length == WINDOW and part.rhythm is not None:
        out = part.rhythm
    else:
        offsets = np.arange(WINDOW)
        out = np.concatenate([dl.get_rhythm(np.asarray(part.signals[part.starts[i:i + chunk, None] + offsets]), length)
                              for i in range(0, len(part.starts), chunk)])
    return out


def encode_parts(layer: dl.Layer, parts: dict[str, Part], fit: Part, arms: tuple[Arm, ...], device: torch.device
                 ) -> dict[str, dict]:
    """Everything the arms read, per part: ``rhythm[length]`` (N, 7), ``tcn[(window, rhythm length, carried)]`` (N, 32)
    and ``novelty[window]`` (N, 2), the LSTM-VAE's scores with their fit redone at that length on ``fit``."""
    lstm = sorted({a.lstm for a in arms})
    fits = {w: aw.fit_novelty(e['mu'], e['logvar'])
            for w, e in d13.encode_lengths(layer.detector, fit.signals, fit.starts, lstm, device).items()}
    out = {}
    for name, part in parts.items():
        mine = [a for a in arms if part.history or not a.carried]
        encoded = d13.encode_lengths(layer.detector, part.signals, part.starts, lstm, device)
        rhythm = {w: get_part_rhythm(part, w) for w in sorted({a.rhythm for a in mine})}
        tcn = {}
        for length, carried in sorted({(a.rhythm, a.carried) for a in mine}):
            windows = tuple(sorted({a.tcn for a in mine if (a.rhythm, a.carried) == (length, carried)}))
            found = encode_tcn(layer.regime_encoder, part, rhythm[length], windows, device, carried)
            tcn.update({(w, length, carried): v for w, v in found.items()})
        out[name] = {'rhythm': rhythm, 'tcn': tcn,
                     'novelty': {w: aw.score_novelty(fits[w], encoded[w]['mu'], encoded[w]['logvar']) for w in lstm}}
    return out


def get_features(encoded: dict, arm: Arm) -> npt.NDArray[np.float64]:
    """One arm's 41 classifier inputs. -> (N, 41)"""
    return aw.get_features(encoded['tcn'][(arm.tcn, arm.rhythm, arm.carried)], encoded['novelty'][arm.lstm],
                           encoded['rhythm'][arm.rhythm])


def get_proba(trees: HistGradientBoostingClassifier, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Class probabilities in ``aw.REGIMES`` order. (N, 41) -> (N, 3)"""
    return pd.DataFrame(trees.predict_proba(x), columns = trees.classes_)[list(aw.REGIMES)].to_numpy()


def get_person_cutoffs(u: npt.NDArray, true: npt.NDArray, person: npt.NDArray) -> dict[str, tuple[float, float]]:
    """Each participant's two u cutoffs, chosen on the other participants. (N,) x 3"""
    return {who: rc.get_cutoffs(u[person != who], true[person != who]) for who in np.unique(person)}


def time_decisions(u: dict[str, npt.NDArray], cutoffs: dict[str, tuple[float, float]], labels: pd.DataFrame) -> pd.DataFrame:
    """Seconds from each transition's window that ends at the cut to u reaching each cutoff of its participant's;
    NaN if it does not within the span. ``u[smoothing]`` is (transitions, T). One row per transition and decision."""
    subject, frames = labels['subject'].to_numpy(), []
    for smoothing, values in u.items():
        for decision, i in dl.DECISIONS:
            below = np.array([np.nextafter(cutoffs[who][i], -np.inf) for who in subject])     # reaching the cutoff counts
            above = np.nan_to_num(values, nan = -np.inf) > below[:, None]
            latency = np.where(above.any(axis = 1), above.argmax(axis = 1) * dl.STEP_S, np.nan)
            frames.append(labels.assign(decision = decision, smoothing = smoothing, latency_s = latency))
    return pd.concat(frames, ignore_index = True)


def time_tcn(encoder: StandardizedEncoder, window: int, device: torch.device, calls: int = 30) -> float:
    """Median milliseconds per batch-1 TCN-VAE encode of ``window`` samples on this machine (not the Jetson)."""
    x = torch.randn(1, len(encoder.signal_mean[0]) + encoder.n_features, window, device = device)
    took = []
    with torch.inference_mode():
        for _ in range(calls + 5):
            t0 = time.perf_counter()
            pool_latent(encoder, encoder.vae.encoder(x)).cpu()
            took.append(time.perf_counter() - t0)
    return 1e3 * float(np.median(took[5:]))


def time_onsets(proba: npt.NDArray[np.float64], cutoffs: dict[str, tuple[float, float]], labels: pd.DataFrame) -> pd.DataFrame:
    """Part G's split of the time to exo off (``analyze_d13_delay.decompose``) on its spliced onsets, each with the
    cutoffs chosen without its participant. ``proba`` (pairs, T, 3) on ``dd.get_splice_starts``. -> one row per pair."""
    target = np.full(len(labels), aw.REGIMES.index(aw.DANGEROUS))
    timed = pd.concat([dd.decompose(proba[group.index.to_numpy()], dl.LEAD, target[:len(group)], cutoffs[who],
                                    group['in_task'].to_numpy()).set_index(group.index)
                       for who, group in labels.groupby('subject')]).sort_index()
    return pd.concat([labels.drop(columns = ['in_task', 'begin']), timed], axis = 1).assign(source = dd.WALKING)


def run_seed(seed: int, layer: dl.Layer, table: pd.DataFrame, signals: npt.NDArray[np.float32], sets: d13.SampleSets,
             context: npt.NDArray[np.bool_], stride: int, device: torch.device,
             onsets: tuple[npt.NDArray[np.float32], pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """One seed: the refit table (one row per arm), the per-transition decision times of the arms that are timed, and
    their split of the time to exo off on part G's spliced ``onsets`` (pieces, labels)."""
    starts = table['start'].to_numpy()
    stored = table[list(aw.RHYTHM)].to_numpy(dtype = np.float32)
    rows = {'train': dl.get_refit_rows(table, 'train', stride, context, sets.fit_rows),
            'val': dl.get_refit_rows(table, 'val', stride, context, np.array([], dtype = np.int64))}
    true = {k: table['controller_class'].astype(str).to_numpy()[r] for k, r in rows.items()}
    person = table['subject'].astype(str).to_numpy()[rows['val']]
    splices = sets.transitions[d13.SPLICED]
    span = splices.starts[:, :1] + d13.STRIDE * np.arange(-dl.LEAD, dl.LONG + 1)             # (transitions, 70)
    pieces, piece_labels = onsets
    grid = dd.get_splice_starts(pieces)                                                       # (pairs, T)
    parts = {**{k: Part(signals, starts[r], stored[r]) for k, r in rows.items()},
             'splices': Part(splices.signals, span.ravel(), history = False),
             'onsets': Part(pieces.reshape(-1, pieces.shape[2]), grid.ravel(), history = False)}
    encoded = encode_parts(layer, parts, Part(signals, starts[sets.fit_rows]), ARMS, device)
    reference = encoded['val']['tcn'][(WINDOW, WINDOW, False)]
    refit, onset, delay = [], [], []
    for arm in ARMS:
        x = {k: get_features(encoded[k], arm) for k in rows}
        trees = HistGradientBoostingClassifier(**CLASSIFIER, random_state = seed).fit(x['train'], true['train'])
        proba = get_proba(trees, x['val'])
        latent = encoded['val']['tcn'][(arm.tcn, arm.rhythm, arm.carried)]
        about = {'arm': arm.name, 'tcn_window_s': arm.tcn / d13.RATE_HZ, 'rhythm_window_s': arm.rhythm / d13.RATE_HZ,
                 'lstm_window_s': arm.lstm / d13.RATE_HZ, 'tcn_carried': arm.carried}
        refit.append({**about, 'n_train': len(rows['train']), 'n_val': len(rows['val']),
                      'latent_rel_rms': float(np.sqrt(((latent - reference) ** 2).mean() / (reference ** 2).mean())),
                      'tcn_encode_ms_here': time_tcn(layer.regime_encoder, 2 * WINDOW if arm.carried else arm.tcn, device),
                      **dl.score_refit(proba, true['val'], person)})
        if not arm.carried:
            cutoffs = get_person_cutoffs(aw.get_uncertainty(proba), true['val'], person)
            moving = get_proba(trees, get_features(encoded['splices'], arm)).reshape(*span.shape, -1)   # (transitions, 70, 3)
            u = {'raw': aw.get_uncertainty(moving[:, dl.LEAD:]), '0.5 s median': aw.get_uncertainty(dl.get_median(moving))}
            onset.append(time_decisions(u, cutoffs, splices.labels).assign(**about))
            begun = get_proba(trees, get_features(encoded['onsets'], arm)).reshape(*grid.shape, -1)   # (pairs, T, 3)
            delay.append(time_onsets(begun, cutoffs, piece_labels).assign(**about))
    return pd.DataFrame(refit), pd.concat(onset, ignore_index = True), pd.concat(delay, ignore_index = True)


def get_latency_table(onset: pd.DataFrame) -> pd.DataFrame:
    """Per arm, decision and class of the movement cut to: the share of transitions that reach the cutoff within 3 s
    and, over those, the median and 90th percentile."""
    keys = ['arm', 'tcn_window_s', 'rhythm_window_s', 'lstm_window_s', 'decision', 'smoothing', 'controller_class']
    grouped = onset.groupby(keys, sort = False)['latency_s']
    return pd.DataFrame({'transitions': grouped.size(), 'reached_pct': 100 * grouped.agg(lambda v: v.notna().mean()),
                         'median_s': grouped.median(), 'p90_s': grouped.quantile(0.9)}).reset_index()


def main(argv: list[str] | None = None, sizes: d13.Sizes = d13.Sizes(), splice_sizes: dd.Sizes = dd.Sizes()) -> None:
    parser = argparse.ArgumentParser(description = __doc__.split('\n')[0])
    parser.add_argument('--seeds', type = int, nargs = '+', default = [0], help = 'awareness bundles (the deployed candidates: 0 1 2)')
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
    refits, onsets, delays = [], [], []
    spliced = dd.build_splices(table, signals, splice_sizes, np.random.default_rng(0))      # part G's transitions
    for seed in a.seeds:
        layer = dl.load_layer(a.repo, a.bundles, seed, device)
        sets, _ = d13.get_sample_sets(seed, a.repo / layer.bundle.meta['detector_run'], table, signals, sizes, context)
        refit, onset, delay = run_seed(seed, layer, table, signals, sets, context, sizes.refit_stride, device, spliced)
        refits.append(refit.assign(seed = seed))
        onsets.append(onset.assign(seed = seed))
        delays.append(delay.assign(seed = seed))
        print(f'seed {seed} ({time.time() - t0:.0f} s)\n{refit.round(4).to_string()}')
    a.out.mkdir(parents = True, exist_ok = True)
    onset = pd.concat(onsets, ignore_index = True)
    delay = pd.concat(delays, ignore_index = True)
    arm_keys = ['seed', 'arm', 'tcn_window_s', 'rhythm_window_s', 'lstm_window_s']
    frames = {'tcn_refit': pd.concat(refits, ignore_index = True), 'tcn_onset': onset, 'tcn_delay': delay,
              'tcn_delay_summary': pd.concat([dd.summarize(g).assign(**dict(zip(arm_keys, key)))
                                              for key, g in delay.groupby(arm_keys, sort = False)], ignore_index = True),
              'tcn_latency': pd.concat([get_latency_table(g).assign(seed = seed) for seed, g in onset.groupby('seed')],
                                       ignore_index = True)}
    for name, frame in frames.items():
        frame.insert(0, 'seed', frame.pop('seed'))
        frame.to_csv(a.out / f'd13_{name}.csv', index = False, float_format = '%.6g')
    meta = json.loads((a.data_dir / 'meta.json').read_text()) if (a.data_dir / 'meta.json').exists() else {}
    (a.out / 'd13_tcn_summary.json').write_text(json.dumps(
        {'git_sha': d13.get_git_sha(), 'data_version': meta.get('data_version'), 'device': str(device), 'torch': torch.__version__,
         'seeds': a.seeds, 'refit_stride': sizes.refit_stride, 'classifier': CLASSIFIER,
         'arms': [vars(arm) for arm in ARMS]}, indent = 2, default = str))
    print(f'wrote {", ".join(f"d13_{name}.csv" for name in frames)} and d13_tcn_summary.json to {a.out} in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()

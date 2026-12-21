"""D13: where in its 3 s window does the deployed LSTM-VAE find a dangerous movement, and can the window be shorter?

    .venv/bin/python deployment/analyze_d13.py                  # seed 0, every part
    .venv/bin/python deployment/analyze_d13.py --seeds 0 1 2
    .venv/bin/python deployment/test_d13.py                     # the check, on synthetic data (about 80 s)
    .venv/bin/python deployment/analyze_d13_layer.py            # parts D and E: the whole layer on the same transitions

Estimated at 10 to 20 min per seed on a laptop CPU, from the encoder's speed on random input; not yet timed on the data.

Runs on the laptop: needs ``data/processed_nature/ae`` and the LSTM-VAE run's ``best.pt`` and ``latents.npz``. Only the
training and validation participants are read; the test participants stay untouched. Writes ``deployment/results/d13_*``
(tables, committed) and ``deployment/artifacts/d13/`` (the fitted SAEs, git-ignored).

Part A, the window with the weights as they are (``d13_truncation.csv``). The LSTM encoder does not depend on the window
length (a recurrence, then the mean over 8 equal segments), so the same weights encode the newest 1.0 to 3.0 s of every
window. The novelty fits are refitted per length on the deployed fit windows. Per length: AUROC of the two novelty
scores, the time from a dangerous bout's onset to its first alarm, and how far the hidden state at the window's end is
from the 3 s one. The 1 s LSTM-VAE trained in E31 is the reference for retraining. A second arm carries the LSTM's
state: it runs on from 3 s before the window instead of starting at rest, and the newest 1.0 to 3.0 s of hidden states
are pooled (``encode_lengths``), which is what a recurrence that is never reset would give. ``d13_per_person.csv`` has
the AUROCs per validation participant.

Part B, a sparse autoencoder on the encoder's hidden state (``d13_sae_quality.csv``). TopK SAEs (``sae_model.py``) on
the layer-2 hidden state, 64 units, one vector per time step. Per dictionary size and seed: variance left unexplained on
the validation participants (against PCA with as many components as the SAE has active features), dead features, how
many features recur across seeds, and whether the novelty scores survive when the SAE's reconstruction replaces the
hidden state.

Part C, what the features do (``d13_features.csv``, ``d13_attribution_steps.csv``, ``d13_knockout.csv``,
``d13_onset.csv``). Everything after the hidden state is linear up to the latent mean (segment means, a 1x1 head), and
the squared Mahalanobis distance is a quadratic form of that mean, so each feature's share of it is exact, not
estimated. The features that separate dangerous from familiar windows are chosen on the training participants, then on
the validation participants they are knocked out (against random feature sets) and timed against the movement's onset
(against the window-level score and a plain Mahalanobis distance on the hidden state).

Two kinds of transition are timed, both on the validation participants. *Rest to task*: a bout's own onset; every
recording holds one task, so this is all the dataset has, and E31 found it saturated (median 0.0 s), because the rest
before a task is itself unfamiliar. *ID-safe to task (spliced)*: 6 s of a person's steady ID-safe movement followed by
the first 3 s of one of their dangerous bouts (``get_splices``), the transition the exo has to catch; the same cut onto
another ID-safe bout is the control for what the cut alone does. Every detector that is timed is calibrated the same
way: its threshold lets ``SPAN_FALSE_ALARM_PCT`` % of 2 s spans of steady ID-safe movement of the training participants
raise an alarm, and every latency is also reported at the other levels of ``FALSE_ALARM_PCTS`` (``d13_onset.csv``;
``d13_latency.csv`` adds the spread across participants). A supervised probe (``fit_probe``) is timed beside the SAE's
features as the reference for what one labelled direction in the hidden state can do.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.linalg import cho_solve
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'deployment'))
import awareness as aw  # noqa: E402
from encoder_model import SIGNALS, WINDOW, StandardizedEncoder, load_encoder  # noqa: E402  (puts ml/common on the path)
import features as ft  # noqa: E402
from models.seq_vae import LATENT_FILTERS, LATENT_STEPS, LOGVAR_CLAMP  # noqa: E402
import sae_model as sm  # noqa: E402

DATA = REPO / 'data' / 'processed_nature' / 'ae'
RUNS = REPO / 'notebooks' / 'nature' / 'model_exploration' / 'runs' / 'vae'
RESULTS = REPO / 'deployment' / 'results'
ARTIFACTS = REPO / 'deployment' / 'artifacts' / 'd13'
TABLE = 'windows_raw_3s_spectral.parquet'        # the 3 s windows; raw_3s reads it without the rhythm features
DETECTOR = 'lstm_vae_raw_3s_b1_fixed_s{seed}'    # the deployed novelty model (E31, E42)
TRAINED_1S = 'lstm_vae_b1_fixed_s{seed}'         # the same model trained on 1 s windows (E31)
RATE_HZ = 200
STRIDE = 10                                      # samples between window ends (ae_data.STRIDE)
WINDOWS = (200, 320, 400, 480, 600)              # samples: 1.0, 1.6, 2.0, 2.4, 3.0 s; each divides into 8 latent steps
FIT_SHARE, FIT_SEED = 0.75, 0                    # the novelty fits' part of the exported training windows (notebook 05)
SPAN = 40                                        # windows after a span's first: 2 s
STEADY_FROM = 60                                 # a bout's windows from here on hold in-task samples only (3 s)
SPAN_FALSE_ALARM_PCT = 5.0                       # steady ID-safe 2 s spans allowed to raise an alarm: the hypotheses' level
FALSE_ALARM_PCTS = (1.0, 5.0, 10.0)              # every latency is also reported at these levels
HOLD = 20                                        # samples in the per-sample detectors' causal mean (100 ms)
BLEND = 20                                       # samples over which a splice's step is taken out (100 ms)
SETTLE = 100                                     # samples for the velocity filter to forget its start (measured: 4e-5 deg/s)
ANGLE = tuple(SIGNALS.index(f'enc_angle_{s}') for s in 'lr')
VELOCITY = tuple(SIGNALS.index(f'enc_velo_{s}') for s in 'lr')
REST, SPLICED = 'rest to task', 'ID-safe to task (spliced)'
DEPLOYED, CARRIED = 'deployed weights', 'deployed weights, state carried'
SCORES = ('Mahalanobis', 'posterior variance')
BATCH = 256


@dataclass(frozen = True)
class Sizes:
    """How much data each step reads; the defaults are D13's, the test shrinks them."""
    per_class_fit: int = 2_000                   # training-participant windows per class the SAEs are fitted on
    per_class_eval: int = 1_000                  # windows per class of the selection (train) and evaluation (val) samples
    time_stride: int = 5                         # every 5th hidden state of a fit window goes to the SAE (25 ms)
    calibration_spans: int = 300
    splice_bouts_per_class: int = 60             # validation bouts (dangerous, and ID-safe as the control) spliced onto ID-safe
    splices_per_bout: int = 3                    # each onto this many different stretches of the same person's ID-safe movement
    sae_features: tuple[int, ...] = (128, 256, 512)
    sae_k: int = 8
    sae_seeds: tuple[int, ...] = (0, 1, 2)
    sae_epochs: int = 20
    chosen_features: int = 256                   # the dictionary Part C reads (its first seed)
    n_top: int = 10                              # features knocked out and timed
    n_random_sets: int = 20
    stable_cosine: float = 0.9                   # a feature recurs when another seed has a decoder column this close
    refit_stride: int = 10                       # analyze_d13_layer.py part E: every 10th window (0.5 s apart) refits the trees


# ----------------------------------------------------------------------------- data

def resolve_device(name: str | None) -> torch.device:
    if name is None:
        name = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    return torch.device(name)


def get_git_sha() -> str:
    """Short SHA of HEAD, '-dirty' when the tree has changes."""
    sha = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd = REPO, capture_output = True, text = True,
                         check = True, timeout = 10).stdout.strip()
    dirty = subprocess.run(['git', 'status', '--porcelain'], cwd = REPO, capture_output = True, text = True,
                           check = True, timeout = 10).stdout.strip()
    return sha + ('-dirty' if dirty else '')


def get_fit_split(n_train: int) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Fit and calibration indices within a run's exported training windows, as ``_novelty_scores.get_fit_split``."""
    order = np.random.default_rng(FIT_SEED).permutation(n_train)
    cut = int(FIT_SHARE * n_train)
    return np.sort(order[:cut]), np.sort(order[cut:])


def get_auroc(positive: npt.NDArray, negative: npt.NDArray) -> float:
    """P(a positive scores above a negative), ties counted half; NaN when either side is empty."""
    if not len(positive) or not len(negative):
        return float('nan')
    ordered = np.sort(negative)
    below = np.searchsorted(ordered, positive, 'left')
    tied = np.searchsorted(ordered, positive, 'right') - below
    return float((below.sum() + 0.5 * tied.sum()) / (len(positive) * len(ordered)))


def get_bouts(table: pd.DataFrame, split: str) -> tuple[pd.DataFrame, npt.NDArray[np.int64]]:
    """In-task bouts of one participant split: runs of windows of one recording, one stride apart, that end in the task.

    Returns one row per bout (``first``: its first window's position in the second return value, ``n`` windows, task,
    controller class) and the split's table rows in (recording, end) order. ``true_onset`` marks bouts whose first window
    follows, one stride earlier, a window that ended outside the task: the task began within those 50 ms. Other bouts
    begin at a gap in the table (a recording that starts in the task, or missing samples) and have no known onset.
    """
    idx = np.flatnonzero((table['split'] == split).to_numpy())
    rec, end = table['rec'].to_numpy()[idx], table['end'].to_numpy()[idx]
    order = np.lexsort((end, rec))
    rows, rec, end = idx[order], rec[order], end[order]
    inside = table['in_task'].to_numpy(bool)[rows]
    follows = np.r_[False, (rec[1:] == rec[:-1]) & (end[1:] - end[:-1] == STRIDE)]      # one stride after the row before
    before = np.r_[False, inside[:-1]]
    is_first = inside & ~(follows & before)
    first = np.flatnonzero(is_first)
    n = np.bincount((np.cumsum(is_first) - 1)[inside], minlength = len(first))
    bouts = pd.DataFrame({'first': first, 'n': n, 'true_onset': (follows & ~before)[first],
                          'rec': rec[first], 'onset_end': end[first],
                          'task': table['task'].astype(str).to_numpy()[rows[first]],
                          'controller_class': table['controller_class'].astype(str).to_numpy()[rows[first]]})
    return bouts, rows


def get_span_rows(bouts: pd.DataFrame, rows: npt.NDArray[np.int64], offset: int) -> npt.NDArray[np.int64]:
    """Table rows of the ``SPAN + 1`` consecutive windows starting ``offset`` windows into each bout. -> (bouts, 41)."""
    if (bouts['n'] <= offset + SPAN).any():
        raise ValueError(f'every bout needs more than {offset + SPAN} windows')
    return rows[bouts['first'].to_numpy()[:, None] + offset + np.arange(SPAN + 1)]


@dataclass(frozen = True)
class SpanSet:
    """Transitions to time: ``starts`` (spans, 41) index 3 s windows in ``signals`` whose ends step through the 2 s after
    the transition, 50 ms apart; the first window ends at it. ``labels``: what follows it, one row per span."""
    signals: npt.NDArray[np.float32]
    starts: npt.NDArray[np.int64]
    labels: pd.DataFrame
    velocity_dev: float = 0.0                    # splices: recomputed vs recorded hip velocity before the cut, max (deg/s)


def get_context(table: pd.DataFrame) -> npt.NDArray[np.bool_]:
    """Windows whose preceding 3 s are valid samples of the same recording: the window ending ``WINDOW`` samples earlier
    is in the table too (``signals.npy`` has gaps, and recordings follow one another in it). (rows,)"""
    key = table['rec'].to_numpy().astype(np.int64) * 2 ** 32 + table['end'].to_numpy()
    return np.isin(key - WINDOW, key)


def get_splices(table: pd.DataFrame, signals: npt.NDArray[np.float32], bouts: pd.DataFrame, rows: npt.NDArray[np.int64],
                per_class: int, per_bout: int, rng: np.random.Generator) -> SpanSet:
    """Familiar movement cut over to another movement, built from recordings that each hold one task.

    The dataset has no recording that goes from walking into a dangerous task, so every bout's first windows follow rest.
    Here 6 s of a person's steady ID-safe movement are followed by the first 3 s of one of their bouts (dangerous, or
    ID-safe as the control that shows what the cut alone does). The step at the cut is removed by shifting what follows
    by the difference, fading to nothing over ``BLEND`` samples, and the hip velocity after the cut is recomputed from
    the spliced angle with the filter's state carried across it. The first 3 s are context only (the carried-state arm,
    the median's history): the spans' first window is the 3 s before the cut.
    """
    starts, subject = table['start'].to_numpy(), table['subject'].astype(str).to_numpy()
    task = table['task'].astype(str).to_numpy()
    long_enough = bouts[bouts['n'] > STEADY_FROM]
    familiar = long_enough[(long_enough['controller_class'] == aw.ID) & (long_enough['n'] > 2 * STEADY_FROM)]
    if not len(familiar):
        raise ValueError('no ID-safe bout holds 6 s of steady movement to splice from')
    steady = np.concatenate([np.c_[rows[f + 2 * STEADY_FROM:f + n], np.full(n - 2 * STEADY_FROM, b)]   # (table row, bout)
                             for b, f, n in zip(familiar.index, familiar['first'], familiar['n'])])
    pieces, labels, velocity_dev = [], [], 0.0
    for regime in (aw.DANGEROUS, aw.ID):
        targets = long_enough[long_enough['controller_class'] == regime]
        for b in rng.permutation(targets.index)[:per_class]:
            after = rows[targets.at[b, 'first'] + STEADY_FROM]                                # the bout's first 3 s in the task
            usable = steady[(steady[:, 1] != b) & (subject[steady[:, 0]] == subject[after]), 0]
            for before in rng.choice(usable, min(per_bout, len(usable)), replace = False):
                a = np.array(signals[starts[before] - WINDOW:starts[before] + WINDOW])        # (1200, 16), one bout
                c = np.array(signals[starts[after]:starts[after] + WINDOW])                   # (600, 16)
                c[:BLEND] -= (c[0] - a[-1]) * (1 - np.arange(BLEND)[:, None] / BLEND)
                piece = np.concatenate([a, c])                                                # (1800, 16)
                for angle, velocity in zip(ANGLE, VELOCITY):
                    recomputed = ft.get_causal_velocity(piece[:, angle])
                    velocity_dev = max(velocity_dev, float(np.abs(recomputed[SETTLE:len(a)] - a[SETTLE:, velocity]).max()))
                    piece[len(a):, velocity] = recomputed[len(a):]
                pieces.append(piece)
                labels.append({'rec': targets.at[b, 'rec'], 'onset_end': targets.at[b, 'onset_end'], 'task': targets.at[b, 'task'],
                               'controller_class': regime, 'subject': subject[after], 'from_task': task[before]})
    if not pieces:
        raise ValueError('no validation participant has both steady ID-safe movement and another bout longer than 3 s')
    span_starts = 3 * WINDOW * np.arange(len(pieces))[:, None] + WINDOW + STRIDE * np.arange(SPAN + 1)   # (pairs, 41)
    return SpanSet(np.concatenate(pieces), span_starts, pd.DataFrame(labels), velocity_dev)


def sample_rows(table: pd.DataFrame, split: str, per_class: int, rng: np.random.Generator,
                keep: npt.NDArray[np.bool_]) -> npt.NDArray[np.int64]:
    """Up to ``per_class`` in-task windows of each controller class from one participant split, among the rows in
    ``keep``, as sorted table rows."""
    cls = table['controller_class'].astype(str).to_numpy()
    usable = ((table['split'] == split) & table['in_task']).to_numpy() & keep
    picks = []
    for regime in aw.REGIMES:
        candidates = np.flatnonzero(usable & (cls == regime))
        if not len(candidates):
            raise ValueError(f'no in-task {regime} windows in the {split} participants')
        picks.append(rng.choice(candidates, min(per_class, len(candidates)), replace = False))
    return np.sort(np.concatenate(picks))


def iter_windows(signals: npt.NDArray[np.float32], starts: npt.NDArray[np.int64], device: torch.device, batch: int = BATCH,
                 length: int = WINDOW):
    """Batches of raw windows of ``length`` samples from ``signals.npy`` (n_samples, 16), oldest sample first.
    Yields (B, 16, length)."""
    offsets = np.arange(length)
    for i in range(0, len(starts), batch):
        x = signals[starts[i:i + batch, None] + offsets]                                  # (B, W, 16)
        if not np.isfinite(x).all():
            raise FloatingPointError('non-finite samples in a window')
        yield torch.from_numpy(np.ascontiguousarray(x.transpose(0, 2, 1), dtype = np.float32)).to(device)


# ----------------------------------------------------------------------------- the encoder, opened at its hidden state

def get_hidden(encoder: StandardizedEncoder, signals: torch.Tensor) -> torch.Tensor:
    """The LSTM encoder's layer-2 hidden state at every sample. Raw units (B, 16, W) -> (B, W, 64)."""
    x = (signals - encoder.signal_mean) / encoder.signal_std
    return encoder.vae.encoder(x.transpose(1, 2))[0]


def get_pooled(hidden: torch.Tensor) -> torch.Tensor:
    """Hidden-state means over the 8 equal segments of the window. (B, W, H) -> (B, H, 8)."""
    if hidden.shape[1] % LATENT_STEPS:
        raise ValueError(f'a window of {hidden.shape[1]} samples does not divide into {LATENT_STEPS} latent steps')
    return F.avg_pool1d(hidden.transpose(1, 2), hidden.shape[1] // LATENT_STEPS)


def get_latent(encoder: StandardizedEncoder, pooled: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Posterior mean and log variance before its clamp, flattened filter-major. (B, H, 8) -> (B, 32) x 2."""
    return encoder.vae.mu_head(pooled).flatten(1), encoder.vae.logvar_head(pooled).flatten(1)


def clamp_logvar(logvar: npt.NDArray) -> npt.NDArray[np.float32]:
    return np.clip(logvar, -LOGVAR_CLAMP, LOGVAR_CLAMP).astype(np.float32)


@torch.inference_mode()
def encode_lengths(encoder: StandardizedEncoder, signals: npt.NDArray[np.float32], starts: npt.NDArray[np.int64],
                   windows: tuple[int, ...], device: torch.device, carried: bool = False
                   ) -> dict[int, dict[str, npt.NDArray[np.float32]]]:
    """The newest ``window`` samples of each 3 s window through the encoder, per window length: mu, logvar (N, 32) and
    the hidden state at the window's end (N, 64).

    As deployed the LSTM starts at rest at the window's first sample. With ``carried`` it has run on from 3 s before
    the 3 s window (every start needs that context, ``get_context``) and only the newest ``window`` hidden states are
    pooled: what a recurrence that is never reset would give, if it forgets within those seconds (H1)."""
    lead = WINDOW if carried else 0
    parts = {w: {'mu': [], 'logvar': [], 'h_end': []} for w in windows}
    for x in iter_windows(signals, starts - lead, device, length = WINDOW + lead):
        full = get_hidden(encoder, x) if carried else None                                 # (B, 1200, 64)
        for window in windows:
            hidden = full[:, -window:] if carried else get_hidden(encoder, x[:, :, WINDOW - window:])   # (B, window, 64)
            mu, logvar = get_latent(encoder, get_pooled(hidden))
            for key, value in (('mu', mu), ('logvar', logvar.clamp(-LOGVAR_CLAMP, LOGVAR_CLAMP)), ('h_end', hidden[:, -1])):
                parts[window][key].append(value.cpu().numpy())
    return {w: {k: np.concatenate(v) for k, v in p.items()} for w, p in parts.items()}


def encode(encoder: StandardizedEncoder, signals: npt.NDArray[np.float32], starts: npt.NDArray[np.int64], window: int,
           device: torch.device) -> dict[str, npt.NDArray[np.float32]]:
    """One length of ``encode_lengths``, the LSTM starting at rest as deployed."""
    return encode_lengths(encoder, signals, starts, (window,), device)[window]


def get_scores(fit: aw.NoveltyFit, mu: npt.NDArray, logvar: npt.NDArray) -> dict[str, npt.NDArray[np.float64]]:
    """The deployed novelty scores by name. (N, 32) x 2 -> two (N,)."""
    return dict(zip(SCORES, aw.score_novelty(fit, mu, logvar.astype(np.float32)).T))


# ----------------------------------------------------------------------------- alarms

def get_span_threshold(span_maxima: npt.NDArray, false_alarm_pct: float = SPAN_FALSE_ALARM_PCT) -> float:
    """The level ``false_alarm_pct`` % of calibration spans' largest values exceed. (spans,) -> scalar."""
    return float(np.percentile(span_maxima, 100 - false_alarm_pct))


def time_alarms(values: npt.NDArray, calibration: npt.NDArray, step_s: float, labels: pd.DataFrame, transition: str,
                detector: str) -> pd.DataFrame:
    """One detector on one set of transitions at every level of ``FALSE_ALARM_PCTS``: the transitions' labels with the
    seconds to the first alarm (NaN if none in the span). ``values`` (transitions, T) and ``calibration`` (spans, T')
    are the detector's values over time, larger = more alarming."""
    maxima = calibration.max(axis = 1)
    return pd.concat([labels.assign(transition = transition, detector = detector, false_alarm_pct = pct,
                                    latency_s = get_first_crossing(values, get_span_threshold(maxima, pct), step_s))
                      for pct in FALSE_ALARM_PCTS], ignore_index = True)


def get_first_crossing(values: npt.NDArray, threshold: float, step_s: float) -> npt.NDArray[np.float64]:
    """Seconds from each row's first value to the first one above ``threshold``; NaN if none. (N, T) -> (N,)."""
    above = values > threshold
    return np.where(above.any(axis = 1), above.argmax(axis = 1) * step_s, np.nan)


def summarize_latency(latency: npt.NDArray[np.float64]) -> dict[str, float]:
    """Share of bouts that raised an alarm within the 2 s span and, over those, the median and 90th percentile."""
    caught = np.isfinite(latency)
    return {'bouts': len(latency), 'alarm_pct': 100 * caught.mean() if len(latency) else np.nan,
            'median_s': float(np.median(latency[caught])) if caught.any() else np.nan,
            'p90_s': float(np.percentile(latency[caught], 90)) if caught.any() else np.nan}


def get_latency_table(onset: pd.DataFrame) -> pd.DataFrame:
    """Per transition kind, class, detector and false-alarm level: ``summarize_latency`` over the transitions, and the
    spread of the same numbers across participants (a pooled median over few bouts hides who it comes from)."""
    keys = ['transition', 'controller_class', 'detector', 'false_alarm_pct']
    rows = []
    for key, group in onset.groupby(keys, sort = False):
        people = [summarize_latency(g['latency_s'].to_numpy()) for _, g in group.groupby(group['subject'].astype(str))]
        medians = np.array([p['median_s'] for p in people], dtype = np.float64)
        rows.append({**dict(zip(keys, key)), **summarize_latency(group['latency_s'].to_numpy()), 'people': len(people),
                     'person_alarm_pct_min': min(p['alarm_pct'] for p in people),
                     'person_median_s_min': np.nanmin(medians) if np.isfinite(medians).any() else np.nan,
                     'person_median_s_max': np.nanmax(medians) if np.isfinite(medians).any() else np.nan})
    return pd.DataFrame(rows)


@torch.inference_mode()
def time_encoder(encoder: StandardizedEncoder, window: int, device: torch.device, calls: int = 50, carried: bool = False) -> float:
    """Median milliseconds per batch-1 encode on this machine (not the Jetson). Random input; latency ignores values.
    ``carried``: one 50 ms tick of a recurrence that is never reset, ``STRIDE`` new samples from a kept state, then the
    pooling of ``window`` stored hidden states."""
    lstm = encoder.vae.encoder
    x = torch.randn(1, 16, window, device = device)
    state = tuple(torch.zeros(lstm.num_layers, 1, lstm.hidden_size, device = device) for _ in range(2))
    times = []
    for i in range(calls + 10):
        t0 = time.perf_counter()
        if carried:
            new = lstm(((x[:, :, -STRIDE:] - encoder.signal_mean) / encoder.signal_std).transpose(1, 2), state)[0]   # (1, 10, 64)
            hidden = torch.cat([x.new_zeros(1, window - STRIDE, lstm.hidden_size), new], dim = 1)
        else:
            hidden = get_hidden(encoder, x)
        get_latent(encoder, get_pooled(hidden))[0].cpu()
        if i >= 10:
            times.append(1e3 * (time.perf_counter() - t0))
    return float(np.median(times))


# ----------------------------------------------------------------------------- part A: shorter windows, same weights

def run_truncation(encoders: dict[str, StandardizedEncoder], table: pd.DataFrame, signals: npt.NDArray[np.float32],
                   fit_rows: npt.NDArray[np.int64], eval_rows: npt.NDArray[np.int64], calibration: npt.NDArray[np.int64],
                   transitions: dict[str, SpanSet], context: npt.NDArray[np.bool_], device: torch.device
                   ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, aw.NoveltyFit]:
    """Part A. ``encoders`` maps a label to an encoder, ``DEPLOYED`` first: it is run at every length in ``WINDOWS``,
    as deployed and with its state carried (``CARRIED``); any other label at 1 s only. ``calibration`` holds
    (spans, 41) table rows of steady ID-safe movement; every evaluated window has its 3 s of context. Returns the
    summary table, the per-transition latencies (long, every false-alarm level), the AUROCs per participant, and the
    deployed 3 s novelty fit."""
    starts = table['start'].to_numpy()
    cls = table['controller_class'].astype(str).to_numpy()[eval_rows]
    person = table['subject'].astype(str).to_numpy()[eval_rows]
    arms = [(label, encoder, False, WINDOWS if label == DEPLOYED else WINDOWS[:1]) for label, encoder in encoders.items()]
    arms.insert(1, (CARRIED, encoders[DEPLOYED], True, WINDOWS))
    reference_end, deployed_fit, summary, per_bout, per_person = None, None, [], [], []
    for label, encoder, carried, windows in arms:
        fit_starts = starts[fit_rows[context[fit_rows]] if carried else fit_rows]
        encoded = {k: encode_lengths(encoder, signals, v, windows, device, carried)
                   for k, v in (('fit', fit_starts), ('eval', starts[eval_rows]), ('calibration', starts[calibration.ravel()]))}
        encoded.update({k: encode_lengths(encoder, t.signals, t.starts.ravel(), windows, device, carried)
                        for k, t in transitions.items()})
        for window in sorted(windows, reverse = True):
            fit = aw.fit_novelty(encoded['fit'][window]['mu'], encoded['fit'][window]['logvar'])
            sample = encoded['eval'][window]
            scores = get_scores(fit, sample['mu'], sample['logvar'])
            span_scores = {k: {s: v.reshape(-1, SPAN + 1) for s, v in
                               get_scores(fit, encoded[k][window]['mu'], encoded[k][window]['logvar']).items()}
                           for k in ('calibration', *transitions)}
            row = {'encoder': label, 'window_s': window / RATE_HZ, 'n_fit_windows': len(fit_starts),
                   'encode_ms_here': time_encoder(encoder, window, device, carried = carried)}
            if label == DEPLOYED and window == WINDOW:
                reference_end, deployed_fit = sample['h_end'], fit
            if encoder is encoders[DEPLOYED]:
                row['h_end_rel_rms'] = float(np.sqrt(np.mean((sample['h_end'] - reference_end) ** 2)
                                                     / np.mean(reference_end ** 2)))
            for score in SCORES:
                value, danger, familiar = scores[score], cls == aw.DANGEROUS, cls == aw.ID
                row[f'AUROC dangerous, {score}'] = get_auroc(value[danger], value[familiar])
                row[f'AUROC unfamiliar, {score}'] = get_auroc(value[~familiar], value[familiar])
                for who in np.unique(person):
                    m = person == who
                    per_person.append({'encoder': label, 'window_s': window / RATE_HZ, 'score': score, 'subject': who,
                                       'n_dangerous': int((m & danger).sum()), 'n_id': int((m & familiar).sum()),
                                       'AUROC dangerous': get_auroc(value[m & danger], value[m & familiar]),
                                       'AUROC unfamiliar': get_auroc(value[m & ~familiar], value[m & familiar])})
                for name, transition in transitions.items():
                    timed = time_alarms(span_scores[name][score], span_scores['calibration'][score], STRIDE / RATE_HZ,
                                        transition.labels, name, f'{label}, {window / RATE_HZ:.1f} s window, {score}')
                    per_bout.append(timed)
                    primary = timed[timed['false_alarm_pct'] == SPAN_FALSE_ALARM_PCT]
                    for regime in (aw.DANGEROUS, aw.ID):
                        stats = summarize_latency(primary.loc[primary['controller_class'] == regime, 'latency_s'].to_numpy())
                        row.update({f'{name}, {regime}: {k}, {score}': v for k, v in stats.items()})
            summary.append(row)
    return pd.DataFrame(summary), pd.concat(per_bout, ignore_index = True), pd.DataFrame(per_person), deployed_fit


# ----------------------------------------------------------------------------- part B: the SAEs

@torch.inference_mode()
def collect_hidden(encoder: StandardizedEncoder, signals: npt.NDArray[np.float32], starts: npt.NDArray[np.int64],
                   time_stride: int, rng: np.random.Generator, device: torch.device) -> torch.Tensor:
    """Hidden states of some windows, every ``time_stride``-th sample from a random phase per batch. -> (M, 64), on device."""
    parts = [get_hidden(encoder, x)[:, int(rng.integers(time_stride))::time_stride].reshape(-1, encoder.vae.encoder.hidden_size)
             for x in iter_windows(signals, starts, device)]
    return torch.cat(parts)


def get_pca(x: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean (D,) and the top ``k`` principal directions (D, k) of activations (N, D)."""
    mean = x.mean(dim = 0)
    cov = torch.cov((x - mean).T.cpu().double())                                        # float64 on the CPU (MPS has none)
    return mean, torch.linalg.eigh(cov).eigenvectors[:, -k:].float().to(x.device)


def get_stable_share(decoders: list[torch.Tensor], cosine: float) -> tuple[float, npt.NDArray[np.float32]]:
    """Share of the first decoder's columns that have a column within ``cosine`` in every other seed's decoder, and each
    column's smallest best match. Decoders (D, F) with unit columns."""
    if len(decoders) < 2:
        return float('nan'), np.full(decoders[0].shape[1], np.nan, np.float32)
    best = torch.stack([(decoders[0].T @ other).max(dim = 1).values for other in decoders[1:]]).min(dim = 0).values
    return float((best >= cosine).float().mean()), best.cpu().numpy()


def get_sum_of_squares(x: torch.Tensor) -> float:
    """Sum of squares of (M, D), accumulated in float64 on the CPU. -> scalar"""
    return float(x.pow(2).sum(dim = 1).cpu().double().sum())


@torch.inference_mode()
def run_pass(encoder: StandardizedEncoder, saes: dict[str, sm.TopKSAE], pca: tuple[torch.Tensor, torch.Tensor] | None,
             keep: str | None, signals: npt.NDArray[np.float32], starts: npt.NDArray[np.int64], device: torch.device) -> dict:
    """Windows through the encoder and each SAE. Returns the latent (``mu``, ``logvar_raw``: before the clamp), per SAE
    the latent of its reconstruction and its squared error, the hidden state's total sum of squares about its mean, and
    for the SAE named ``keep`` each feature's mean activation per latent step, ``fbar`` (N, F, 8)."""
    out = {'mu': [], 'logvar_raw': [], 'fbar': [], **{f'{k}/mu': [] for k in saes}, **{f'{k}/logvar_raw': [] for k in saes}}
    sse = {k: 0.0 for k in [*saes, 'pca']}
    fired = {k: torch.zeros(s.w_dec.shape[1], dtype = torch.bool, device = device) for k, s in saes.items()}
    total, total_sq, count = 0.0, 0.0, 0
    for x in iter_windows(signals, starts, device):
        hidden = get_hidden(encoder, x)                                                    # (B, W, H)
        b, w, h = hidden.shape
        flat = hidden.reshape(-1, h)
        mu, logvar = get_latent(encoder, get_pooled(hidden))
        out['mu'].append(mu.cpu().numpy())
        out['logvar_raw'].append(logvar.cpu().numpy())
        total, count = total + flat.sum(dim = 0).cpu().double(), count + len(flat)
        total_sq += get_sum_of_squares(flat)
        if pca is not None:
            centered = flat - pca[0]
            sse['pca'] += get_sum_of_squares(centered - centered @ pca[1] @ pca[1].T)
        for key, sae in saes.items():
            recon, f = sae(flat)
            sse[key] += get_sum_of_squares(flat - recon)
            fired[key] |= (f > 0).any(dim = 0)
            mu_hat, logvar_hat = get_latent(encoder, get_pooled(recon.reshape(b, w, h)))
            out[f'{key}/mu'].append(mu_hat.cpu().numpy())
            out[f'{key}/logvar_raw'].append(logvar_hat.cpu().numpy())
            if key == keep:
                out['fbar'].append(get_pooled(f.reshape(b, w, -1)).cpu().numpy())         # (B, F, 8)
    result = {k: np.concatenate(v) for k, v in out.items() if v}
    variance_sum = total_sq - float((total ** 2).sum()) / count                            # sum of squares about the mean
    result['fvu'] = {k: v / variance_sum for k, v in sse.items()}
    result['dead_share'] = {k: float((~v).float().mean()) for k, v in fired.items()}
    return result


# ----------------------------------------------------------------------------- part C: attribution, knockout, timing

def get_maha_weights(fit: aw.NoveltyFit, mu: npt.NDArray) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """The squared Mahalanobis distance as a dot product: ``d`` (the latent minus the fit mean) and ``q`` (the inverse
    covariance times d), both zero on units the fit dropped, so the distance is (d * q).sum(1). (N, 32) -> (N, 32) x 2."""
    d, q = np.zeros(mu.shape), np.zeros(mu.shape)
    d[:, fit.maha_keep] = mu.astype(np.float64)[:, fit.maha_keep] - fit.maha_mean
    q[:, fit.maha_keep] = cho_solve((fit.maha_chol, False), d[:, fit.maha_keep].T).T
    return d, q


def attribute_steps(d: npt.NDArray, q: npt.NDArray) -> npt.NDArray[np.float64]:
    """Each latent step's part of the squared Mahalanobis distance; rows sum to it. (N, 32) x 2 -> (N, 8)."""
    return (d * q).reshape(len(d), LATENT_FILTERS, LATENT_STEPS).sum(axis = 1)


def attribute_features(fbar: npt.NDArray, gain: npt.NDArray, q: npt.NDArray) -> npt.NDArray[np.float64]:
    """Each SAE feature's part of the squared Mahalanobis distance: what the distance loses when the feature is removed
    from the hidden state with ``q`` held. ``gain`` (4, F) is the mean head times the decoder. (N, F, 8), (N, 32) -> (N, F)."""
    return np.einsum('pf,nfs,nps->nf', gain, fbar.astype(np.float64), q.reshape(len(q), LATENT_FILTERS, LATENT_STEPS))


def knock_out(latent: npt.NDArray, fbar: npt.NDArray, gain: npt.NDArray, features: npt.NDArray[np.int64]) -> npt.NDArray:
    """The latent mean (or unclamped log variance) with some features removed from the hidden state. Exact, because the
    path from the hidden state is linear. (N, 32), (N, F, 8), (4, F) -> (N, 32)."""
    delta = np.einsum('pf,nfs->nps', gain[:, features], fbar[:, features].astype(np.float64))
    return latent - delta.reshape(len(latent), -1)


def get_causal_mean(x: torch.Tensor, hold: int = HOLD) -> torch.Tensor:
    """Mean over each sample and the ``hold - 1`` before it (fewer at the start). (N, T) -> (N, T)."""
    total = torch.cumsum(F.pad(x, (1, 0)), dim = 1)
    t = torch.arange(1, x.shape[1] + 1, device = x.device)
    lo = (t - hold).clamp(min = 0)
    return (total[:, t] - total[:, lo]) / (t - lo)


@torch.inference_mode()
def fit_hidden_gaussian(encoder: StandardizedEncoder, signals: npt.NDArray[np.float32], starts: npt.NDArray[np.int64],
                        skip: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean (64,) and inverse covariance (64, 64) of the hidden state after each window's first ``skip`` samples."""
    flat = torch.cat([get_hidden(encoder, x)[:, skip:].reshape(-1, encoder.vae.encoder.hidden_size).cpu().double()
                      for x in iter_windows(signals, starts, device)])
    mean = flat.mean(dim = 0)
    cov = torch.cov((flat - mean).T) + 1e-6 * torch.eye(flat.shape[1], dtype = torch.float64)
    return mean.float().to(device), torch.linalg.inv(cov).float().to(device)


@torch.inference_mode()
def fit_probe(encoder: StandardizedEncoder, signals: npt.NDArray[np.float32], starts_familiar: npt.NDArray[np.int64],
              starts_dangerous: npt.NDArray[np.int64], skip: int, time_stride: int, device: torch.device
              ) -> tuple[torch.Tensor, torch.Tensor]:
    """One supervised direction in the hidden state: Fisher's linear discriminant between dangerous and ID-safe hidden
    states (the inverse of the pooled within-class covariance times the difference of the means). Returns the ID-safe
    mean (64,) and the direction (64,). The SAE's features are found without labels; this is what a single labelled
    direction can do with the same hidden state, the reference the chosen features are read against."""
    means, covs = [], []
    for starts in (starts_familiar, starts_dangerous):
        flat = torch.cat([get_hidden(encoder, x)[:, skip::time_stride].reshape(-1, encoder.vae.encoder.hidden_size).cpu().double()
                          for x in iter_windows(signals, starts, device)])                # (M, 64) float64 on the CPU
        means.append(flat.mean(dim = 0))
        covs.append(torch.cov(flat.T))
    within = (covs[0] + covs[1]) / 2 + 1e-6 * torch.eye(len(means[0]), dtype = torch.float64)
    direction = torch.linalg.solve(within, means[1] - means[0])
    return means[0].float().to(device), direction.float().to(device)


@torch.inference_mode()
def get_streams(encoder: StandardizedEncoder, sae: sm.TopKSAE, features: npt.NDArray[np.int64],
                gaussian: tuple[torch.Tensor, torch.Tensor], probe: tuple[torch.Tensor, torch.Tensor],
                signals: npt.NDArray[np.float32], starts: npt.NDArray[np.int64], skip: int, device: torch.device
                ) -> dict[str, npt.NDArray[np.float32]]:
    """Per-sample detectors read from the hidden state, after each window's first ``skip`` samples, each as a 100 ms
    causal mean: the summed activation of ``features``, the hidden state's squared Mahalanobis distance, and its
    projection on the supervised ``probe`` direction. (N, W - skip)."""
    picked = torch.as_tensor(features, device = device)
    out = {'SAE features': [], 'hidden-state Mahalanobis': [], 'supervised probe': []}
    for x in iter_windows(signals, starts, device):
        hidden = get_hidden(encoder, x)
        b, w, h = hidden.shape
        active = sae.encode(hidden.reshape(-1, h))[:, picked].sum(dim = 1).reshape(b, w)
        centered = hidden - gaussian[0]
        distance = torch.einsum('bwi,ij,bwj->bw', centered, gaussian[1], centered)
        projection = torch.einsum('bwi,i->bw', hidden - probe[0], probe[1])
        for key, value in (('SAE features', active), ('hidden-state Mahalanobis', distance), ('supervised probe', projection)):
            out[key].append(get_causal_mean(value)[:, skip:].cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


# ----------------------------------------------------------------------------- one seed, end to end

@dataclass(frozen = True)
class SampleSets:
    """The windows one seed reads, as table rows unless noted. Every evaluated window has its 3 s of context."""
    fit_rows: npt.NDArray[np.int64]              # the deployed novelty fit windows
    sae_rows: npt.NDArray[np.int64]              # training participants: the SAEs' fit
    select_rows: npt.NDArray[np.int64]           # training participants: feature choice, the supervised probe
    eval_rows: npt.NDArray[np.int64]             # validation participants: everything reported per window
    calibration: npt.NDArray[np.int64]           # (spans, 41) steady ID-safe movement of the training participants
    transitions: dict[str, SpanSet]              # validation participants


def get_sample_sets(seed: int, run: Path, table: pd.DataFrame, signals: npt.NDArray[np.float32], sizes: Sizes,
                    context: npt.NDArray[np.bool_]) -> tuple[SampleSets, np.random.Generator]:
    """One seed's samples, and the generator after drawing them. ``analyze_d13_layer.py`` calls this too, so the whole
    layer is timed on the same transitions and calibrated on the same spans as the encoder."""
    rng = np.random.default_rng(seed)
    export = np.load(run / 'latents.npz')
    fit_idx, _ = get_fit_split(int(export['is_train'].sum()))
    fit_rows = export['rows'][export['is_train']][fit_idx]
    starts = table['start'].to_numpy()
    subject = table['subject'].astype(str).to_numpy()
    sae_rows = sample_rows(table, 'train', sizes.per_class_fit, rng, context)
    select_rows = sample_rows(table, 'train', sizes.per_class_eval, rng, context)
    eval_rows = sample_rows(table, 'val', sizes.per_class_eval, rng, context)
    train_bouts, train_order = get_bouts(table, 'train')
    steady = train_bouts[(train_bouts['controller_class'] == aw.ID) & (train_bouts['n'] > STEADY_FROM + SPAN)]
    steady = steady.sample(min(sizes.calibration_spans, len(steady)), random_state = seed)
    val_bouts, val_order = get_bouts(table, 'val')
    onsets = val_bouts[val_bouts['true_onset'] & (val_bouts['n'] > SPAN) & context[val_order[val_bouts['first'].to_numpy()]]]
    onsets = onsets.reset_index(drop = True).assign(subject = lambda f: subject[val_order[f['first'].to_numpy()]])
    if not len(steady) or not (onsets['controller_class'] == aw.DANGEROUS).any():
        raise ValueError('no steady ID-safe training bouts, or no dangerous validation bout with a known onset')
    transitions = {REST: SpanSet(signals, starts[get_span_rows(onsets, val_order, 0)],     # (bouts, 41) from the onset
                                 onsets[['rec', 'onset_end', 'task', 'controller_class', 'subject']]),
                   SPLICED: get_splices(table, signals, val_bouts, val_order, sizes.splice_bouts_per_class,
                                        sizes.splices_per_bout, rng)}
    sets = SampleSets(fit_rows, sae_rows, select_rows, eval_rows, get_span_rows(steady, train_order, STEADY_FROM), transitions)
    return sets, rng


def run_seed(seed: int, table: pd.DataFrame, signals: npt.NDArray[np.float32], runs: Path, artifacts: Path, sizes: Sizes,
             device: torch.device) -> dict[str, pd.DataFrame | dict]:
    """Parts A to C for one LSTM-VAE seed. Returns the result tables (each with a ``seed`` column) and a summary."""
    run = runs / DETECTOR.format(seed = seed)
    encoder, _ = load_encoder(run)
    encoder = encoder.to(device)
    encoders = {DEPLOYED: encoder}
    if (runs / TRAINED_1S.format(seed = seed) / 'best.pt').exists():
        encoders['trained at 1 s (E31)'] = load_encoder(runs / TRAINED_1S.format(seed = seed))[0].to(device)
    else:
        print(f'seed {seed}: no {TRAINED_1S.format(seed = seed)}/best.pt here; the retrained 1 s reference is left out')
    context = get_context(table)
    sets, rng = get_sample_sets(seed, run, table, signals, sizes, context)
    fit_rows, sae_rows, select_rows, eval_rows = sets.fit_rows, sets.sae_rows, sets.select_rows, sets.eval_rows
    calibration, transitions = sets.calibration, sets.transitions
    starts = table['start'].to_numpy()
    cls_all = table['controller_class'].astype(str).to_numpy()

    # part A
    truncation, onset_long, per_person, fit = run_truncation(encoders, table, signals, fit_rows, eval_rows, calibration,
                                                             transitions, context, device)
    check = encode(encoder, signals, starts[eval_rows[:BATCH]], WINDOW, device)
    with torch.inference_mode():
        direct = encoder(next(iter_windows(signals, starts[eval_rows[:BATCH]], device)))
    np.testing.assert_allclose(check['mu'], direct[0].cpu().numpy(), atol = 1e-5, err_msg = 'the opened encoder is not the deployed one')
    np.testing.assert_allclose(check['logvar'], direct[1].cpu().numpy(), atol = 1e-5)

    # part B
    activations = collect_hidden(encoder, signals, starts[sae_rows], sizes.time_stride, rng, device)
    saes, logs = {}, {}
    artifacts.mkdir(parents = True, exist_ok = True)
    for n_features in sizes.sae_features:
        for sae_seed in sizes.sae_seeds:
            config = sm.SaeConfig(n_inputs = activations.shape[1], n_features = n_features, k = sizes.sae_k, seed = sae_seed,
                                  epochs = sizes.sae_epochs)
            key = f'f{n_features}_k{sizes.sae_k}_s{sae_seed}'
            saes[key], logs[key] = sm.train_sae(activations, config, device)
            sm.save_sae(saes[key], config, artifacts / f'sae_vae{seed}_{key}.pt')
    chosen = f'f{sizes.chosen_features}_k{sizes.sae_k}_s{sizes.sae_seeds[0]}'
    pca = get_pca(activations, sizes.sae_k)
    del activations
    val = run_pass(encoder, saes, pca, chosen, signals, starts[eval_rows], device)
    cls = cls_all[eval_rows]
    original = get_scores(fit, val['mu'], clamp_logvar(val['logvar_raw']))
    quality = []
    for n_features in sizes.sae_features:
        keys = [f'f{n_features}_k{sizes.sae_k}_s{s}' for s in sizes.sae_seeds]
        for i, key in enumerate(keys):
            decoders = [saes[k].w_dec.detach() for k in [key, *keys[:i], *keys[i + 1:]]]
            spliced = get_scores(fit, val[f'{key}/mu'], clamp_logvar(val[f'{key}/logvar_raw']))
            row = {'n_features': n_features, 'k': sizes.sae_k, 'sae_seed': sizes.sae_seeds[i], **logs[key],
                   'fvu_val': val['fvu'][key], 'fvu_val_pca_rank_k': val['fvu']['pca'], 'dead_share_val': val['dead_share'][key],
                   'stable_share': get_stable_share(decoders, sizes.stable_cosine)[0],
                   'latent_rel_rms': float(np.sqrt(np.mean((val[f'{key}/mu'] - val['mu']) ** 2) / np.mean(val['mu'] ** 2)))}
            for score in SCORES:
                row[f'AUROC dangerous, {score}'] = get_auroc(original[score][cls == aw.DANGEROUS], original[score][cls == aw.ID])
                row[f'AUROC dangerous, {score}, spliced'] = get_auroc(spliced[score][cls == aw.DANGEROUS], spliced[score][cls == aw.ID])
            quality.append(row)

    # part C: choose the features on the training participants
    sae = saes[chosen]
    chosen_keys = [f'f{sizes.chosen_features}_k{sizes.sae_k}_s{s}' for s in sizes.sae_seeds]
    best_match = get_stable_share([saes[k].w_dec.detach() for k in chosen_keys], sizes.stable_cosine)[1]
    gain = {name: (head.weight[:, :, 0] @ sae.w_dec).detach().cpu().numpy().astype(np.float64)     # (4, F)
            for name, head in (('mu', encoder.vae.mu_head), ('logvar', encoder.vae.logvar_head))}
    select = run_pass(encoder, {chosen: sae}, None, chosen, signals, starts[select_rows], device)
    cls_select = cls_all[select_rows]
    attribution_select = attribute_features(select['fbar'], gain['mu'], get_maha_weights(fit, select['mu'])[1])
    gap_select = attribution_select[cls_select == aw.DANGEROUS].mean(axis = 0) - attribution_select[cls_select == aw.ID].mean(axis = 0)
    alive = np.flatnonzero(select['fbar'].max(axis = (0, 2)) > 0)
    top = np.argsort(-gap_select)[:sizes.n_top]
    most_active = alive[np.argsort(-select['fbar'].mean(axis = (0, 2))[alive])][:sizes.n_top]
    others = np.setdiff1d(alive, top)

    # the features on the validation participants
    d, q = get_maha_weights(fit, val['mu'])
    distance = (d * q).sum(axis = 1)
    np.testing.assert_allclose(distance, original['Mahalanobis'], rtol = 1e-6)
    attribution = attribute_features(val['fbar'], gain['mu'], q)
    gap = attribution[cls == aw.DANGEROUS].mean(axis = 0) - attribution[cls == aw.ID].mean(axis = 0)
    distance_gap = distance[cls == aw.DANGEROUS].mean() - distance[cls == aw.ID].mean()
    window_activation = val['fbar'].mean(axis = 2)                                          # (N, F)
    tasks = table['task'].astype(str).to_numpy()[eval_rows]
    by_task = pd.DataFrame(window_activation).groupby(tasks).mean()
    step_weight = val['fbar'].sum(axis = 0)                                                 # (F, 8)
    features = pd.DataFrame({
        'feature': np.arange(len(gap)), 'rank_train': np.argsort(np.argsort(-gap_select)), 'in_top_set': np.isin(np.arange(len(gap)), top),
        'attribution_gap_train': gap_select, 'attribution_gap_val': gap, 'share_of_distance_gap_val': gap / distance_gap,
        **{f'active_pct, {r}': 100 * (window_activation[cls == r] > 0).mean(axis = 0) for r in aw.REGIMES},
        'AUROC dangerous, window activation': [get_auroc(a[cls == aw.DANGEROUS], a[cls == aw.ID]) for a in window_activation.T],
        'top_task_val': by_task.idxmax().to_numpy(),
        'mean_step': (step_weight * np.arange(LATENT_STEPS)).sum(axis = 1) / np.maximum(step_weight.sum(axis = 1), 1e-12),
        'best_match_other_seeds': best_match}).sort_values('rank_train')

    steps = attribute_steps(d, q)
    step_rows = [{'windows': 'steady sample', 'controller_class': r, 'n': int((cls == r).sum()), 'mean_distance': distance[cls == r].mean(),
                  **{f'step_{s}_share': steps[cls == r, s].mean() / distance[cls == r].mean() for s in range(LATENT_STEPS)}}
                 for r in aw.REGIMES]

    # knock the chosen features out; random sets of the same size and the most active features are the controls
    def get_knockout_row(label: str, picked: npt.NDArray[np.int64]) -> dict:
        mu = knock_out(val['mu'], val['fbar'], gain['mu'], picked)
        logvar = clamp_logvar(knock_out(val['logvar_raw'], val['fbar'], gain['logvar'], picked))
        knocked = get_scores(fit, mu, logvar)
        return {'set': label, 'n_features': len(picked),
                **{f'AUROC dangerous, {s}': get_auroc(knocked[s][cls == aw.DANGEROUS], knocked[s][cls == aw.ID]) for s in SCORES},
                **{f'AUROC unfamiliar, {s}': get_auroc(knocked[s][cls != aw.ID], knocked[s][cls == aw.ID]) for s in SCORES}}
    knockout = [get_knockout_row('none', np.array([], dtype = np.int64)), get_knockout_row('top by attribution (train)', top),
                get_knockout_row('most active (train)', most_active)]
    knockout += [get_knockout_row(f'random {i}', rng.choice(others, min(sizes.n_top, len(others)), replace = False))
                 for i in range(sizes.n_random_sets)]

    # time the per-sample detectors against the onset: the window ending 2 s into each bout holds 1 s before and 2 s after
    skip = WINDOW - SPAN * STRIDE
    gaussian = fit_hidden_gaussian(encoder, signals, starts[calibration[:, -1]], skip, device)
    probe = fit_probe(encoder, signals, starts[select_rows[cls_select == aw.ID]], starts[select_rows[cls_select == aw.DANGEROUS]],
                      skip, sizes.time_stride, device)
    calibration_streams = get_streams(encoder, sae, top, gaussian, probe, signals, starts[calibration[:, -1]], skip, device)
    stream_long = []
    for name, transition in transitions.items():
        streams = get_streams(encoder, sae, top, gaussian, probe, transition.signals, transition.starts[:, -1], skip, device)
        stream_long += [time_alarms(values, calibration_streams[detector], 1 / RATE_HZ, transition.labels, name,
                                    f'per sample, {detector}') for detector, values in streams.items()]
    onset_long = pd.concat([onset_long, *stream_long], ignore_index = True)

    # the latent steps' shares as a dangerous movement fills the window from its newest end
    for name, transition in transitions.items():
        dangerous_spans = transition.starts[(transition.labels['controller_class'] == aw.DANGEROUS).to_numpy()]
        for k in range(0, SPAN + 1, 10):
            latent = encode(encoder, transition.signals, dangerous_spans[:, k], WINDOW, device)
            d_k, q_k = get_maha_weights(fit, latent['mu'])
            total = (d_k * q_k).sum(axis = 1).mean()
            step_rows.append({'windows': f'{name}, {k * STRIDE / RATE_HZ:.1f} s in', 'controller_class': aw.DANGEROUS, 'n': len(d_k),
                              'mean_distance': total, **{f'step_{s}_share': attribute_steps(d_k, q_k)[:, s].mean() / total
                                                         for s in range(LATENT_STEPS)}})

    knockout = pd.DataFrame(knockout)
    random_sets = knockout[knockout['set'].str.startswith('random')]
    base, hit = (knockout.loc[knockout['set'] == s, 'AUROC dangerous, Mahalanobis'].iat[0] for s in ('none', 'top by attribution (train)'))
    latency = get_latency_table(onset_long)
    row_3s = truncation[(truncation['encoder'] == DEPLOYED) & (truncation['window_s'] == WINDOW / RATE_HZ)].iloc[0]
    chosen_quality = next(r for r in quality if r['n_features'] == sizes.chosen_features and r['sae_seed'] == sizes.sae_seeds[0])
    summary = {'seed': seed, 'run': run.name, 'n_fit_windows': len(fit_rows), 'n_eval_windows': len(eval_rows),
               'n_calibration_spans': len(calibration),
               'windows with 3 s of context (%)': 100 * float(context.mean()),
               'splice velocity recomputed vs recorded before the cut, max (deg/s)': transitions[SPLICED].velocity_dev,
               'n_transitions': {k: t.labels['controller_class'].value_counts().to_dict() for k, t in transitions.items()},
               'chosen_sae': chosen, 'top_features': top.tolist(),
               'AUROC dangerous 3 s, Mahalanobis': row_3s['AUROC dangerous, Mahalanobis'],
               'h_end_rel_rms by window_s': truncation[truncation['encoder'] == DEPLOYED].set_index('window_s')['h_end_rel_rms'].to_dict(),
               'h_end_rel_rms by window_s, state carried': truncation[truncation['encoder'] == CARRIED].set_index('window_s')['h_end_rel_rms'].to_dict(),
               'chosen fvu_val': chosen_quality['fvu_val'], 'chosen stable_share': chosen_quality['stable_share'],
               'top set share of the distance gap (val)': float(gap[top].sum() / distance_gap),
               'knockout AUROC drop, top set': float(base - hit),
               'knockout AUROC drop, random sets (mean, max)': [float((base - random_sets['AUROC dangerous, Mahalanobis']).mean()),
                                                                float((base - random_sets['AUROC dangerous, Mahalanobis']).max())],
               f'latency at {SPAN_FALSE_ALARM_PCT:g}% span false alarms': latency[latency['false_alarm_pct'] == SPAN_FALSE_ALARM_PCT]
               .drop(columns = 'false_alarm_pct').round(3).to_dict('records')}
    tables = {'truncation': truncation, 'per_person': per_person, 'sae_quality': pd.DataFrame(quality), 'features': features,
              'attribution_steps': pd.DataFrame(step_rows), 'knockout': knockout, 'onset': onset_long, 'latency': latency}
    return {**{k: v.assign(seed = seed) for k, v in tables.items()}, 'summary': summary}


def main(argv: list[str] | None = None, sizes: Sizes = Sizes()) -> None:
    parser = argparse.ArgumentParser(description = __doc__.split('\n')[0])
    parser.add_argument('--seeds', type = int, nargs = '+', default = [0], help = 'LSTM-VAE seeds (the deployed candidates: 0 1 2)')
    parser.add_argument('--data-dir', type = Path, default = DATA)
    parser.add_argument('--runs', type = Path, default = RUNS)
    parser.add_argument('--out', type = Path, default = RESULTS)
    parser.add_argument('--artifacts', type = Path, default = ARTIFACTS)
    parser.add_argument('--device', default = None)
    a = parser.parse_args(argv)
    t0 = time.time()
    device = resolve_device(a.device)
    table = pd.read_parquet(a.data_dir / TABLE, columns = ['start', 'rec', 'end', 'subject', 'task', 'in_task', 'controller_class', 'split'])
    signals = np.load(a.data_dir / 'signals.npy', mmap_mode = 'r')                          # (n_samples, 16) raw units
    results = []
    for seed in a.seeds:
        results.append(run_seed(seed, table, signals, a.runs, a.artifacts, sizes, device))
        print(f'seed {seed} ({time.time() - t0:.0f} s): {json.dumps(results[-1]["summary"], indent = 2, default = str)}')
    a.out.mkdir(parents = True, exist_ok = True)
    for name in ('truncation', 'per_person', 'sae_quality', 'features', 'attribution_steps', 'knockout', 'onset', 'latency'):
        frame = pd.concat([r[name] for r in results], ignore_index = True)
        frame.insert(0, 'seed', frame.pop('seed'))
        frame.to_csv(a.out / f'd13_{name}.csv', index = False, float_format = '%.6g')
    meta = json.loads((a.data_dir / 'meta.json').read_text()) if (a.data_dir / 'meta.json').exists() else {}
    (a.out / 'd13_summary.json').write_text(json.dumps(
        {'git_sha': get_git_sha(), 'data_version': meta.get('data_version'), 'device': str(device), 'torch': torch.__version__,
         'span_false_alarm_pct': SPAN_FALSE_ALARM_PCT, 'false_alarm_pcts': FALSE_ALARM_PCTS,
         'seeds': [r['summary'] for r in results]}, indent = 2, default = str))
    print(f'wrote {a.out}/d13_*.csv and d13_summary.json in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()

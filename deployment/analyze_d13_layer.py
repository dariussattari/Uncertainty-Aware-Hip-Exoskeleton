"""D13, parts D and E: the whole awareness layer on D13's transitions, and the regime classifier refitted per window length.

    .venv/bin/python deployment/analyze_d13_layer.py --seeds 0 1 2
    .venv/bin/python deployment/analyze_d13_layer.py --seeds 0 1 2 \\
        --lab data/exo_walk/2026-11-05/raw/HIP011_recovered.bin --lab-stand 60 68 --lab-walk 42 57

``analyze_d13.py`` times the LSTM-VAE's novelty scores alone. The exo does not act on them: it acts on the regime, which
comes out of the boosted trees (TCN-VAE latent 32 + the two novelty scores + 7 rhythm features), a 0.5 s causal median
on the class probabilities, and two cutoffs on *u*. The TCN-VAE reads 3 s too, and the trees lean on its latent, not on
the novelty scores, for OOD-dangerous (E38). So a faster LSTM-VAE need not give a faster regime. These parts measure
where the time goes, on the same transitions and the same calibration spans as parts A to C
(``analyze_d13.get_sample_sets``), with the deployed bundle ``deployment/artifacts/awareness_s<seed>.npz`` and the two
encoder runs it names (the TCN-VAE in PyTorch; D07: its TensorRT engine gives the same regimes).

Part D, the layer stage by stage (``d13_layer_onset.csv``, ``d13_layer_latency.csv``). Per transition, the time to the
first alarm of each stage: the two novelty scores, p(dangerous) from the trees, the same after the median, *u* before
and after the median. Each is calibrated as in part A (a share of steady ID-safe 2 s spans may alarm), so the stages
are compared at equal false-alarm rates. The deployed decisions (*u* reaching cutoff 1: the JME leaves 1.0; cutoff 2:
exo off) are timed at the bundle's own cutoffs, with the share of calibration spans that reach them reported in place
of a chosen rate. Three counterfactuals say which input moves p(dangerous): one input group (TCN latent, novelty
scores, rhythm features) is held at its value in the window that ends at the transition while the others run on.

Part E, the classifier at each LSTM-VAE window (``d13_refit.csv``). A shorter window changes two of the trees' 41
inputs, and they were fitted on 3 s scores. Per window length (LSTM starting at rest, and with its state carried), the
novelty fit and the trees are refitted on a subsample of the training participants (every ``refit_stride``-th window)
and scored on the validation participants: macro F1, dangerous windows sent to JME 1.0, safe windows switched off. The
cutoffs for each validation participant are chosen on the other three. A classifier without the two novelty scores
bounds what the LSTM-VAE's window can matter. No median here (it is the same for every length), so the reference is
the 3 s refit in this table, not the deployed bundle's published scores.

Lab exo (``d13_lab_lags.csv``, with ``--lab``). The lab exo's recordings have no labelled onsets to the precision
latency needs, so this is label-free: each time the unsmoothed *u* rises through a deployed cutoff after 0.5 s below
it, how long until the median-smoothed *u* follows (the median's delay on a real transition), and how long before it
the LSTM-VAE's Mahalanobis score crossed its Nature-calibrated threshold.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
import torch

REPO = Path(__file__).resolve().parents[1]
for folder in (REPO / 'deployment', REPO / 'notebooks' / 'nature' / 'model_exploration' / 'onboard',
               REPO / 'data_processing' / 'python'):
    sys.path.insert(0, str(folder))
import analyze_d13 as d13  # noqa: E402  (puts ml/common on the path)
import awareness as aw  # noqa: E402
from encoder_model import SIGNALS, WINDOW, StandardizedEncoder, load_encoder  # noqa: E402
from export_awareness import CLASSIFIER  # noqa: E402  (the deployed trees' settings)
import features as ft  # noqa: E402
import _regime_classifier as rc  # noqa: E402
import awareness_replay as ar  # noqa: E402
import exo_log  # noqa: E402
import nature_frame as nf  # noqa: E402

BUNDLES = REPO / 'deployment' / 'artifacts'
UP = tuple(SIGNALS.index(f'thigh_accel_x_{s}') for s in 'lr')    # the thigh's long axis (Nature y), as awareness_replay
LEAD = int(aw.FILTER_S * aw.RATE_HZ) // d13.STRIDE - 1          # windows before a window that its median reads: 9
STEP_S = d13.STRIDE / d13.RATE_HZ
MAHALANOBIS, VARIANCE = 'LSTM-VAE Mahalanobis', 'LSTM-VAE posterior variance'
P_RAW, P_MEDIAN = 'p(dangerous), raw', 'p(dangerous), 0.5 s median'
U_RAW, U_MEDIAN = 'u, raw', 'u, 0.5 s median'
GROUPS = {'TCN latent': slice(0, aw.LATENT_DIM), 'novelty scores': slice(aw.LATENT_DIM, aw.LATENT_DIM + len(aw.NOVELTY)),
          'rhythm features': slice(aw.LATENT_DIM + len(aw.NOVELTY), aw.N_FEATURES)}
DECISIONS = (('JME leaves 1.0', 0), ('exo off', 1))               # the bundle's cutoff each decision is u reaching
NO_NOVELTY = 'no novelty scores'
LONG = WINDOW // d13.STRIDE                      # windows to 3 s after a splice's cut, where its piece ends: 60
IN_TASK_S = (1, 2, 3, 4, 6, 10)                  # bin edges: seconds since a bout's first in-task window


@dataclass(frozen = True)
class Layer:
    """One seed's deployed awareness layer on this machine."""
    bundle: aw.AwarenessBundle
    detector: StandardizedEncoder                # LSTM-VAE (novelty)
    regime_encoder: StandardizedEncoder          # TCN-VAE (regime latent), PyTorch


def load_layer(repo: Path, bundles: Path, seed: int, device: torch.device) -> Layer:
    """The bundle ``awareness_s<seed>.npz`` and the two encoder runs its metadata names, under ``repo``."""
    bundle = aw.load_bundle(bundles / f'awareness_s{seed}.npz')
    return Layer(bundle, load_encoder(repo / bundle.meta['detector_run'])[0].to(device),
                 load_encoder(repo / bundle.meta['encoder_run'])[0].to(device))


# ----------------------------------------------------------------------------- the layer, stage by stage

def get_rhythm(windows: npt.NDArray[np.float32], length: int = WINDOW) -> npt.NDArray[np.float32]:
    """The 7 rhythm features of each 3 s window from the window itself, as ``awareness_replay.get_inputs`` computes
    them live; with a shorter ``length``, from its newest ``length`` samples only (``analyze_d13_tcn.py``). NaN where
    a window has no usable signal. (B, 600, 16) -> (B, 7), ``aw.RHYTHM`` order."""
    flat = windows[:, -length:].reshape(-1, windows.shape[2]).astype(np.float64)           # the windows end to end
    ends = length - 1 + length * np.arange(len(windows))
    spec = [ft.get_spectral_features(flat[:, angle], ends, length) for angle in d13.ANGLE]
    step = ft.get_step_regularity(flat[:, UP[0]], flat[:, UP[1]], spec[0]['stride_lag'], ends, length)
    step = np.where(np.isfinite(spec[0]['stride_regularity']), step, np.nan)
    return np.column_stack([spec[0]['dominant_hz'], spec[1]['dominant_hz'], spec[0]['spectral_entropy'],
                            spec[1]['spectral_entropy'], spec[0]['stride_regularity'], spec[1]['stride_regularity'],
                            step]).astype(np.float32)


@torch.inference_mode()
def encode_layer(layer: Layer, signals: npt.NDArray[np.float32], starts: npt.NDArray[np.int64], device: torch.device,
                 rhythm: npt.NDArray[np.float32] | None = None) -> dict[str, npt.NDArray[np.float32]]:
    """Both encoders on 3 s windows: the LSTM-VAE's ``mu`` and ``logvar``, the TCN-VAE's ``tcn_mu`` (N, 32 each) and the
    ``rhythm`` features (N, 7) it was given: the stored ones passed in, or computed from each window."""
    out = {'mu': [], 'logvar': [], 'tcn_mu': [], 'rhythm': []}
    for i, x in enumerate(d13.iter_windows(signals, starts, device)):                      # (B, 16, 600)
        held = (get_rhythm(x.cpu().numpy().transpose(0, 2, 1)) if rhythm is None
                else rhythm[i * d13.BATCH:i * d13.BATCH + len(x)].astype(np.float32))        # (B, 7)
        mu, logvar = layer.detector(x)
        tcn_mu, _ = layer.regime_encoder(x, torch.from_numpy(np.nan_to_num(held)).to(device))
        for key, value in (('mu', mu.cpu().numpy()), ('logvar', logvar.cpu().numpy()), ('tcn_mu', tcn_mu.cpu().numpy()),
                           ('rhythm', held)):
            out[key].append(value)
    return {k: np.concatenate(v) for k, v in out.items()}


def get_proba(trees: aw.Trees, x: npt.NDArray[np.float64], chunk: int = 4096) -> npt.NDArray[np.float64]:
    """``aw.get_proba`` in chunks (it holds one node index per row and tree); rows with a non-finite feature are NaN,
    as the device gives no decision for them. (N, 41) -> (N, 3)."""
    proba = np.full((len(x), len(aw.REGIMES)), np.nan)
    rows = np.flatnonzero(np.isfinite(x).all(axis = 1))
    for i in range(0, len(rows), chunk):
        proba[rows[i:i + chunk]] = aw.get_proba(trees, x[rows[i:i + chunk]])
    return proba


def get_median(proba: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """``aw.CausalMedian`` over consecutive windows 50 ms apart: the per-class median of each window and the ``LEAD``
    before it, windows without a decision left out. (S, T, 3) -> (S, T - LEAD, 3)."""
    stacked = np.lib.stride_tricks.sliding_window_view(proba, LEAD + 1, axis = 1)          # (S, T - LEAD, 3, LEAD + 1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)                                     # all-NaN slices stay NaN
        return np.nanmedian(stacked, axis = -1)


def get_stages(bundle: aw.AwarenessBundle, encoded: dict[str, npt.NDArray], shape: tuple[int, int], held: bool = True
               ) -> dict[str, npt.NDArray[np.float64]]:
    """Every stage of the layer over time. ``encoded`` holds S x T windows (``encode_layer``), each row of ``shape``
    (S, T) being T consecutive windows 50 ms apart whose first ``LEAD`` are the median's history. Returns each stage
    as (S, T - LEAD), larger = more alarming. With ``held``, also p(dangerous) with one input group frozen at its
    value in each row's first reported window."""
    novelty = aw.score_novelty(bundle.novelty, encoded['mu'], encoded['logvar'])           # (N, 2)
    x = np.concatenate([encoded['tcn_mu'], novelty, encoded['rhythm']], axis = 1).astype(np.float64)   # (N, 41), NaN rhythm kept
    proba = get_proba(bundle.trees, x).reshape(*shape, -1)                                 # (S, T, 3)
    smoothed = get_median(proba)                                                           # (S, T - LEAD, 3)
    danger = aw.REGIMES.index(aw.DANGEROUS)
    stages = {MAHALANOBIS: novelty[:, 0].reshape(shape)[:, LEAD:], VARIANCE: novelty[:, 1].reshape(shape)[:, LEAD:],
              P_RAW: proba[:, LEAD:, danger], P_MEDIAN: smoothed[:, :, danger],
              U_RAW: aw.get_uncertainty(proba[:, LEAD:]), U_MEDIAN: aw.get_uncertainty(smoothed)}
    if held:
        grid = x.reshape(*shape, -1)
        for name, columns in GROUPS.items():
            frozen = grid.copy()
            frozen[:, :, columns] = grid[:, LEAD:LEAD + 1, columns]
            stages[f'{P_RAW}, {name} held'] = get_proba(bundle.trees, frozen.reshape(len(x), -1)).reshape(*shape, -1)[:, LEAD:, danger]
    return stages


def get_finite(values: npt.NDArray) -> npt.NDArray:
    """Windows without a decision never alarm. NaN -> -inf."""
    return np.where(np.isfinite(values), values, -np.inf)


def time_cutoff(values: npt.NDArray, calibration: npt.NDArray, cutoff: float, labels: pd.DataFrame, transition: str,
                detector: str) -> pd.DataFrame:
    """A deployed decision: seconds to the first value at or above ``cutoff``. ``false_alarm_pct`` is measured, the
    share of calibration spans that reach it. (transitions, T), (spans, T')."""
    below = np.nextafter(cutoff, -np.inf)
    reached = 100 * float((calibration > below).any(axis = 1).mean())
    return labels.assign(transition = transition, detector = detector, false_alarm_pct = reached,
                         latency_s = d13.get_first_crossing(values, below, STEP_S))


def run_stages(layer: Layer, table: pd.DataFrame, signals: npt.NDArray[np.float32], sets: d13.SampleSets,
               device: torch.device) -> tuple[pd.DataFrame, dict]:
    """Part D for one seed: the per-transition latencies (long) and a summary with the thresholds the lab check uses."""
    offsets = d13.STRIDE * np.arange(-LEAD, d13.SPAN + 1)                                  # the median's history, then the span
    starts = table['start'].to_numpy()[sets.calibration[:, 0]][:, None] + offsets          # (spans, 50)
    encoded = encode_layer(layer, signals, starts.ravel(), device)
    stored = table[list(aw.RHYTHM)].to_numpy()[sets.calibration]                           # (spans, 41, 7)
    computed = encoded['rhythm'].reshape(*starts.shape, -1)[:, LEAD:]
    np.testing.assert_allclose(computed, stored, atol = 1e-4, equal_nan = True,
                               err_msg = 'rhythm features computed from the window differ from the stored ones')
    calibration = {k: get_finite(v) for k, v in get_stages(layer.bundle, encoded, starts.shape, held = False).items()}
    frames, undecided = [], int((~np.isfinite(encoded['rhythm']).all(axis = 1)).sum())
    for name, transition in sets.transitions.items():
        horizon = LONG if name == d13.SPLICED else d13.SPAN                                # a splice has 3 s after its cut
        starts = transition.starts[:, :1] + d13.STRIDE * np.arange(-LEAD, horizon + 1)
        encoded = encode_layer(layer, transition.signals, starts.ravel(), device)
        undecided += int((~np.isfinite(encoded['rhythm']).all(axis = 1)).sum())
        stages = {k: get_finite(v) for k, v in get_stages(layer.bundle, encoded, starts.shape).items()}
        for stage, values in stages.items():
            reference = calibration[P_RAW if stage.endswith('held') else stage]
            frames.append(d13.time_alarms(values[:, :d13.SPAN + 1], reference, STEP_S, transition.labels, name, stage))
        for decision, i in DECISIONS:
            frames += [time_cutoff(stages[u][:, :d13.SPAN + 1], calibration[u], layer.bundle.cutoffs[i], transition.labels, name,
                                   f'{decision}: {u} at the deployed cutoff') for u in (U_RAW, U_MEDIAN)]
            if horizon > d13.SPAN:                                                         # the false-alarm share stays the 2 s spans'
                frames += [time_cutoff(stages[u], calibration[u], layer.bundle.cutoffs[i], transition.labels, name,
                                       f'{decision}: {u} at the deployed cutoff, within 3 s') for u in (U_RAW, U_MEDIAN)]
    summary = {'cutoffs': list(layer.bundle.cutoffs), 'windows without rhythm features (no decision)': undecided,
               'thresholds': {k: d13.get_span_threshold(v.max(axis = 1)) for k, v in calibration.items()}}
    return pd.concat(frames, ignore_index = True), summary


def run_by_time(layer: Layer, table: pd.DataFrame, signals: npt.NDArray[np.float32], device: torch.device,
                every: int = 5) -> pd.DataFrame:
    """The deployed decisions on the validation participants' unspliced OOD-dangerous windows, by task and by the
    time since the bout's first in-task window: the share with the unsmoothed u at each deployed cutoff. This is what
    a transition's timing can be read against: a task the layer does not switch off for in steady state cannot be
    switched off for quickly. One row per task, participant and time bin."""
    rows = ((table['split'] == 'val') & table['in_task'] & (table['controller_class'] == aw.DANGEROUS)).to_numpy()
    rows = rows & np.isfinite(table[list(aw.RHYTHM)].to_numpy()).all(axis = 1)
    v = table[rows].sort_values(['rec', 'end'])
    bout = ((v['rec'] != v['rec'].shift()) | (v['end'] - v['end'].shift() > d13.STRIDE)).cumsum()   # runs of in-task windows
    in_s = (v['end'] - v.groupby(bout)['end'].transform('min')) / d13.RATE_HZ
    v, bout, in_s = v.iloc[::every], bout.iloc[::every], in_s.iloc[::every]
    encoded = encode_layer(layer, signals, v['start'].to_numpy(), device, v[list(aw.RHYTHM)].to_numpy(dtype = np.float32))
    x = aw.get_features(encoded['tcn_mu'], aw.score_novelty(layer.bundle.novelty, encoded['mu'], encoded['logvar']),
                        encoded['rhythm'])
    u = aw.get_uncertainty(get_proba(layer.bundle.trees, x))
    labels = [f'{a} to {b} s' for a, b in zip((0, *IN_TASK_S), IN_TASK_S)] + [f'over {IN_TASK_S[-1]} s']
    frame = pd.DataFrame({'task': v['task'].astype(str).to_numpy(), 'subject': v['subject'].astype(str).to_numpy(),
                          'in_task': np.array(labels)[np.searchsorted(IN_TASK_S, in_s.to_numpy(), side = 'left')],
                          'bout': bout.to_numpy(), 'left': u >= layer.bundle.cutoffs[0], 'off': u >= layer.bundle.cutoffs[1]})
    grouped = frame.groupby(['task', 'subject', 'in_task'], sort = False)
    return pd.DataFrame({'bouts': grouped['bout'].nunique(), 'windows': grouped.size(),
                         'jme_left_pct': 100 * grouped['left'].mean(), 'exo_off_pct': 100 * grouped['off'].mean()}).reset_index()


# ----------------------------------------------------------------------------- part E: the classifier per window length

def get_refit_rows(table: pd.DataFrame, split: str, stride: int, keep: npt.NDArray[np.bool_],
                   exclude: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
    """Every ``stride``-th in-task window of a participant split in (recording, time) order, among the rows in ``keep``
    with rhythm features, without the rows in ``exclude`` (the novelty fit's own windows: their scores are in-sample)."""
    usable = ((table['split'] == split) & table['in_task']).to_numpy() & keep
    usable &= np.isfinite(table[list(aw.RHYTHM)].to_numpy()).all(axis = 1)
    rows = np.flatnonzero(usable)
    rows = rows[np.lexsort((table['end'].to_numpy()[rows], table['rec'].to_numpy()[rows]))][::stride]
    return np.setdiff1d(rows, exclude)


def score_refit(proba: npt.NDArray[np.float64], true: npt.NDArray, person: npt.NDArray) -> dict[str, float]:
    """Regime metrics with each participant's two u cutoffs chosen on the other participants. (N, 3), (N,), (N,)."""
    people = np.unique(person)
    if len(people) < 2:
        raise ValueError('the cutoffs are chosen on the other participants: at least two are needed')
    u, pred = aw.get_uncertainty(proba), np.empty(len(true), dtype = object)
    for who in people:
        mine = person == who
        pred[mine] = aw.get_regime(u[mine], rc.get_cutoffs(u[~mine], true[~mine]))
    pred = pred.astype(str)
    f1 = [rc.get_regime_metrics(true[person == who], pred[person == who])['macro F1'] for who in people]
    return {**rc.get_regime_metrics(true, pred), 'macro F1, person min': min(f1), 'macro F1, person max': max(f1)}


def run_refit(seed: int, layer: Layer, table: pd.DataFrame, signals: npt.NDArray[np.float32], sets: d13.SampleSets,
              context: npt.NDArray[np.bool_], stride: int, device: torch.device) -> pd.DataFrame:
    """Part E for one seed: one row per LSTM-VAE arm and window length, and one for the trees without novelty scores."""
    starts = table['start'].to_numpy()
    rhythm = table[list(aw.RHYTHM)].to_numpy(dtype = np.float32)
    rows = {'train': get_refit_rows(table, 'train', stride, context, sets.fit_rows),
            'val': get_refit_rows(table, 'val', stride, context, np.array([], dtype = np.int64))}
    true = {k: table['controller_class'].astype(str).to_numpy()[r] for k, r in rows.items()}
    person = table['subject'].astype(str).to_numpy()[rows['val']]
    tcn = {k: encode_layer(layer, signals, starts[r], device, rhythm[r])['tcn_mu'] for k, r in rows.items()}
    novelty_columns = np.arange(aw.N_FEATURES)[GROUPS['novelty scores']]

    def fit_and_score(x: dict[str, npt.NDArray], label: str, window: int | None) -> dict:
        trees = HistGradientBoostingClassifier(**CLASSIFIER, random_state = seed).fit(x['train'], true['train'])
        proba = pd.DataFrame(trees.predict_proba(x['val']), columns = trees.classes_)[list(aw.REGIMES)].to_numpy()
        return {'arm': label, 'window_s': np.nan if window is None else window / d13.RATE_HZ, 'n_train': len(rows['train']),
                'n_val': len(rows['val']), **score_refit(proba, true['val'], person)}

    out, x = [], {}
    for label, carried in ((d13.DEPLOYED, False), (d13.CARRIED, True)):
        fit_rows = sets.fit_rows[context[sets.fit_rows]] if carried else sets.fit_rows
        encoded = {k: d13.encode_lengths(layer.detector, signals, starts[r], d13.WINDOWS, device, carried)
                   for k, r in (('fit', fit_rows), *rows.items())}
        for window in sorted(d13.WINDOWS, reverse = True):
            fit = aw.fit_novelty(encoded['fit'][window]['mu'], encoded['fit'][window]['logvar'])
            x = {k: aw.get_features(tcn[k], aw.score_novelty(fit, encoded[k][window]['mu'], encoded[k][window]['logvar']),
                                    rhythm[rows[k]]) for k in rows}                          # (N, 41) each
            out.append(fit_and_score(x, label, window))
    out.append(fit_and_score({k: np.delete(v, novelty_columns, axis = 1) for k, v in x.items()}, NO_NOVELTY, None))
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------- the lab exo: stage lags without labels

def get_rises(values: npt.NDArray, cutoff: float, quiet: int) -> npt.NDArray[np.int64]:
    """Indices where ``values`` reach ``cutoff`` after at least ``quiet`` values below it. (T,) -> (events,)."""
    above = np.nan_to_num(values, nan = -np.inf) >= cutoff
    calm = np.lib.stride_tricks.sliding_window_view(np.r_[np.ones(quiet, bool), above], quiet)[:len(above)]
    return np.flatnonzero(above & ~calm.any(axis = 1))


def run_lab(layers: dict[int, Layer], thresholds: dict[int, float], path: Path, stand_s: list[float],
            walk_s: list[float] | None, device: torch.device) -> pd.DataFrame:
    """One lab-exo recording through each seed's layer: per rise of the unsmoothed u through a deployed cutoff, the
    delay of the median-smoothed u (NaN: it never followed within 2 s) and for how long the Mahalanobis score had
    already been above ``thresholds[seed]`` without a break (0: it was not above when u rose)."""
    records, n_dropped = exo_log.read_log(path)
    inputs = nf.calibrate(records, stand_s, path.stem, n_dropped, None, walk_s)
    signals, ends, rhythm = ar.get_inputs(inputs.x, np.ones(len(inputs.x), bool))        # (N, 16), (T,), (T, 7)
    usable = np.isfinite(np.lib.stride_tricks.sliding_window_view(signals, WINDOW, axis = 0)[ends - (WINDOW - 1)]).all(axis = (1, 2))
    if not usable.all():
        raise ValueError(f'{path.name}: {int((~usable).sum())} windows hold non-finite samples; the stages need them consecutive')
    quiet, span = LEAD + 1, d13.SPAN
    out = []
    for seed, layer in layers.items():
        encoded = encode_layer(layer, signals, ends - (WINDOW - 1), device, rhythm)
        stages = {k: v[0] for k, v in get_stages(layer.bundle, encoded, (1, len(ends)), held = False).items()}   # (T - LEAD,)
        t_s = inputs.t_s[ends[LEAD:]]
        alarm = np.nan_to_num(stages[MAHALANOBIS], nan = -np.inf) > thresholds[seed]
        for decision, i in DECISIONS:
            cutoff = layer.bundle.cutoffs[i]
            for k in get_rises(stages[U_RAW], cutoff, quiet):
                follows = np.flatnonzero(np.nan_to_num(stages[U_MEDIAN][k:k + span + 1], nan = -np.inf) >= cutoff)
                newest_first = alarm[k::-1]                                                 # this window, then back in time
                above_for = len(newest_first) if newest_first.all() else int(np.argmin(newest_first))
                out.append({'seed': seed, 'recording': path.name, 'decision': decision, 't_s': float(t_s[k]),
                            'median_delay_s': follows[0] * STEP_S if len(follows) else np.nan,
                            'mahalanobis_above_for_s': above_for * STEP_S})
    return pd.DataFrame(out, columns = ['seed', 'recording', 'decision', 't_s', 'median_delay_s', 'mahalanobis_above_for_s'])


# ----------------------------------------------------------------------------- run

def main(argv: list[str] | None = None, sizes: d13.Sizes = d13.Sizes()) -> None:
    parser = argparse.ArgumentParser(description = __doc__.split('\n')[0])
    parser.add_argument('--seeds', type = int, nargs = '+', default = [0], help = 'awareness bundles (the deployed candidates: 0 1 2)')
    parser.add_argument('--data-dir', type = Path, default = d13.DATA)
    parser.add_argument('--repo', type = Path, default = REPO, help = "the root the bundles' run paths are relative to")
    parser.add_argument('--bundles', type = Path, default = BUNDLES)
    parser.add_argument('--out', type = Path, default = d13.RESULTS)
    parser.add_argument('--device', default = None)
    parser.add_argument('--skip-refit', action = 'store_true', help = 'part D only')
    parser.add_argument('--lab', type = Path, help = 'a lab-exo .bin or .csv recording for the label-free lag check')
    parser.add_argument('--lab-stand', type = float, nargs = 2, metavar = ('A', 'B'), help = 'its still bout (s), for the calibration')
    parser.add_argument('--lab-walk', type = float, nargs = 2, metavar = ('A', 'B'), help = 'a walking bout (s), validation only')
    a = parser.parse_args(argv)
    if a.lab and not a.lab_stand:
        parser.error('--lab needs --lab-stand')
    t0 = time.time()
    device = d13.resolve_device(a.device)
    table = pd.read_parquet(a.data_dir / d13.TABLE, columns = ['start', 'rec', 'end', 'subject', 'task', 'in_task', 'controller_class',
                                                                'split', *aw.RHYTHM])
    signals = np.load(a.data_dir / 'signals.npy', mmap_mode = 'r')                          # (n_samples, 16) raw units
    context = d13.get_context(table)
    layers, onsets, refits, by_time, summaries = {}, [], [], [], []
    for seed in a.seeds:
        layers[seed] = layer = load_layer(a.repo, a.bundles, seed, device)
        run = a.repo / layer.bundle.meta['detector_run']
        if run.name != d13.DETECTOR.format(seed = seed):
            raise ValueError(f'bundle {seed} names {run.name}; parts A to C read {d13.DETECTOR.format(seed = seed)}')
        sets, _ = d13.get_sample_sets(seed, run, table, signals, sizes, context)
        onset, summary = run_stages(layer, table, signals, sets, device)
        onsets.append(onset.assign(seed = seed))
        by_time.append(run_by_time(layer, table, signals, device).assign(seed = seed))
        if not a.skip_refit:
            refits.append(run_refit(seed, layer, table, signals, sets, context, sizes.refit_stride, device).assign(seed = seed))
        summaries.append({'seed': seed, 'n_transitions': {k: t.labels['controller_class'].value_counts().to_dict()
                                                          for k, t in sets.transitions.items()}, **summary})
        print(f'seed {seed} ({time.time() - t0:.0f} s): {json.dumps(summaries[-1], indent = 2, default = str)}')
    a.out.mkdir(parents = True, exist_ok = True)
    onset = pd.concat(onsets, ignore_index = True)
    frames = {'layer_onset': onset, 'dangerous_by_time': pd.concat(by_time, ignore_index = True),
              'layer_latency': pd.concat([d13.get_latency_table(g).assign(seed = seed) for seed, g in onset.groupby('seed')],
                                         ignore_index = True)}
    if refits:
        frames['refit'] = pd.concat(refits, ignore_index = True)
    if a.lab:
        thresholds = {s['seed']: s['thresholds'][MAHALANOBIS] for s in summaries}
        frames['lab_lags'] = run_lab(layers, thresholds, a.lab, list(a.lab_stand), a.lab_walk and list(a.lab_walk), device)
    for name, frame in frames.items():
        frame.insert(0, 'seed', frame.pop('seed'))
        frame.to_csv(a.out / f'd13_{name}.csv', index = False, float_format = '%.6g')
    meta = json.loads((a.data_dir / 'meta.json').read_text()) if (a.data_dir / 'meta.json').exists() else {}
    (a.out / 'd13_layer_summary.json').write_text(json.dumps(
        {'git_sha': d13.get_git_sha(), 'data_version': meta.get('data_version'), 'device': str(device), 'torch': torch.__version__,
         'span_false_alarm_pct': d13.SPAN_FALSE_ALARM_PCT, 'false_alarm_pcts': d13.FALSE_ALARM_PCTS,
         'refit_stride': None if a.skip_refit else sizes.refit_stride, 'classifier': CLASSIFIER, 'lab': str(a.lab) if a.lab else None,
         'seeds': summaries}, indent = 2, default = str))
    print(f'wrote {", ".join(f"d13_{name}.csv" for name in frames)} and d13_layer_summary.json to {a.out} in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()

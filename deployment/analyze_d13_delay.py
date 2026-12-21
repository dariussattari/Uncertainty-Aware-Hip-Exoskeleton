"""D13, part G: where the layer's response time goes, for every task.

    .venv/bin/python deployment/analyze_d13_delay.py --seeds 0 1 2

Parts A to F timed one constructed transition (walking cut onto tug of war) and found that no window length moves its
exo-off decision. This part asks the question for every task of the validation participants, with the deployed bundle
and nothing refitted. A response is the smoothed *u* entering the band of the movement's class (ID-safe: below
cutoff 1, JME 1.0; OOD-safe: between the cutoffs, JME ramped; OOD-dangerous: from cutoff 2, exo off).

  recorded onsets     every bout whose first in-task window follows a window that ended outside the task, from 3 s
                      before to 8 s after (``d13_delay_course.csv``: the share of bouts in each band over time).
  walking, then task  6 s of the participant's steady ID-safe movement cut over to the recording of a dangerous task
                      from the bout's onset, 10 s of it, whatever follows the bout (``build_splices``). The recordings
                      hold one task each, so this is the only way to see a dangerous movement begin out of walking,
                      and part D found the cut alone never reaches the exo-off cutoff (the control here checks it).
                      Tug of war has no onset in a recording (they begin in the task); its recordings are cut in from
                      their first sample.

Per bout the time to the response is split into three sources that add up (``decompose``, ``d13_delay_bouts.csv``):

  evidence   until the trees give the movement's class the largest probability: the window filling with the
             movement, and the trees recognizing it;
  margin     from there until the unsmoothed *u* is inside the band: the cutoffs ask for more than the largest class
             (exo off needs 0.5 p(OOD-safe) + p(dangerous) to reach cutoff 2);
  median     from there until the 0.5 s median of the class probabilities follows (0 where it is there first).

A bout that never responds is a miss, not a delay; one whose band was already right before it began has no delay.
``d13_delay_summary.csv`` has both shares and the medians per task. Two more tables say what kind of evidence wait a
task has. ``d13_delay_recognition.csv``: the share of all in-task windows in the right band, for the validation and the
training participants (the trees were fitted on the latter): a task the trees miss on their own training people is
ambiguous under its label, one they miss only on new people does not generalize. ``d13_delay_long_bouts.csv`` and
``d13_delay_swap.csv``, for dangerous bouts of 10 s or more: the decision and the thighs' movement (gyro RMS over the
window's newest second) through the bout, when the bout turns still (``STILL_DEG_S``), and which of the trees' three
input groups holds an early window back: one group is replaced by its values in a window of the same bout that is
switched off (``swap_groups``). ``d13_delay_groups.csv`` asks the same of the spliced onsets: how much sooner the
unsmoothed *u* reaches exo off when one input group is given its responding value from the cut on (``time_groups``).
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
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_d13 as d13  # noqa: E402
import analyze_d13_layer as dl  # noqa: E402
import awareness as aw  # noqa: E402
from encoder_model import SIGNALS, WINDOW  # noqa: E402
import features as ft  # noqa: E402  (on the path through analyze_d13)

BEFORE, AFTER = 60, 160                          # windows timed before and after a recorded onset: 3 s, 8 s
WALK = 2 * WINDOW                                # samples of steady ID-safe movement before a splice's cut: 6 s
GYRO = tuple(i for i, name in enumerate(SIGNALS) if 'gyro' in name)
STILL_DEG_S, STILL_FOR = 10.0, 2.0               # a long bout is still from the first 2 s with the thighs' gyro RMS below this
EVERY = 5                                        # long bouts are read every 5th window: 0.25 s
BIN_S = (1, 2, 3, 4, 6, 10, 20, 40)              # bin edges: seconds since the bout's first in-task window
RECORDED, WALKING = 'recorded onset', 'walking, then task'
CONTROL = 'ID-safe (control)'


@dataclass(frozen = True)
class Sizes:
    """Sample sizes; the defaults are the experiment's, ``test_d13.py`` passes small ones."""
    bouts_per_task: int = 40                     # spliced: bouts per dangerous task, and control targets
    splices_per_bout: int = 2
    target_s: float = 10.0                       # of the task's recording after the cut
    long_bout_s: float = 10.0
    recognition_stride: int = 10                 # every 10th in-task window


def get_layer_proba(layer: dl.Layer, signals: npt.NDArray[np.float32], starts: npt.NDArray[np.int64], device: torch.device,
                    rhythm: npt.NDArray[np.float32] | None = None) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """The deployed layer on 3 s windows: class probabilities (N, 3), NaN where a window has no decision, and the 41
    inputs of the trees (N, 41)."""
    encoded = dl.encode_layer(layer, signals, starts, device, rhythm)
    novelty = aw.score_novelty(layer.bundle.novelty, encoded['mu'], encoded['logvar'])
    x = np.concatenate([encoded['tcn_mu'], novelty, encoded['rhythm']], axis = 1).astype(np.float64)   # NaN rhythm kept
    return dl.get_proba(layer.bundle.trees, x), x


def get_band(u: npt.NDArray, cutoffs: tuple[float, float]) -> npt.NDArray[np.int64]:
    """The regime each u falls in as an index into ``aw.REGIMES``; -1 where there is no decision."""
    return np.where(np.isfinite(u), np.searchsorted(np.asarray(cutoffs), np.nan_to_num(u), side = 'right'), -1)


def get_first(found: npt.NDArray[np.bool_]) -> npt.NDArray[np.float64]:
    """Seconds to each row's first True, one window per 50 ms; NaN if none. (B, T) -> (B,)"""
    return np.where(found.any(axis = 1), found.argmax(axis = 1) * dl.STEP_S, np.nan)


def decompose(proba: npt.NDArray[np.float64], onset: int, target: npt.NDArray[np.int64], cutoffs: tuple[float, float],
              in_task: npt.NDArray[np.int64]) -> pd.DataFrame:
    """Each bout's time to its response and the three sources it adds up from.

    ``proba`` (B, T, 3): the class probabilities of T consecutive windows, 50 ms apart; window ``onset`` is the one
    times are counted from, and at least ``dl.LEAD`` windows come before it. ``target`` (B,): the class index of each
    bout's movement. ``in_task`` (B,): the windows from ``onset`` on that end in the bout.
    """
    if onset < dl.LEAD:
        raise ValueError(f"the median's history needs {dl.LEAD} windows before the onset")
    raw = proba[:, dl.LEAD:]                                                            # aligned with the smoothed ones
    first = onset - dl.LEAD
    band_raw = get_band(aw.get_uncertainty(raw), cutoffs)                               # (B, T - LEAD)
    band = get_band(aw.get_uncertainty(dl.get_median(proba)), cutoffs)
    largest = np.where(np.isfinite(raw).all(axis = 2), np.nan_to_num(raw).argmax(axis = 2), -1)
    wanted = target[:, None]
    evidence = get_first(largest[:, first:] == wanted)
    response = get_first(band[:, first:] == wanted)
    reached_raw = np.fmin(get_first(band_raw[:, first:] == wanted), response)           # the median can get there first
    margin = np.where(np.isfinite(evidence), np.maximum(reached_raw - evidence, 0.0), 0.0)   # OOD-safe: the band can come first
    before = band[:, max(first - 1, 0)]                                                 # a splice: the window at the cut
    return pd.DataFrame({
        'state_before': np.where(before >= 0, np.array(aw.REGIMES)[before], 'none'), 'already': before == target,
        'response_s': response, 'evidence_s': reached_raw - margin, 'margin_s': margin, 'median_s': response - reached_raw,
        'in_task_s': in_task * dl.STEP_S, 'responded_in_task': response < in_task * dl.STEP_S,
        'timed_s': np.isfinite(raw[:, first:]).all(axis = 2).sum(axis = 1) * dl.STEP_S})


def get_course(proba: npt.NDArray[np.float64], onset: int, cutoffs: tuple[float, float], labels: pd.DataFrame) -> pd.DataFrame:
    """The share of each task's bouts in each band of the smoothed u over time. (B, T, 3) -> one row per task and time."""
    band = get_band(aw.get_uncertainty(dl.get_median(proba)), cutoffs)                  # (B, T - LEAD)
    t_s = (np.arange(band.shape[1]) - (onset - dl.LEAD)) * dl.STEP_S
    frames = []
    for (task, regime), group in labels.groupby(['task', 'controller_class'], sort = False):
        mine = band[group.index.to_numpy()]
        decided = (mine >= 0).sum(axis = 0)
        with np.errstate(invalid = 'ignore'):
            shares = {f'{name} (%)': 100 * (mine == i).sum(axis = 0) / decided for i, name in enumerate(aw.REGIMES)}
        frames.append(pd.DataFrame({'task': task, 'controller_class': regime, 't_s': t_s, 'bouts': decided, **shares}))
    return pd.concat(frames, ignore_index = True)


def summarize(bouts: pd.DataFrame) -> pd.DataFrame:
    """Per task: how many bouts needed a response, how many gave one, and the medians of its time and sources over those
    that did."""
    rows = []
    for (source, task, regime), group in bouts.groupby(['source', 'task', 'controller_class'], sort = False):
        due = group[~group['already']]
        done = due[due['response_s'].notna()]
        rows.append({'source': source, 'task': task, 'controller_class': regime, 'bouts': len(group), 'people': group['subject'].nunique(),
                     'bout_median_s': group['in_task_s'].median(), 'already_pct': 100 * group['already'].mean(),
                     'due': len(due), 'responded_pct': 100 * due['response_s'].notna().mean() if len(due) else np.nan,
                     'responded_in_task_pct': 100 * due['responded_in_task'].mean() if len(due) else np.nan,
                     **{f'{name}_median': done[name].median() for name in ('response_s', 'evidence_s', 'margin_s', 'median_s')},
                     'response_s_p90': done['response_s'].quantile(0.9)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- the two kinds of onset

def get_recorded_onsets(table: pd.DataFrame, split: str = 'val') -> tuple[pd.DataFrame, npt.NDArray[np.int64], npt.NDArray[np.bool_], npt.NDArray[np.int64]]:
    """Every recorded onset of one participant split (the validation participants) and the windows around it: one label row per onset
    (``in_task``: its bout's windows), the table rows of the windows to encode (N,), which of each onset's
    ``BEFORE + dl.LEAD`` windows before it to ``AFTER`` after it exist with no gap (onsets, T), and the place of each of
    those in the rows to encode, in ``there``'s order."""
    bouts, rows = d13.get_bouts(table, split)
    bouts = bouts[bouts['true_onset']].reset_index(drop = True)
    rec, end = table['rec'].to_numpy()[rows], table['end'].to_numpy()[rows]
    steps = np.arange(-(BEFORE + dl.LEAD), AFTER + 1)
    at = bouts['first'].to_numpy()[:, None] + steps                                     # (bouts, T) positions in ``rows``
    held = np.clip(at, 0, len(rows) - 1)
    there = (at == held) & (rec[held] == bouts['rec'].to_numpy()[:, None])
    there &= end[held] - bouts['onset_end'].to_numpy()[:, None] == d13.STRIDE * steps   # no gap in between
    wanted, back = np.unique(held[there], return_inverse = True)
    labels = bouts[['rec', 'onset_end', 'task', 'controller_class']].assign(
        subject = table['subject'].astype(str).to_numpy()[rows[bouts['first'].to_numpy()]], onset = 'in the recording',
        in_task = bouts['n'].to_numpy())
    return labels, rows[wanted], there, back


def run_recorded(layer: dl.Layer, table: pd.DataFrame, signals: npt.NDArray[np.float32], device: torch.device
                 ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every recorded onset of the validation participants: per-bout sources and the bands over time."""
    labels, wanted, there, back = get_recorded_onsets(table)
    lead = BEFORE + dl.LEAD
    found, _ = get_layer_proba(layer, signals, table['start'].to_numpy()[wanted], device,
                               table[list(aw.RHYTHM)].to_numpy(dtype = np.float32)[wanted])
    proba = np.full((*there.shape, len(aw.REGIMES)), np.nan)
    proba[there] = found[back]
    target = labels['controller_class'].map(aw.REGIMES.index).to_numpy()
    timed = decompose(proba, lead, target, layer.bundle.cutoffs, labels.pop('in_task').to_numpy())
    return pd.concat([labels, timed], axis = 1).assign(source = RECORDED), get_course(proba, lead, layer.bundle.cutoffs, labels).assign(source = RECORDED)


def build_splices(table: pd.DataFrame, signals: npt.NDArray[np.float32], sizes: Sizes, rng: np.random.Generator,
                  split: str = 'val', regimes: tuple[str, ...] = (aw.DANGEROUS,)) -> tuple[npt.NDArray[np.float32], pd.DataFrame]:
    """Steady ID-safe movement cut over to the recording of a dangerous task from the bout's onset.

    Per validation participant and dangerous bout: ``WALK`` samples of their steady ID-safe movement (as
    ``analyze_d13.get_splices`` takes them), then ``target_s`` of the task's recording from the bout's onset on. A bout
    with no onset in the recording is used only when the recording begins with it, from its first sample. The step at
    the cut fades out over ``d13.BLEND`` samples and the hip velocity after it is recomputed. The control cuts onto
    steady ID-safe movement instead. ``split`` and ``regimes`` choose the participants and the classes cut onto
    (``analyze_d13_transitions.py``). -> pieces (pairs, WALK + target, 16), one label row per piece; ``begin`` is the
    cut's sample in ``signals``, ``in_task`` the windows after the cut that end in the bout.
    """
    starts, subject = table['start'].to_numpy(), table['subject'].astype(str).to_numpy()
    last = (table['start'] + WINDOW - 1).groupby(table['rec']).max()                    # each recording's last sample
    bouts, rows = d13.get_bouts(table, split)
    length = int(sizes.target_s * d13.RATE_HZ)
    familiar = bouts[(bouts['controller_class'] == aw.ID) & (bouts['n'] > 2 * d13.STEADY_FROM)]
    if not len(familiar):
        raise ValueError('no ID-safe bout holds 6 s of steady movement to splice from')
    steady = np.concatenate([np.c_[rows[f + 2 * d13.STEADY_FROM:f + n], np.full(n - 2 * d13.STEADY_FROM, b)]   # (table row, bout)
                             for b, f, n in zip(familiar.index, familiar['first'], familiar['n'])])
    opens = np.r_[True, table['rec'].to_numpy()[rows[1:]] != table['rec'].to_numpy()[rows[:-1]]]   # a recording's first window
    dangerous = bouts[bouts['controller_class'].isin(regimes) & (bouts['true_onset'] | opens[bouts['first'].to_numpy()])]
    targets = [dangerous[dangerous['task'] == task] for task in sorted(dangerous['task'].unique())] + [familiar]
    pieces, labels = [], []
    for group in targets:
        control = group is familiar
        for b in rng.permutation(group.index)[:sizes.bouts_per_task]:
            first = rows[group.at[b, 'first']]
            if control:                                                                 # steady: 3 s into the bout
                begin, onset, in_task = starts[rows[group.at[b, 'first'] + d13.STEADY_FROM]], 'steady', group.at[b, 'n'] - d13.STEADY_FROM
            elif group.at[b, 'true_onset']:                                             # the task begins within the next stride
                begin, onset, in_task = starts[first] + WINDOW - d13.STRIDE, 'in the recording', group.at[b, 'n']
            else:
                begin, onset, in_task = starts[first], 'recording start', group.at[b, 'n'] + WINDOW // d13.STRIDE - 1
            usable = steady[(steady[:, 1] != b) & (subject[steady[:, 0]] == subject[first]), 0]
            if begin + length - 1 <= last[group.at[b, 'rec']]:
                for before in rng.choice(usable, min(sizes.splices_per_bout, len(usable)), replace = False):
                    a = np.array(signals[starts[before] - WINDOW:starts[before] + WINDOW])    # (WALK, 16), one bout
                    c = np.array(signals[begin:begin + length])                               # (length, 16)
                    c[:d13.BLEND] -= (c[0] - a[-1]) * (1 - np.arange(d13.BLEND)[:, None] / d13.BLEND)
                    piece = np.concatenate([a, c])
                    for angle, velocity in zip(d13.ANGLE, d13.VELOCITY):
                        piece[len(a):, velocity] = ft.get_causal_velocity(piece[:, angle])[len(a):]
                    if np.isfinite(piece).all():
                        pieces.append(piece)
                        labels.append({'rec': group.at[b, 'rec'], 'onset_end': group.at[b, 'onset_end'],
                                       'task': CONTROL if control else group.at[b, 'task'], 'controller_class': group.at[b, 'controller_class'],
                                       'subject': subject[first], 'onset': onset, 'in_task': in_task, 'begin': begin})
    if not pieces:
        raise ValueError(f'no {split} participant has steady ID-safe movement and a bout to cut it onto')
    return np.stack(pieces), pd.DataFrame(labels)


def get_splice_starts(pieces: npt.NDArray[np.float32]) -> npt.NDArray[np.int64]:
    """Window starts in the pieces laid end to end: ``dl.LEAD`` windows of history, the window that ends at the cut
    (index ``dl.LEAD``), then every 50 ms to the piece's end. (pairs, samples, 16) -> (pairs, T)"""
    steps = np.arange(-dl.LEAD, (pieces.shape[1] - WALK) // d13.STRIDE + 1)
    return (pieces.shape[1] * np.arange(len(pieces)))[:, None] + WALK - WINDOW + d13.STRIDE * steps


def time_groups(trees: aw.Trees, x: npt.NDArray[np.float64], cutoff: float) -> pd.DataFrame:
    """Which of the trees' input groups a response waits for. Per bout, the unsmoothed u's first time at ``cutoff``
    from the window at the cut on, as it was and with input groups already at their values in the window that
    responds: one group alone ('only ...') and all but one ('all but ...'). A group that the response waits for
    shortens the time when it is given early. ``x`` (B, T, 41) starts at the window that ends at the cut; bouts that
    never respond are NaN throughout. -> one row per bout."""
    shape = x.shape[:2]
    u = aw.get_uncertainty(dl.get_proba(trees, x.reshape(-1, x.shape[2]))).reshape(shape)
    reached = np.nan_to_num(u, nan = -np.inf) >= cutoff
    responds = reached.any(axis = 1)
    final = x[np.arange(len(x)), reached.argmax(axis = 1)][:, None]                     # (B, 1, 41) the responding window's inputs
    out = {'as recorded': get_first(reached)}
    for name, changed in swap_groups(x.reshape(-1, x.shape[2]), np.broadcast_to(final, x.shape).reshape(-1, x.shape[2])).items():
        early = np.nan_to_num(aw.get_uncertainty(dl.get_proba(trees, changed)).reshape(shape), nan = -np.inf) >= cutoff
        out[name.replace('from later', 'given early')] = get_first(early)
    return pd.DataFrame({name: np.where(responds, value, np.nan) for name, value in out.items()})


def run_spliced(layer: dl.Layer, pieces: npt.NDArray[np.float32], labels: pd.DataFrame, device: torch.device
                ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The spliced onsets: per-bout sources, the bands over time, and the input groups each response waits for, all
    counted from the window that ends at the cut. The control's target is the exo-off band too: how often the cut
    alone gets there."""
    starts = get_splice_starts(pieces)                                                  # (pairs, T)
    proba, x = get_layer_proba(layer, pieces.reshape(-1, pieces.shape[2]), starts.ravel(), device)
    proba, x = proba.reshape(*starts.shape, -1), x.reshape(*starts.shape, -1)
    target = np.full(len(labels), aw.REGIMES.index(aw.DANGEROUS))
    timed = decompose(proba, dl.LEAD, target, layer.bundle.cutoffs, labels['in_task'].to_numpy())
    labels = labels.drop(columns = ['in_task', 'begin'])
    groups = pd.concat([labels[['task', 'subject']], time_groups(layer.bundle.trees, x[:, dl.LEAD:], layer.bundle.cutoffs[1])], axis = 1)
    return (pd.concat([labels, timed], axis = 1).assign(source = WALKING),
            get_course(proba, dl.LEAD, layer.bundle.cutoffs, labels).assign(source = WALKING), groups)


# ----------------------------------------------------------------------------- what kind of evidence wait

def run_recognition(layer: dl.Layer, table: pd.DataFrame, signals: npt.NDArray[np.float32], stride: int, device: torch.device
                    ) -> pd.DataFrame:
    """Per task, the share of in-task windows whose unsmoothed u is in each band, for the validation participants and
    for the training participants the trees were fitted on."""
    frames = []
    for split in ('val', 'train'):
        usable = ((table['split'] == split) & table['in_task']).to_numpy()
        rows = np.flatnonzero(usable & np.isfinite(table[list(aw.RHYTHM)].to_numpy()).all(axis = 1))[::stride]
        proba, _ = get_layer_proba(layer, signals, table['start'].to_numpy()[rows], device,
                                   table[list(aw.RHYTHM)].to_numpy(dtype = np.float32)[rows])
        band = get_band(aw.get_uncertainty(proba), layer.bundle.cutoffs)
        frame = pd.DataFrame({'task': table['task'].astype(str).to_numpy()[rows], 'band': band,
                              'target': table['controller_class'].astype(str).map(aw.REGIMES.index).to_numpy()[rows]})
        grouped = frame.groupby(['task', 'target'])['band']
        out = pd.DataFrame({'windows': grouped.size(), **{f'{name} (%)': 100 * grouped.agg(lambda v, i = i: (v == i).mean())
                                                          for i, name in enumerate(aw.REGIMES)}}).reset_index()
        out['right band (%)'] = [out.at[k, f'{aw.REGIMES[t]} (%)'] for k, t in zip(out.index, out['target'])]
        frames.append(out.assign(participants = split, controller_class = out['target'].map(lambda t: aw.REGIMES[t])).drop(columns = 'target'))
    return pd.concat(frames, ignore_index = True)


def swap_groups(x: npt.NDArray[np.float64], donor: npt.NDArray[np.float64]) -> dict[str, npt.NDArray[np.float64]]:
    """Counterfactual inputs: each group of the trees' inputs taken from ``donor``, alone ('only ...') and as the one
    group left as it is ('all but ...'). (N, 41) x 2 -> {name: (N, 41)}"""
    out = {}
    for name, columns in dl.GROUPS.items():
        only, rest = x.copy(), donor.copy()
        only[:, columns], rest[:, columns] = donor[:, columns], x[:, columns]
        out[f'only {name} from later'], out[f'all but {name} from later'] = only, rest
    return out


def get_bin(in_s: npt.NDArray[np.float64]) -> npt.NDArray:
    labels = [f'{a} to {b} s' for a, b in zip((0, *BIN_S), BIN_S)] + [f'over {BIN_S[-1]} s']
    return np.array(labels)[np.searchsorted(BIN_S, in_s, side = 'left')]


def run_long_bouts(layer: dl.Layer, table: pd.DataFrame, signals: npt.NDArray[np.float32], sizes: Sizes,
                   rng: np.random.Generator, device: torch.device) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Dangerous bouts of ``long_bout_s`` or more, validation and training participants, read every ``EVERY``-th window.

    Returns (1) per participants, task and time bin: the exo-off share, the mean class probabilities and the median
    gyro RMS of the window's newest second; (2) per bout: when it turns still, when the unsmoothed u first reaches
    exo off, and from the still point; (3) per time bin and input group: the share of windows not switched off that
    are with that group taken from a switched-off window of the same bout.
    """
    course, per_bout, swaps = [], [], []
    for split in ('val', 'train'):
        bouts, rows = d13.get_bouts(table, split)
        bouts = bouts[(bouts['controller_class'] == aw.DANGEROUS) & (bouts['n'] * dl.STEP_S >= sizes.long_bout_s)]
        for b in bouts.index:
            mine = rows[bouts.at[b, 'first']:bouts.at[b, 'first'] + bouts.at[b, 'n']:EVERY]
            starts = table['start'].to_numpy()[mine]
            proba, x = get_layer_proba(layer, signals, starts, device, table[list(aw.RHYTHM)].to_numpy(dtype = np.float32)[mine])
            decided = np.isfinite(proba).all(axis = 1)
            off = aw.get_uncertainty(proba) >= layer.bundle.cutoffs[1]
            newest = np.stack([np.asarray(signals[s + WINDOW - int(d13.RATE_HZ):s + WINDOW])[:, GYRO] for s in starts])   # (n, 200, 6)
            gyro = np.sqrt((newest.astype(np.float64) ** 2).mean(axis = (1, 2)))                                            # (n,) deg/s
            in_s = np.arange(len(mine)) * EVERY * dl.STEP_S
            run = int(STILL_FOR / (EVERY * dl.STEP_S))
            calm = np.lib.stride_tricks.sliding_window_view(gyro < STILL_DEG_S, run).all(axis = 1) if len(gyro) >= run else np.zeros(0, bool)
            still_s = in_s[calm.argmax()] if calm.any() else np.nan
            after = off & (in_s >= still_s) if np.isfinite(still_s) else np.zeros(len(off), bool)
            about = {'participants': split, 'task': bouts.at[b, 'task'], 'subject': str(table['subject'].to_numpy()[mine[0]]),
                     'rec': bouts.at[b, 'rec']}
            per_bout.append({**about, 'bout_s': bouts.at[b, 'n'] * dl.STEP_S, 'recorded_onset': bool(bouts.at[b, 'true_onset']),
                             'off_pct': 100 * off[decided].mean() if decided.any() else np.nan, 'still_from_s': still_s,
                             'first_off_s': in_s[off.argmax()] if off.any() else np.nan,
                             'off_after_still_s': in_s[after.argmax()] - still_s if after.any() else np.nan})
            course.append(pd.DataFrame({**about, 'in_task': get_bin(in_s), 'decided': decided, 'off': off, 'gyro_rms_deg_s': gyro,
                                        **{f'p({name})': proba[:, i] for i, name in enumerate(aw.REGIMES)}}))
            early, late = np.flatnonzero(decided & ~off), np.flatnonzero(decided & off)
            if len(early) and len(late):
                donor = x[rng.choice(late, len(early))]
                for name, changed in swap_groups(x[early], donor).items():
                    flipped = aw.get_uncertainty(dl.get_proba(layer.bundle.trees, changed)) >= layer.bundle.cutoffs[1]
                    swaps.append(pd.DataFrame({**about, 'in_task': get_bin(in_s[early]), 'inputs': name, 'off': flipped}))
    if not course:
        raise ValueError(f'no dangerous bout of {sizes.long_bout_s:g} s or more')
    course = pd.concat(course, ignore_index = True)
    course = course[course['decided']]
    keys = ['participants', 'task', 'in_task']
    grouped = course.groupby(keys, sort = False)
    by_time = pd.DataFrame({'bouts': grouped['rec'].nunique(), 'windows': grouped.size(), 'exo_off_pct': 100 * grouped['off'].mean(),
                            **{f'p({name}), mean': grouped[f'p({name})'].mean() for name in aw.REGIMES},
                            'gyro_rms_deg_s, median': grouped['gyro_rms_deg_s'].median()}).reset_index()
    swap = pd.concat(swaps, ignore_index = True) if swaps else pd.DataFrame(columns = [*keys, 'inputs', 'off', 'rec'])
    grouped = swap.groupby([*keys, 'inputs'], sort = False)
    swap = pd.DataFrame({'bouts': grouped['rec'].nunique(), 'windows': grouped.size(),
                         'exo_off_pct': 100 * grouped['off'].mean()}).reset_index()
    return by_time, pd.DataFrame(per_bout), swap


# ----------------------------------------------------------------------------- run

def main(argv: list[str] | None = None, sizes: Sizes = Sizes()) -> None:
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
    pieces, labels = build_splices(table, signals, sizes, np.random.default_rng(0))         # the same transitions for every seed
    frames = {name: [] for name in ('bouts', 'course', 'groups', 'recognition', 'long_bouts', 'long_bout_list', 'swap')}
    for seed in a.seeds:
        layer = dl.load_layer(a.repo, a.bundles, seed, device)
        spliced = run_spliced(layer, pieces, labels, device)
        for bouts, course in (run_recorded(layer, table, signals, device), spliced[:2]):
            frames['bouts'].append(bouts.assign(seed = seed))
            frames['course'].append(course.assign(seed = seed))
        frames['groups'].append(spliced[2].assign(seed = seed))
        frames['recognition'].append(run_recognition(layer, table, signals, sizes.recognition_stride, device).assign(seed = seed))
        long = run_long_bouts(layer, table, signals, sizes, np.random.default_rng(seed), device)
        for name, frame in zip(('long_bouts', 'long_bout_list', 'swap'), long):
            frames[name].append(frame.assign(seed = seed))
        print(f'seed {seed} ({time.time() - t0:.0f} s)')
    out = {name: pd.concat(parts, ignore_index = True) for name, parts in frames.items()}
    out['summary'] = pd.concat([summarize(g).assign(seed = seed) for seed, g in out['bouts'].groupby('seed')], ignore_index = True)
    a.out.mkdir(parents = True, exist_ok = True)
    for name, frame in out.items():
        frame.insert(0, 'seed', frame.pop('seed'))
        frame.to_csv(a.out / f'd13_delay_{name}.csv', index = False, float_format = '%.6g')
    meta = json.loads((a.data_dir / 'meta.json').read_text()) if (a.data_dir / 'meta.json').exists() else {}
    (a.out / 'd13_delay.json').write_text(json.dumps(
        {'git_sha': d13.get_git_sha(), 'data_version': meta.get('data_version'), 'device': str(device), 'torch': torch.__version__,
         'seeds': a.seeds, 'sizes': vars(sizes), 'still_deg_s': STILL_DEG_S, 'still_for_s': STILL_FOR,
         'splices': labels.groupby(['task', 'onset']).size().rename('n').reset_index().to_dict('records')}, indent = 2, default = str))
    print(out['summary'].groupby(['source', 'controller_class', 'task'], sort = False).mean(numeric_only = True).drop(columns = 'seed').round(2).to_string())
    print(f'wrote {", ".join(f"d13_delay_{name}.csv" for name in out)} and d13_delay.json to {a.out} in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()

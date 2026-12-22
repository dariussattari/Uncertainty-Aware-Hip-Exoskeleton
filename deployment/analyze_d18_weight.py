"""D18: the weight of the transition windows in the full-size trees, cross-validated over 18 participants.

    .venv/bin/python deployment/analyze_d18_weight.py --seeds 0 1 2

D16's bundle (every training window, transitions 4% of them, 105 inputs) was fast on ball toss for one test participant
of four; D15's trees (every 10th window, transitions about 30%) were fast for all four validation participants. Here
the trees are fitted at full size with the transition windows weighted ``WEIGHTS`` times, and every one of the 18
training and validation participants is scored by trees that never saw them: ``FOLDS`` folds of three participants.
The test participants are not read.

Per seed and weight, out of fold: steady windows (each participant's two cutoffs chosen on the other 17 participants'
out-of-fold smoothed u), steady ID-safe movement cut onto dangerous and OOD-safe bouts with the control, and the onsets
inside the recordings. The encoders and the novelty fit are the deployed ones: for the 14 training participants only
the trees are held out, for the 4 validation participants everything is.

``d18_steady.csv`` (per participant), ``d18_tasks.csv`` (per task: the share of steady windows in each band),
``d18_bouts.csv``, ``d18_summary.csv``, ``d18_recorded.csv``, ``d18.json``.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_d13 as d13  # noqa: E402
import analyze_d13_delay as dd  # noqa: E402
import analyze_d13_layer as dl  # noqa: E402
import analyze_d13_tcn as dt  # noqa: E402
import analyze_d13_transitions as dh  # noqa: E402
import analyze_d15_onset as d15  # noqa: E402
from analyze_d17_labels import time_cuts  # noqa: E402
import awareness as aw  # noqa: E402
from encoder_model import WINDOW  # noqa: E402
import export_awareness as ea  # noqa: E402  (also puts the notebook's helpers on the path)
from export_awareness_recent import encode_inputs  # noqa: E402
import _regime_classifier as rc  # noqa: E402

SPLITS = ('train', 'val')
WEIGHTS = (1.0, 5.0, 20.0)                       # of a transition window against a steady one: 4%, 17%, 45% of the weight
FOLDS = 6                                        # of three participants
FIT_CUTS = {'train': dh.TRAIN, 'val': dd.Sizes(bouts_per_task = 17, splices_per_bout = 1, target_s = 3.0)}   # about 4 per person and task
SCORED = {'train': dd.Sizes(bouts_per_task = 140, splices_per_bout = 1), 'val': dd.Sizes()}                    # about 10 per person and task
SCORED_SAFE = {'train': dd.Sizes(bouts_per_task = 30, splices_per_bout = 1), 'val': dh.SAFE}
CUTOFF_STRIDE = 5                                # the cutoffs are chosen on every 5th out-of-fold window


def get_folds(subjects: list[str], rng: np.random.Generator) -> dict[str, int]:
    """Participant -> fold, ``FOLDS`` folds of equal size."""
    order = rng.permutation(sorted(subjects))
    return {who: i % FOLDS for i, who in enumerate(order)}


def build_scored(table: pd.DataFrame, signals: npt.NDArray[np.float32], split: str) -> tuple[npt.NDArray[np.float32], pd.DataFrame]:
    """Steady ID-safe movement cut onto dangerous bouts (with the control) and onto OOD-safe bouts, one split."""
    dangerous = dd.build_splices(table, signals, SCORED[split], np.random.default_rng(0), split)
    safe = dd.build_splices(table, signals, SCORED_SAFE[split], np.random.default_rng(1), split, regimes = (aw.SAFE,))
    kept = (safe[1]['task'] != dd.CONTROL).to_numpy()
    return np.concatenate([dangerous[0], safe[0][kept]]), pd.concat([dangerous[1], safe[1][kept]], ignore_index = True)


def fit_weighted(x: npt.NDArray[np.float64], y: npt.NDArray, weight: npt.NDArray[np.float64], seed: int) -> HistGradientBoostingClassifier:
    if not np.isfinite(x).all():
        raise FloatingPointError('non-finite classifier inputs')
    return HistGradientBoostingClassifier(**ea.CLASSIFIER, random_state = seed).fit(x, y, sample_weight = weight)


def score_people(u: npt.NDArray[np.float64], true: npt.NDArray, person: npt.NDArray, task: npt.NDArray
                 ) -> tuple[dict[str, tuple[float, float]], pd.DataFrame, pd.DataFrame]:
    """Each participant's cutoffs from the others' out-of-fold smoothed u, their metrics with them, and per task the
    share of windows in each band. (N,) x 4"""
    thin = np.arange(len(u)) % CUTOFF_STRIDE == 0
    cutoffs = dt.get_person_cutoffs(u[thin], true[thin], person[thin])
    band = np.full(len(u), -1)
    people = []
    for who, cut in cutoffs.items():
        mine = person == who
        band[mine] = dd.get_band(u[mine], cut)
        people.append({'subject': who, 'cutoff 1': cut[0], 'cutoff 2': cut[1], 'n': int(mine.sum()),
                       **rc.get_regime_metrics(true[mine], np.array(aw.REGIMES)[band[mine]])})
    shares = pd.crosstab(pd.Series(task, name = 'task'), pd.Series(np.array(aw.REGIMES)[band], name = 'band'), normalize = 'index')
    tasks = (100 * shares.reindex(columns = list(aw.REGIMES), fill_value = 0.0)).reset_index().assign(
        n = pd.Series(task).value_counts().reindex(shares.index).to_numpy())
    return cutoffs, pd.DataFrame(people), tasks


def get_inside(table: pd.DataFrame, labels: pd.DataFrame, steps: npt.NDArray[np.int64]) -> npt.NDArray[np.bool_]:
    """``dh.get_transition_windows``'s mask of the windows it returns, flattened: (pairs * K,)"""
    row_start = labels['begin'].to_numpy()[:, None] + d13.STRIDE * steps - WINDOW
    in_task = pd.Series(table['in_task'].to_numpy(bool), index = table['start'].to_numpy())
    return in_task.reindex(row_start.ravel()).fillna(False).to_numpy(bool)


def run_seed(seed: int, layer: dl.Layer, tables: dict[str, pd.DataFrame], signals: npt.NDArray[np.float32], device: torch.device,
             fit_cuts: dict[str, tuple], scored: dict[str, tuple], recorded: dict[str, tuple]) -> dict[str, pd.DataFrame]:
    """One seed: every weight's out-of-fold steady scores and times."""
    table = tables['raw_3s_spectral']
    rows = {s: rc.get_split_rows(tables['raw_3s'], s) for s in ea.SPLITS}
    kept = {s: table.loc[(table['split'] == s) & table['in_task'], ['rec', 'end', 'start']] for s in ea.SPLITS}
    for s in SPLITS:                                                                        # the two tables hold the same windows
        np.testing.assert_array_equal(kept[s][['rec', 'end']].to_numpy(), rows[s][['rec', 'end']].to_numpy())
    novelty_fit, steady, in_sample, _ = ea.get_split_features(seed, tables, rows)
    np.testing.assert_array_equal(novelty_fit.maha_chol, layer.bundle.novelty.maha_chol, err_msg = 'not the deployed novelty fit')
    pool = pd.concat([rows[s] for s in SPLITS], ignore_index = True)
    x = np.concatenate([np.concatenate([steady[s], d15.get_recent(signals, kept[s]['start'].to_numpy())], axis = 1) for s in SPLITS])   # (N, 105)
    true, person, task = (pool[c].astype(str).to_numpy() for c in ('controller_class', 'subject', 'task'))
    usable = ~np.concatenate([in_sample, np.zeros(len(rows['val']), dtype = bool)])         # not the novelty fit's own windows
    folds = get_folds(list(np.unique(person)), np.random.default_rng(0))
    fold = pd.Series(person).map(folds).to_numpy()

    # transition windows to fit on, the scored cuts and the recorded onsets, encoded once
    moved_x, moved_y, moved_fold = [], [], []
    for s in SPLITS:
        pieces, labels = fit_cuts[s]
        steps = np.arange(1, WINDOW // d13.STRIDE, dh.EVERY)
        starts, regime = dh.get_transition_windows(table, pieces, labels, dh.EVERY)
        owner = np.repeat(labels['subject'].map(folds).to_numpy(), len(steps))[get_inside(table, labels, steps)]
        found = encode_inputs(layer, pieces.reshape(-1, pieces.shape[2]), starts, device)
        finite = np.isfinite(found).all(axis = 1)
        moved_x.append(found[finite]), moved_y.append(regime[finite]), moved_fold.append(owner[finite])
    moved_x, moved_y, moved_fold = np.concatenate(moved_x), np.concatenate(moved_y), np.concatenate(moved_fold)
    cut_x, cut_labels, onset_x, onset_labels = {}, {}, {}, {}
    for s in SPLITS:
        pieces, cut_labels[s] = scored[s]
        grid = dd.get_splice_starts(pieces)                                                 # (pairs, T)
        cut_x[s] = encode_inputs(layer, pieces.reshape(-1, pieces.shape[2]), grid.ravel(), device).reshape(*grid.shape, -1)
        onset_labels[s], wanted, _, _ = recorded[s]
        onset_x[s] = encode_inputs(layer, signals, table['start'].to_numpy()[wanted], device,
                                   table[list(aw.RHYTHM)].to_numpy(dtype = np.float32)[wanted])

    people, tasks, bouts, inside = [], [], [], []
    for weight in WEIGHTS:
        proba = np.full((len(x), len(aw.REGIMES)), np.nan)
        cut_proba = {s: np.full((*cut_x[s].shape[:2], len(aw.REGIMES)), np.nan) for s in SPLITS}
        onset_proba = {s: np.full((len(onset_x[s]), len(aw.REGIMES)), np.nan) for s in SPLITS}
        for k in range(FOLDS):
            fit, fit_moved = usable & (fold != k), moved_fold != k
            trees = fit_weighted(np.concatenate([x[fit], moved_x[fit_moved]]), np.concatenate([true[fit], moved_y[fit_moved]]),
                                 np.concatenate([np.ones(fit.sum()), np.full(fit_moved.sum(), weight)]), seed)
            proba[fold == k] = dt.get_proba(trees, x[fold == k])
            for s in SPLITS:
                mine = (cut_labels[s]['subject'].map(folds) == k).to_numpy()
                if mine.any():                                                              # a fold can hold no participant of a split
                    cut_proba[s][mine] = dt.get_proba(trees, cut_x[s][mine].reshape(-1, x.shape[1])).reshape(mine.sum(), -1, len(aw.REGIMES))
                _, wanted, there, back = recorded[s]
                theirs = (table['subject'].astype(str).map(folds).to_numpy()[wanted] == k)
                if theirs.any():
                    onset_proba[s][theirs] = dt.get_proba(trees, np.nan_to_num(onset_x[s][theirs]))
                    onset_proba[s][theirs & ~np.isfinite(onset_x[s]).all(axis = 1)] = np.nan
        u = aw.get_uncertainty(rc.get_smoothed(proba, pool))
        cutoffs, scores, shares = score_people(u[usable], true[usable], person[usable], task[usable])
        people.append(scores.assign(weight = weight))
        tasks.append(shares.assign(weight = weight))
        for s in SPLITS:
            _, _, there, back = recorded[s]
            bouts.append(time_cuts(cut_proba[s], cutoffs, cut_labels[s]).assign(weight = weight, split = s))
            inside.append(d15.time_recorded(onset_proba[s], cutoffs, onset_labels[s], there, back).assign(weight = weight, split = s))
        print(f'  seed {seed}, weight {weight:g}: macro F1 per person {scores["macro F1"].mean():.4f}', flush = True)
    return {'steady': pd.concat(people, ignore_index = True), 'tasks': pd.concat(tasks, ignore_index = True),
            'bouts': pd.concat(bouts, ignore_index = True), 'recorded': pd.concat(inside, ignore_index = True)}


def check_folds() -> None:
    """Six folds of three, every participant in one, the same on every call."""
    names = [f'BT{i:02d}' for i in range(18)]
    folds = get_folds(names, np.random.default_rng(0))
    assert sorted(folds) == names and np.bincount(list(folds.values())).tolist() == [3] * FOLDS
    assert folds == get_folds(names[::-1], np.random.default_rng(0))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description = __doc__.split('\n')[0])
    parser.add_argument('--seeds', type = int, nargs = '+', default = list(ea.SEEDS))
    parser.add_argument('--out', type = Path, default = d13.RESULTS)
    parser.add_argument('--device', default = None)
    a = parser.parse_args(argv)
    check_folds()
    t0 = time.time()
    device = d13.resolve_device(a.device)
    meta = json.loads((ea.DATA / 'meta.json').read_text())
    tables = {k: pd.read_parquet(ea.DATA / meta['inputs'][k]['table']) for k in ('raw_3s', 'raw_3s_spectral')}
    table = tables['raw_3s_spectral']
    signals = np.load(ea.DATA / 'signals.npy', mmap_mode = 'r')                              # (n_samples, 16) raw units
    fit_cuts = {s: dd.build_splices(table, signals, FIT_CUTS[s], np.random.default_rng(0), s, dh.ALL) for s in SPLITS}
    scored = {s: build_scored(table, signals, s) for s in SPLITS}
    recorded = {s: dd.get_recorded_onsets(table, s) for s in SPLITS}
    print({s: (len(fit_cuts[s][1]), len(scored[s][1]), len(recorded[s][0])) for s in SPLITS}, flush = True)
    found = []
    for seed in a.seeds:
        layer = dl.load_layer(ea.REPO, ea.OUT, seed, device)
        frames = run_seed(seed, layer, tables, signals, device, fit_cuts, scored, recorded)
        found.append({k: f.assign(seed = seed) for k, f in frames.items()})
        print(f'seed {seed} ({time.time() - t0:.0f} s)', flush = True)
    frames = {k: pd.concat([f[k] for f in found], ignore_index = True) for k in found[0]}
    frames['summary'] = pd.concat([d15.summarize(g.assign(arm = f'weight {weight:g}')).assign(seed = seed, weight = weight)
                                   for (seed, weight), g in frames['bouts'].groupby(['seed', 'weight'])], ignore_index = True)
    a.out.mkdir(parents = True, exist_ok = True)
    for name, frame in frames.items():
        frame.insert(0, 'seed', frame.pop('seed'))
        frame.to_csv(a.out / f'd18_{name}.csv', index = False, float_format = '%.6g')
    (a.out / 'd18.json').write_text(json.dumps(
        {'git_sha': ea.get_git_sha(), 'data_version': meta.get('data_version'), 'device': str(device), 'torch': torch.__version__,
         'seeds': a.seeds, 'classifier': ea.CLASSIFIER, 'weights': WEIGHTS, 'folds': FOLDS, 'recent_s': aw.RECENT_S, 'every': dh.EVERY,
         'fit_cuts': {s: vars(v) for s, v in FIT_CUTS.items()}, 'scored': {s: vars(v) for s, v in SCORED.items()},
         'scored_safe': {s: vars(v) for s, v in SCORED_SAFE.items()}, 'cutoff_stride': CUTOFF_STRIDE}, indent = 2, default = str))
    print(f'wrote d18_steady.csv, d18_tasks.csv, d18_bouts.csv, d18_summary.csv, d18_recorded.csv and d18.json to {a.out} in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()

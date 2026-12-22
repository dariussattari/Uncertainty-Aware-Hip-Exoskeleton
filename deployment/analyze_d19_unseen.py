"""D19: which head places a task it never trained on in the right regime?

    .venv/bin/python deployment/analyze_d19_unseen.py --seeds 0 1 2

E43, E46 and E47 held tasks out and always read the regime with boosted trees. Here the head changes and nothing else:
five heads on the 105 inputs of D16's bundle (41 layer features + 64 recent-signal summaries), each fitted without a
fold's tasks and asked for the regime of those tasks.

  tree         the deployed head: ``HistGradientBoostingClassifier``.
  linear       multinomial logistic regression (the simple baseline).
  prototype    one Gaussian per training *task* with a shared covariance; a window's regime probability is the summed
               posterior of that regime's tasks, each regime given the same prior. An unseen task gets the regime of
               the trained tasks it lies nearest.
  neighbours   the ``NEIGHBOURS`` nearest training windows vote, each vote weighted by 1 / its regime's window count.
  sngp         E48's distance-aware head (``models.regime_head.SNGPHead``, E48's settings, as in D14).

Folds of tasks are E43's (``loto.get_folds``): nothing held out, each task, each family; a fold that would leave a
regime without a task is dropped. Tasks are held out of the head only: the encoders and the novelty fit are the
deployed ones and saw every task of their own training set. Participants: ``PEOPLE_FOLDS`` folds over the 18 training
and validation participants, so every window is scored by a head that saw neither its participant nor (in a task or
family fold) its task. The test participants are not scored. Each participant's two u cutoffs are chosen on the other
17 participants' out-of-fold smoothed u, on the fold's seen tasks. Steady windows only: no transitions.

``d19_summary.csv`` (per labelling, seed, head and fold kind), ``d19_people.csv``, ``d19_tasks.csv`` (per held-out
task: the share of its windows given each regime), ``d19_verdict.csv``, ``d19.json``.
"""
import argparse
import json
from pathlib import Path
import sys
import time
from typing import Callable

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.special import logsumexp, softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_d13 as d13  # noqa: E402
import analyze_d13_delay as dd  # noqa: E402
import analyze_d13_layer as dl  # noqa: E402
import analyze_d13_tcn as dt  # noqa: E402
import analyze_d14_heads as d14  # noqa: E402
import analyze_d15_onset as d15  # noqa: E402
import awareness as aw  # noqa: E402
import export_awareness as ea  # noqa: E402  (also puts the notebook's helpers on the path)
from models.regime_head import fit_gaussian_regimes  # noqa: E402
import _regime_classifier as rc  # noqa: E402

sys.path.insert(0, str(dl.REPO / 'ml' / 'nature' / 'awareness'))
import jme_probe as jp  # noqa: E402  (E46's metrics)
import loto  # noqa: E402  (E43's folds)
import relabel_data as rd  # noqa: E402

CURRENT = 'e18_label'
LABELLINGS = (CURRENT, 'nature_bilateral_aug')   # the deployed labelling and E47's
HEADS = ('tree', 'linear', 'prototype', 'neighbours', 'sngp')
BASELINE = 'tree'
SPLITS = ('train', 'val')
PEOPLE_FOLDS = 3                                 # of six participants
FIT_STRIDE = 10                                  # the heads are fitted on every 10th window (D15's and D17's protocol)
CUTOFF_STRIDE = 5                                # the cutoffs are chosen on every 5th out-of-fold window
NEIGHBOURS = 50                                  # set here, not tuned
LINEAR = {'class_weight': 'balanced', 'max_iter': 500, 'C': 1.0}
QUERY_BATCH = 2048                               # windows per distance matrix of the neighbours head
MIN_PEOPLE = 16                                  # of 18: the pass rule's per-participant clause (E46's 7 of 8)
RIGHT = 'given its own regime, mean of the regimes (%)'
METRICS = (*jp.METRICS, RIGHT)

Predict = Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]


def get_people_folds(subjects: list[str], rng: np.random.Generator) -> dict[str, int]:
    """Participant -> fold, ``PEOPLE_FOLDS`` folds of equal size."""
    order = rng.permutation(sorted(subjects))
    return {who: i % PEOPLE_FOLDS for i, who in enumerate(order)}


def get_task_folds(folds: dict[str, list[str]], regimes: dict[str, str]) -> dict[str, list[str]]:
    """The folds that leave every regime at least one task to train on."""
    kept = {}
    for name, held in folds.items():
        left = {regime for task, regime in regimes.items() if task not in held}
        if left == set(aw.REGIMES):
            kept[name] = held
    return kept


def get_scaler(x: npt.NDArray[np.float64]) -> Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]:
    """Standardize on ``x`` and clip at D14's ``CLIP``. (N, F) -> ``array -> array``"""
    mean, std = x.mean(axis = 0), x.std(axis = 0) + 1e-6
    return lambda a: np.clip((a - mean) / std, -d14.CLIP, d14.CLIP)


def fit_tree(x: npt.NDArray[np.float64], y: npt.NDArray, task: npt.NDArray, subject: npt.NDArray, seed: int,
             device: torch.device) -> Predict:
    trees = HistGradientBoostingClassifier(**ea.CLASSIFIER, random_state = seed).fit(x, y)
    return lambda new: dt.get_proba(trees, new)


def fit_linear(x: npt.NDArray[np.float64], y: npt.NDArray, task: npt.NDArray, subject: npt.NDArray, seed: int,
               device: torch.device) -> Predict:
    scale = get_scaler(x)
    model = LogisticRegression(**LINEAR, random_state = seed).fit(scale(x), y)
    order = [list(model.classes_).index(r) for r in aw.REGIMES]
    return lambda new: model.predict_proba(scale(new))[:, order]


def fit_prototype(x: npt.NDArray[np.float64], y: npt.NDArray, task: npt.NDArray, subject: npt.NDArray, seed: int,
                  device: torch.device) -> Predict:
    """One Gaussian per task, shared covariance; regime posterior = its tasks' summed posterior, regimes equally likely
    a priori and a regime's tasks equally likely within it."""
    scale = get_scaler(x)
    tasks = tuple(np.unique(task))
    regime_of = pd.Series(y, index = task).groupby(level = 0).first()
    owner = np.array([aw.REGIMES.index(regime_of[t]) for t in tasks])                         # (tasks,)
    gaussians = fit_gaussian_regimes(scale(x), task, tasks)
    log_prior = -np.log(len(aw.REGIMES) * np.bincount(owner, minlength = len(aw.REGIMES))[owner])

    def predict(new: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        logit = -0.5 * gaussians.get_distances(scale(new)) + log_prior                        # (M, tasks)
        per_regime = np.stack([logsumexp(logit[:, owner == k], axis = 1) for k in range(len(aw.REGIMES))], axis = 1)
        return softmax(per_regime, axis = 1)                                                  # (M, 3)

    return predict


def fit_neighbours(x: npt.NDArray[np.float64], y: npt.NDArray, task: npt.NDArray, subject: npt.NDArray, seed: int,
                   device: torch.device) -> Predict:
    """k nearest training windows in the standardized inputs; votes weighted by 1 / regime count."""
    scale = get_scaler(x)
    reference = torch.from_numpy(scale(x).astype(np.float32)).to(device)                      # (N, F)
    squared = reference.square().sum(dim = 1)                                                 # (N,)
    codes = d14.get_codes(y).to(device)
    vote = (1.0 / torch.bincount(codes, minlength = len(aw.REGIMES)).float())[codes]          # (N,)

    @torch.inference_mode()
    def predict(new: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        out = []
        for q in torch.from_numpy(scale(new).astype(np.float32)).split(QUERY_BATCH):
            q = q.to(device)
            distance = q.square().sum(dim = 1, keepdim = True) + squared - 2 * q @ reference.T   # (B, N) squared
            near = distance.topk(NEIGHBOURS, dim = 1, largest = False).indices                # (B, k)
            votes = torch.zeros(len(q), len(aw.REGIMES), device = device).scatter_add_(1, codes[near], vote[near])
            out.append((votes / votes.sum(dim = 1, keepdim = True)).cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    return predict


def fit_sngp(x: npt.NDArray[np.float64], y: npt.NDArray, task: npt.NDArray, subject: npt.NDArray, seed: int,
             device: torch.device) -> Predict:
    """D14's SNGP fit (E48's settings; trained on the CPU, its Laplace covariance is float64)."""
    predict, _ = d14.fit_sngp({'x': x}, y, subject, seed, device)
    return lambda new: predict({'x': new})


FIT = {'tree': fit_tree, 'linear': fit_linear, 'prototype': fit_prototype, 'neighbours': fit_neighbours, 'sngp': fit_sngp}


def get_metrics(g: pd.DataFrame) -> pd.Series:
    """E46's summary of one group of scored windows, and how often a window is given its own regime."""
    regime, given = g['regime'].to_numpy(), g['given'].to_numpy()
    right = [100 * np.mean(given[regime == r] == r) for r in aw.REGIMES if (regime == r).any()]
    return pd.concat([jp.get_metrics(g), pd.Series({RIGHT: float(np.mean(right))})])


def score_fold(u: npt.NDArray[np.float64], true: npt.NDArray, person: npt.NDArray, task: npt.NDArray, held: list[str]
               ) -> pd.DataFrame:
    """The windows a fold scores (its held-out tasks; every task for 'none'), each given a regime with its
    participant's cutoffs, chosen on the other participants' seen-task windows. (N,) x 4"""
    seen = ~np.isin(task, held)
    on = ~seen if held else np.ones(len(u), dtype = bool)
    thin = seen & (np.arange(len(u)) % CUTOFF_STRIDE == 0)
    cutoffs = dt.get_person_cutoffs(u[thin], true[thin], person[thin])
    given = np.full(len(u), -1)
    for who, cut in cutoffs.items():
        mine = person == who
        given[mine] = dd.get_band(u[mine], cut)
    if (given[on] < 0).any():
        raise ValueError('a scored window has no regime')
    return pd.DataFrame({'subject': pd.Categorical(person[on]), 'task': pd.Categorical(task[on]),
                         'regime': pd.Categorical(true[on], categories = list(aw.REGIMES)), 'u': u[on].astype(np.float32),
                         'given': pd.Categorical(np.array(aw.REGIMES)[given[on]], categories = list(aw.REGIMES))})


def run_labelling(seed: int, x: npt.NDArray[np.float64], pool: pd.DataFrame, usable: npt.NDArray[np.bool_], true: npt.NDArray,
                  folds: dict[str, list[str]], heads: tuple[str, ...], device: torch.device) -> dict[str, pd.DataFrame]:
    """One seed and labelling: every head on every fold of tasks, out of fold over participants."""
    person, task = (pool[c].astype(str).to_numpy() for c in ('subject', 'task'))
    people = get_people_folds(list(np.unique(person)), np.random.default_rng(0))
    owner = pd.Series(person).map(people).to_numpy()
    thin = usable & (np.arange(len(x)) % FIT_STRIDE == 0)
    scored = []
    for name, held in folds.items():
        proba = {head: np.full((len(x), len(aw.REGIMES)), np.nan) for head in heads}
        for k in range(PEOPLE_FOLDS):
            fit = thin & (owner != k) & ~np.isin(task, held)
            for head in heads:
                predict = FIT[head](x[fit], true[fit], task[fit], person[fit], seed, device)
                proba[head][owner == k] = predict(x[owner == k])
        for head in heads:
            if not np.isfinite(proba[head]).all():
                raise FloatingPointError(f'{head}, {name}: non-finite probabilities')
            u = aw.get_uncertainty(rc.get_smoothed(proba[head], pool))
            scored.append(score_fold(u[usable], true[usable], person[usable], task[usable], held).assign(
                head = head, fold = name, kind = jp.lv.get_kind(name)))
    windows = pd.concat(scored, ignore_index = True)
    for column in ('head', 'fold', 'kind', 'subject', 'task'):
        windows[column] = windows[column].astype(str).astype('category')
    by_task = windows.groupby(['head', 'kind', 'task', 'regime'], observed = True)
    tasks = by_task['u'].median().rename('u median').to_frame().assign(n = by_task.size())
    for r in aw.REGIMES:
        tasks[f'given {r} (%)'] = 100 * by_task['given'].apply(lambda s, r = r: np.mean(s.to_numpy() == r))
    return {'summary': windows.groupby(['head', 'kind'], observed = True).apply(get_metrics).reset_index(),
            'people': windows.groupby(['head', 'kind', 'subject'], observed = True).apply(get_metrics).reset_index(),
            'tasks': tasks.reset_index()}


def get_verdict(summary: pd.DataFrame, people: pd.DataFrame, head: str, kind: str) -> dict:
    """E46's pass rule for ``head`` against the trees on one fold kind (fixed before the run; see the write-up)."""
    s = summary[summary['kind'] == kind].groupby('head')[list(METRICS)].agg(['mean', 'std'])
    gain = float(s.loc[head, (jp.PRIMARY, 'mean')] - s.loc[BASELINE, (jp.PRIMARY, 'mean')])
    spread = float(max(s.loc[head, (jp.PRIMARY, 'std')], s.loc[BASELINE, (jp.PRIMARY, 'std')]))
    person = people[people['kind'] == kind].groupby(['head', 'subject'])[jp.PRIMARY].mean().unstack('head')
    better = int(((person[head] - person[BASELINE]) > 0).sum())
    worse = [m for m, sign in jp.GUARDRAILS.items()
             if sign * (s.loc[head, (m, 'mean')] - s.loc[BASELINE, (m, 'mean')]) > max(s.loc[head, (m, 'std')], s.loc[BASELINE, (m, 'std')])]
    return {'head': head, 'kind': kind, 'gain': gain, 'seed_spread': spread, 'people_better': better,
            'people': int(person[[head, BASELINE]].notna().all(axis = 1).sum()), 'guardrails_worse': '; '.join(worse),
            'passes': bool(gain > spread and better >= MIN_PEOPLE and not worse)}


def check_heads(device: torch.device) -> None:
    """A task no head trained on, lying beside a dangerous task, is given dangerous by the two distance heads; a fold
    that empties a regime is dropped; the participant folds partition."""
    rng = np.random.default_rng(0)
    centres = {'walk': ((0.0, 0.0), aw.ID), 'reach': ((10.0, 0.0), aw.SAFE), 'drop': ((0.0, 10.0), aw.DANGEROUS),
               'fall': ((0.0, 14.0), aw.DANGEROUS)}
    x = np.concatenate([rng.normal(c, 1.0, size = (400, 2)) for c, _ in centres.values()])    # (1600, 2)
    task = np.repeat(list(centres), 400)
    y = np.repeat([r for _, r in centres.values()], 400)
    unseen = rng.normal((1.0, 11.0), 1.0, size = (400, 2))
    for head in ('prototype', 'neighbours'):
        proba = FIT[head](x, y, task, np.repeat('p', len(x)), 0, device)(unseen)
        np.testing.assert_allclose(proba.sum(axis = 1), 1.0, atol = 1e-5)
        assert (proba.argmax(axis = 1) == aw.REGIMES.index(aw.DANGEROUS)).mean() > 0.95, head
    regimes = {task: regime for task, (_, regime) in centres.items()}
    kept = get_task_folds({'none': [], 'task_walk': ['walk'], 'task_drop': ['drop'], 'family_falls': ['drop', 'fall']}, regimes)
    assert sorted(kept) == ['none', 'task_drop']
    names = [f'BT{i:02d}' for i in range(18)]
    people = get_people_folds(names, np.random.default_rng(0))
    assert sorted(people) == names and np.bincount(list(people.values())).tolist() == [6] * PEOPLE_FOLDS


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description = __doc__.split('\n')[0])
    parser.add_argument('--seeds', type = int, nargs = '+', default = list(ea.SEEDS))
    parser.add_argument('--labellings', nargs = '+', default = list(LABELLINGS))
    parser.add_argument('--heads', nargs = '+', default = list(HEADS), choices = HEADS)
    parser.add_argument('--folds', nargs = '+', default = None, help = 'only these folds of tasks (timing runs)')
    parser.add_argument('--out', type = Path, default = d13.RESULTS)
    parser.add_argument('--tag', default = 'd19')
    parser.add_argument('--device', default = None)
    a = parser.parse_args(argv)
    t0 = time.time()
    device = d13.resolve_device(a.device)
    check_heads(device)
    meta = json.loads((ea.DATA / 'meta.json').read_text())
    tables = {k: pd.read_parquet(ea.DATA / meta['inputs'][k]['table']) for k in ('raw_3s', 'raw_3s_spectral')}
    table = tables['raw_3s_spectral']
    signals = np.load(ea.DATA / 'signals.npy', mmap_mode = 'r')                              # (n_samples, 16) raw units
    regimes = {name: rd.load_regimes(name) for name in a.labellings}
    if CURRENT in regimes and not (table['task'].astype(str).map(regimes[CURRENT]) == table['controller_class'].astype(str)).all():
        raise ValueError(f'{CURRENT} is not the labelling of {ea.DATA}')
    every = loto.get_folds(table[table['split'].isin(SPLITS)])
    folds = {name: {f: held for f, held in get_task_folds(every, r).items() if a.folds is None or f in a.folds} for name, r in regimes.items()}
    print({name: len(f) for name, f in folds.items()}, {name: sorted(set(every) - set(get_task_folds(every, r))) for name, r in regimes.items()}, flush = True)
    found, parts = [], a.out / f'{a.tag}_parts'                                              # one seed and labelling per file: a stopped run resumes
    parts.mkdir(parents = True, exist_ok = True)
    for seed in [s for s in a.seeds if not all((parts / f's{s}_{name}.json').exists() for name in regimes)]:
        rows = {s: rc.get_split_rows(tables['raw_3s'], s) for s in ea.SPLITS}
        kept = {s: table.loc[(table['split'] == s) & table['in_task'], ['rec', 'end', 'start']] for s in SPLITS}
        for s in SPLITS:                                                                    # the two tables hold the same windows
            np.testing.assert_array_equal(kept[s][['rec', 'end']].to_numpy(), rows[s][['rec', 'end']].to_numpy())
        _, steady, in_sample, _ = ea.get_split_features(seed, tables, rows)
        pool = pd.concat([rows[s] for s in SPLITS], ignore_index = True)
        x = np.concatenate([np.concatenate([steady[s], d15.get_recent(signals, kept[s]['start'].to_numpy())], axis = 1) for s in SPLITS])   # (N, 105)
        if not np.isfinite(x).all():
            raise FloatingPointError('non-finite head inputs')
        usable = ~np.concatenate([in_sample, np.zeros(len(rows['val']), dtype = bool)])     # not the novelty fit's own windows
        for name in [n for n in regimes if not (parts / f's{seed}_{n}.json').exists()]:
            true = pool['task'].astype(str).map(regimes[name]).to_numpy()
            frames = run_labelling(seed, x, pool, usable, true, folds[name], tuple(a.heads), device)
            tmp = parts / f's{seed}_{name}.tmp'
            tmp.write_text(json.dumps({k: f.assign(labelling = name, seed = seed).to_dict('records') for k, f in frames.items()}))
            tmp.replace(parts / f's{seed}_{name}.json')
            print(f'seed {seed}, {name} ({time.time() - t0:.0f} s)\n'
                  f'{frames["summary"].set_index(["kind", "head"])[[jp.PRIMARY, RIGHT]].round(3).to_string()}', flush = True)
    found = [json.loads((parts / f's{seed}_{name}.json').read_text()) for seed in a.seeds for name in regimes]
    frames = {k: pd.concat([pd.DataFrame(f[k]) for f in found], ignore_index = True) for k in found[0]}
    if BASELINE in a.heads and len(a.seeds) > 1:
        frames['verdict'] = pd.DataFrame([{'labelling': name, **get_verdict(s, frames['people'][frames['people']['labelling'] == name], head, kind)}
                                          for name, s in frames['summary'].groupby('labelling')
                                          for kind in sorted(set(s['kind']) - {'seen'}) for head in a.heads if head != BASELINE])
    a.out.mkdir(parents = True, exist_ok = True)
    for name, frame in frames.items():
        frame.to_csv(a.out / f'{a.tag}_{name}.csv', index = False, float_format = '%.6g')
    (a.out / f'{a.tag}.json').write_text(json.dumps(
        {'git_sha': ea.get_git_sha(), 'data_version': meta.get('data_version'), 'device': str(device), 'torch': torch.__version__,
         'seeds': a.seeds, 'heads': a.heads, 'labels': rd.LABELS.name, 'regimes': regimes, 'folds': {k: sorted(v) for k, v in folds.items()},
         'classifier': ea.CLASSIFIER, 'linear': LINEAR, 'neighbours': NEIGHBOURS, 'sngp': d14.SNGP, 'training': d14.TRAINING,
         'clip': d14.CLIP, 'people_folds': PEOPLE_FOLDS, 'fit_stride': FIT_STRIDE, 'cutoff_stride': CUTOFF_STRIDE,
         'recent_s': aw.RECENT_S, 'min_people': MIN_PEOPLE, 'primary': jp.PRIMARY}, indent = 2, default = str))
    print(f'wrote {a.tag}_{{{",".join(frames)}}}.csv and {a.tag}.json to {a.out} in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()

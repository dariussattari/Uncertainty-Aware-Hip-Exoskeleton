"""E47's two baselines without a VAE, under E45's labels and E47's scoring (8 people, leave-one-participant-out cutoffs).

    python ml/nature/awareness/baselines_e45.py check      # the ensemble's exports reproduce E36's test AUROC (E18 labels)
    python ml/nature/awareness/baselines_e45.py run        # -> results/e47_baselines_{summary,per_person,per_task}.csv

Arms, scored with ``jme_probe.get_metrics`` on E47's folds (nothing held out, each task, each family; 3 seeds):

- ``ensemble``: E36's gait-phase ensemble (the ankle paper's), u = member disagreement Psi after the 0.5 s causal median.
  Nothing is retrained: it was fitted on E18's four walking tasks, so a fold only changes which windows set the cutoffs
  (Psi mapped to its quantile among them, as notebook 10). Every task but those four is unseen to it in every fold.
- ``rhythm``: the regime classifier (same boosted tree, same smoothing) on the 7 rhythm features alone, the fold's tasks
  held out of its fit. No encoder of any kind.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import jme_probe as jp  # noqa: E402  (puts the onboard helpers and deployment on the path)
import loto  # noqa: E402
import _ensemble_baseline as eb  # noqa: E402
import _loto_views as lv  # noqa: E402
import _novelty_scores as ns  # noqa: E402
import _regime_classifier as rc  # noqa: E402
import awareness as aw  # noqa: E402
import relabel_data as rd  # noqa: E402

ENSEMBLE_RUNS = jp.EXPLORE / 'runs' / 'ensemble'                # E36: ensemble_s<seed>, the `val` protocol
E36_TEST_AUROC = 0.78                                           # OOD-safe vs dangerous, E18 labels, test participants
ARMS = ('ensemble', 'rhythm')


def get_psi(seed: int, table_1s: pd.DataFrame, keys: pd.DataFrame) -> npt.NDArray[np.float64]:
    """Filtered Psi of one ensemble run for the windows named by ``keys`` (rec, end). -> (N,)"""
    parts = []
    for file in ('scores_val.npz', 'scores.npz'):
        export = eb.get_test_part(eb.load_scores(ENSEMBLE_RUNS / f'ensemble_s{seed}', table_1s, file))
        parts.append(export['labels'][['rec', 'end']].assign(psi = ns.get_filtered(export['psi'], export['labels'])))
    psi = keys.merge(pd.concat(parts, ignore_index = True), on = ['rec', 'end'], how = 'left')['psi'].to_numpy()
    if not np.isfinite(psi).all():
        raise ValueError(f'ensemble_s{seed}: scored windows without a finite Psi')
    return psi


def get_rhythm_u(rows: dict[str, pd.DataFrame], held: list[str], seed: int) -> npt.NDArray[np.float64]:
    """u of the rhythm-only classifier for the scored windows, the fold's tasks held out of its fit. -> (N,)"""
    train = rows['train'][~rows['train']['task'].astype(str).isin(held)]
    model = HistGradientBoostingClassifier(**loto.CLASSIFIER, random_state = seed)
    model.fit(train[list(aw.RHYTHM)].to_numpy(dtype = np.float64), train['controller_class'].astype(str).to_numpy())
    proba = pd.DataFrame(model.predict_proba(rows['scored'][list(aw.RHYTHM)].to_numpy(dtype = np.float64)),
                         columns = model.classes_).reindex(columns = list(aw.REGIMES), fill_value = 0.0).to_numpy()   # (N, 3)
    return aw.get_uncertainty(rc.get_smoothed(proba, rows['scored']))


def get_fold_windows(arm: str, fold: str, seed: int, held: list[str], u: npt.NDArray, scored: pd.DataFrame, quantile: bool) -> pd.DataFrame:
    """``jme_probe.get_scored_windows`` for one score: the fold's scored windows with u and the regime given under
    leave-one-participant-out cutoffs (the other people's seen-task windows). ``quantile`` maps an unbounded score to its
    quantile among those windows first, so the cutoff grid covers it."""
    task, regime, subject = (scored[c].astype(str).to_numpy() for c in ('task', 'controller_class', 'subject'))
    seen = ~np.isin(task, held)
    on = ~seen if held else np.ones(len(task), bool)
    given = np.empty(len(u), dtype = object)
    for person in np.unique(subject):
        others, own = (subject != person) & seen, subject == person
        to_unit = eb.get_quantile_map(u[others]) if quantile else (lambda x: x)
        given[own] = rc.get_banded(to_unit(u[own]), rc.get_cutoffs(to_unit(u[others]), regime[others]))
    return pd.DataFrame({'arm': arm, 'kind': lv.get_kind(fold), 'fold': fold, 'seed': seed, 'subject': subject[on], 'task': task[on],
                         'regime': regime[on], 'u': u[on].astype(np.float32), 'given': given[on]})


def run(data_dir: Path) -> pd.DataFrame:
    """Score both arms on every fold and seed; write the result tables; returns the summary."""
    meta = json.loads((data_dir / 'meta.json').read_text())
    if meta.get('labels', {}).get('jme') != jp.JME:
        raise ValueError(f'{data_dir} does not carry E45\'s labels for {jp.JME}: build it with relabel_data.py')
    tables = loto.load_tables(data_dir)
    table_1s = pd.read_parquet(data_dir / meta['inputs']['raw_1s']['table'])
    rows = {'train': rc.get_split_rows(tables['raw_3s'], 'train'),
            'scored': pd.concat([rc.get_split_rows(tables['raw_3s'], s) for s in jp.SCORED], ignore_index = True)}
    folds = loto.get_folds(tables['raw_3s'])
    parts = []
    for seed in loto.SEEDS:
        psi = get_psi(seed, table_1s, rows['scored'][['rec', 'end']])
        for fold, held in folds.items():
            parts.append(get_fold_windows('ensemble', fold, seed, held, psi, rows['scored'], quantile = True))
            parts.append(get_fold_windows('rhythm', fold, seed, held, get_rhythm_u(rows, held, seed), rows['scored'], quantile = False))
        print(f'seed {seed}: {len(folds)} folds scored', flush = True)
    windows = pd.concat(parts, ignore_index = True)
    summary = windows.groupby(['arm', 'kind', 'seed']).apply(jp.get_metrics).reset_index()
    per_person = windows.groupby(['arm', 'kind', 'seed', 'subject']).apply(jp.get_metrics).reset_index()
    g = windows.groupby(['arm', 'kind', 'task', 'regime', 'seed'])
    per_task = g['u'].median().rename('u median').to_frame()
    for r in aw.REGIMES:
        per_task[f'given {r} (%)'] = 100 * g['given'].apply(lambda s, r = r: np.mean(s == r))
    per_task = per_task.groupby(['arm', 'kind', 'task', 'regime']).mean().reset_index()
    jp.RESULTS.mkdir(exist_ok = True)
    for name, frame in (('summary', summary), ('per_person', per_person), ('per_task', per_task)):
        frame.to_csv(jp.RESULTS / f'e47_baselines_{name}.csv', index = False)
    info = {'experiment': 'E47 baselines', 'arms': list(ARMS), 'ensemble_runs': str(ENSEMBLE_RUNS.relative_to(jp.REPO)), 'seeds': list(loto.SEEDS),
            'classifier': loto.CLASSIFIER, 'labels': meta['labels']['file'], 'jme': jp.JME, 'data_version': meta['data_version']}
    (jp.RESULTS / 'e47_baselines_meta.json').write_text(json.dumps(info, indent = 1))
    return summary


def check(base_dir: Path) -> None:
    """The exports read here are E36's: under E18's labels, unfiltered Psi on the test participants gives its AUROC."""
    meta = json.loads((base_dir / 'meta.json').read_text())
    table_1s = pd.read_parquet(base_dir / meta['inputs']['raw_1s']['table'])
    aurocs = []
    for seed in loto.SEEDS:
        test = eb.get_test_part(eb.load_scores(ENSEMBLE_RUNS / f'ensemble_s{seed}', table_1s))
        aurocs.append(eb.get_three_way(test['psi'], test['labels'])['AUROC, OOD-safe vs dangerous'])
    np.testing.assert_allclose(np.mean(aurocs), E36_TEST_AUROC, atol = 0.01)
    print(f'ok: OOD-safe vs dangerous AUROC {np.mean(aurocs):.3f} (E36: {E36_TEST_AUROC})')


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices = ('check', 'run'))
    parser.add_argument('--base-dir', type = Path, default = rd.DATA_DIR, help = 'the arrays with E18\'s labels (check)')
    parser.add_argument('--data-dir', type = Path, default = None, help = 'default: <base-dir>_e45_<jme>')
    a = parser.parse_args(argv)
    if a.command == 'check':
        check(a.base_dir)
    else:
        summary = run(a.data_dir or a.base_dir.with_name(f'{a.base_dir.name}_e45_{jp.JME}'))
        print(summary.groupby(['arm', 'kind'])[list(jp.METRICS)].agg(['mean', 'std']).round(3).T.to_string())


if __name__ == '__main__':
    main()

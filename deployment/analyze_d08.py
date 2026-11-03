"""D08: score every joint-moment estimator on both datasets, apply the selection rule, write the tables.

    .venv/bin/python deployment/analyze_d08.py                 # needs score_jme.py's d08_*.npz in the runs, and the Lab Model's
                                                               # predictions in data/replay/scirob/lab_model/ (Jetson, TensorRT 10.7)

Metrics per model, dataset (nature, scirob), split (val, test) and task (plus ``ALL`` and ``walk`` = LG / normal_walk),
pooled over windows, then mean and SD over seeds: hip RMSE (N m/kg), R^2, gain (least-squares slope of the estimate
on inverse dynamics; below 1 = undershoot) and, on walking, the peak ratios (95th / 5th percentile of the estimate over
those of inverse dynamics, per trial and leg, then the median: flexion / extension peak level). The study estimators
(Nature Estimator, Sci Robotics Estimator) and the Lab Model are scored on the same windows and target samples (each at
its own time, D03's rule).

Selection rule (D08, fixed before results): rank by Sci-Rob validation walking RMSE (mean over seeds); the short list is
the best model of each family plus any within 10% of the best. Test numbers of the short list are the reported result.

Writes ``deployment/results/d08_metrics.csv`` (every model x dataset x split x task), ``d08_selection.csv`` and
``d08_same_windows.csv`` (test: every model on exactly the windows each reference covers).
"""
from pathlib import Path
import re
import sys

import numpy as np
import numpy.typing as npt
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'ml' / 'nature' / 'estimator'))
from jme_data import OUT as DATA, SCIROB_SIGN  # noqa: E402
from moment_data import HIP_DELAY  # noqa: E402
from score_moment import DEPLOYED_SIGN  # noqa: E402  (Nature Estimator hip: extension-positive as published)

RUNS = REPO / 'ml' / 'nature' / 'estimator' / 'runs'
LAB = REPO / 'data' / 'replay' / 'scirob' / 'lab_model'
LAB_NATURE = REPO / 'data' / 'replay' / 'scirob' / 'lab_model_nature.npz'   # lab_model_windows.py --streams (approximate)
RESULTS = REPO / 'deployment' / 'results'
WALK = {'nature': 'normal_walk', 'scirob': 'LG'}
WITHIN = 0.10                            # short-list margin over the best validation walking RMSE
# run directory -> model name; seeds are the _s<k> suffix
EXISTING = {'hip_thigh': 'nature_hip_thigh (B0)', 'hip_thigh_aug': 'nature_hip_thigh_aug (B1)', 'ft_full_all': 'D06 ft_full_all'}


def get_family(model: str) -> str:
    return ('reference' if model in ('Nature Estimator', 'Sci Robotics Estimator', 'Lab Model', 'D06 ft_full_all')
            else model.split('_')[0])


def get_runs() -> dict[str, list[Path]]:
    """Model name -> its seed runs that have both datasets scored."""
    runs: dict[str, list[Path]] = {}
    candidates = [RUNS / f'{k}_s{s}' for k in EXISTING for s in range(3)] + sorted((RUNS / 'd08').glob('*_s[0-9]'))
    for run in candidates:
        if (run / 'summary.json').exists() and all((run / f'd08_{d}.npz').exists() for d in DATA):
            base = re.sub(r'_s\d+$', '', run.name)
            runs.setdefault(EXISTING.get(base, base), []).append(run)
    return runs


def get_peak_ratios(pred: npt.NDArray, truth: npt.NDArray, groups: npt.NDArray) -> tuple[float, float]:
    """Median over (trial, leg) groups of the 95th and 5th percentile ratios, estimate over inverse dynamics."""
    hi, lo = [], []
    for g in np.unique(groups):
        m = groups == g
        if m.sum() >= 200:
            hi.append(np.percentile(pred[m], 95) / np.percentile(truth[m], 95))
            lo.append(np.percentile(pred[m], 5) / np.percentile(truth[m], 5))
    return (float(np.median(hi)), float(np.median(lo))) if hi else (np.nan, np.nan)


def get_metrics(pred: npt.NDArray, truth: npt.NDArray) -> dict[str, float]:
    ok = np.isfinite(pred) & np.isfinite(truth)
    p, y = pred[ok], truth[ok]
    resid = p - y
    return {'n': int(ok.sum()), 'rmse': float(np.sqrt(np.mean(resid ** 2))),
            'r2': float(1 - np.sum(resid ** 2) / np.sum((y - y.mean()) ** 2)),
            'gain': float(np.cov(p, y)[0, 1] / np.var(y, ddof = 1)), 'bias': float(resid.mean())}


def score(pred: npt.NDArray, w: pd.DataFrame, truth: npt.NDArray, dataset: str) -> list[dict]:
    """Rows of metrics for one prediction vector over the windows ``w`` (val and test), by split and task."""
    rows = []
    for split in ('val', 'test'):
        s = (w['split'] == split).to_numpy()
        for task in ['ALL', 'walk', *sorted(w.loc[s, 'task'].unique())]:
            m = s if task == 'ALL' else s & (w['task'] == (WALK[dataset] if task == 'walk' else task)).to_numpy()
            if m.sum() == 0 or not np.isfinite(pred[m]).any():
                continue
            row = {'dataset': dataset, 'split': split, 'task': task, **get_metrics(pred[m], truth[m])}
            if task == 'walk':
                ok = m & np.isfinite(pred) & np.isfinite(truth)
                groups = (w['rec'].astype(str) + '_' + w['leg'].astype(str)).to_numpy()
                row['peak_flex_ratio'], row['peak_ext_ratio'] = get_peak_ratios(pred[ok], truth[ok], groups[ok])
            rows.append(row)
    return rows


def load_dataset(dataset: str) -> tuple[pd.DataFrame, npt.NDArray, npt.NDArray, npt.NDArray]:
    """Validation and test windows, their rows in windows.parquet, inverse dynamics and the study estimator at the end."""
    d = DATA[dataset]
    w = pd.read_parquet(d / 'windows.parquet')
    rows = np.flatnonzero(w['split'].isin(['val', 'test']).to_numpy())
    w = w.iloc[rows].reset_index(drop = True)
    end = w['start'].to_numpy() + 248
    leg = w['leg'].to_numpy()
    truth = np.load(d / 'targets.npy', mmap_mode = 'r')[end, leg, 0].astype(float)
    est = np.load(d / 'estimate.npy', mmap_mode = 'r')[end, leg, 0].astype(float)
    if dataset == 'nature':
        est = DEPLOYED_SIGN[0] * est                 # jme22 keeps it as published; Sci-Rob's was flipped in jme_data
    return w, rows, truth, est


def load_lab(w: pd.DataFrame, truth: npt.NDArray) -> npt.NDArray[np.float64]:
    """The Lab Model's prediction for each Sci-Rob window: its window ending HIP_DELAY samples earlier, at the target
    sample (its own time), sign flipped to OpenSim; NaN where it was not run (not a test participant)."""
    pred = np.full(len(w), np.nan)
    for (subject, trial), idx in w.groupby(['subject', 'trial'], observed = True).indices.items():
        f = LAB / subject / f'{trial}.csv.gz'
        if f.exists():
            df = pd.read_csv(f, usecols = ['pred_l', 'pred_r', 'gt_l', 'gt_r'])
            at = w['end'].to_numpy()[idx] - HIP_DELAY
            legs = w['leg'].to_numpy()[idx]
            p = np.where(legs == 0, df['pred_l'].to_numpy()[at], df['pred_r'].to_numpy()[at])
            gt = np.where(legs == 0, df['gt_l'].to_numpy()[at], df['gt_r'].to_numpy()[at])
            ok = np.isfinite(gt) & np.isfinite(truth[idx])
            if not np.allclose(SCIROB_SIGN * gt[ok], truth[idx][ok], atol = 1e-4):
                raise ValueError(f'{subject} {trial}: the Lab Model output rows do not line up with the D08 windows')
            pred[idx] = SCIROB_SIGN * p
    return pred


def get_same_window_rows(refs: dict[str, npt.NDArray], preds: dict[str, list[npt.NDArray]], w: pd.DataFrame,
                         truth: npt.NDArray, dataset: str) -> list[dict]:
    """Test metrics of every model on exactly the windows each reference covers (references exist on a subset only)."""
    rows = []
    test = (w['split'] == 'test').to_numpy()
    walk = (w['task'] == WALK[dataset]).to_numpy()
    for ref, ref_pred in refs.items():
        covered = test & np.isfinite(ref_pred) & np.isfinite(truth)
        for task, m in (('ALL', covered), ('walk', covered & walk)):
            for model, seeds in {ref: [ref_pred], **preds}.items():
                per_seed = [get_metrics(p[m], truth[m]) for p in seeds]
                rows.append({'reference': ref, 'dataset': dataset, 'task': task, 'model': model, 'n': per_seed[0]['n'],
                             **{f'{k}_mean': float(np.mean([r[k] for r in per_seed])) for k in ('rmse', 'r2', 'gain')},
                             'rmse_std': float(np.std([r['rmse'] for r in per_seed], ddof = 1)) if len(seeds) > 1 else np.nan})
    return rows


def main() -> None:
    runs = get_runs()
    rows = []
    same = []
    for dataset in DATA:
        w, index, truth, est = load_dataset(dataset)
        refs = {'Nature Estimator' if dataset == 'nature' else 'Sci Robotics Estimator': est}
        if dataset == 'scirob' and LAB.exists():
            refs['Lab Model'] = load_lab(w, truth)
        if dataset == 'nature' and LAB_NATURE.exists():                  # through the Sci-Rob cohort's average mounting
            lab = np.load(LAB_NATURE)
            pred = np.full(len(w), np.nan)
            pos = np.searchsorted(index, lab['window'])
            if not np.array_equal(index[pos], lab['window']):
                raise ValueError(f'{LAB_NATURE}: windows are not D08 Nature test windows')
            pred[pos] = SCIROB_SIGN * lab['pred']
            refs['Lab Model'] = pred
        for name, pred in refs.items():
            rows += [{'model': name, 'seed': 0, **r} for r in score(pred, w, truth, dataset)]
        preds: dict[str, list[npt.NDArray]] = {}
        for model, seeds in runs.items():
            for run in seeds:
                d = np.load(run / f'd08_{dataset}.npz')
                if not np.array_equal(d['rows'], index):
                    raise ValueError(f'{run}: scored on other windows than {DATA[dataset]} holds now; rerun score_jme.py')
                seed = int(run.name.rsplit('_s', 1)[1])
                rows += [{'model': model, 'seed': seed, **r} for r in score(d['pred'].astype(float), w, truth, dataset)]
                preds.setdefault(model, []).append(d['pred'].astype(float))
        same += get_same_window_rows(refs, preds, w, truth, dataset)
        print(f'{dataset}: {len(w):,} windows scored', flush = True)
    per_seed = pd.DataFrame(rows)
    metrics = (per_seed.groupby(['model', 'dataset', 'split', 'task'])
               .agg(seeds = ('seed', 'nunique'), n = ('n', 'first'),
                    **{f'{m}_{s}': (m, s) for m in ('rmse', 'r2', 'gain', 'bias', 'peak_flex_ratio', 'peak_ext_ratio')
                       for s in ('mean', 'std')})
               .reset_index())
    metrics['family'] = metrics['model'].map(get_family)
    RESULTS.mkdir(parents = True, exist_ok = True)
    metrics.to_csv(RESULTS / 'd08_metrics.csv', index = False)
    pd.DataFrame(same).to_csv(RESULTS / 'd08_same_windows.csv', index = False)
    # selection on Sci-Rob validation walking (the Lab Model saw the validation people: not ranked)
    val = metrics.query("dataset == 'scirob' and split == 'val' and task == 'walk' and family != 'reference'")
    val = val.sort_values('rmse_mean')
    best = val['rmse_mean'].min()
    short = set(val.groupby('family')['rmse_mean'].idxmin()) | set(val.index[val['rmse_mean'] <= (1 + WITHIN) * best])
    sel = val[['model', 'family', 'rmse_mean', 'rmse_std', 'gain_mean']].rename(columns = {'rmse_mean': 'val_walk_rmse',
                                                                                          'rmse_std': 'val_walk_rmse_sd',
                                                                                          'gain_mean': 'val_walk_gain'})
    sel['short_list'] = sel.index.isin(short)
    sel.to_csv(RESULTS / 'd08_selection.csv', index = False)
    pd.set_option('display.width', 200)
    print(sel.to_string(index = False))
    cols = ['model', 'dataset', 'task', 'rmse_mean', 'rmse_std', 'r2_mean', 'gain_mean', 'peak_flex_ratio_mean', 'peak_ext_ratio_mean']
    shown = set(sel.loc[sel['short_list'], 'model']) | {'Lab Model', 'Sci Robotics Estimator', 'Nature Estimator'}
    test = metrics.query("split == 'test' and task in ('ALL', 'walk')")
    print(test[test['model'].isin(shown)][cols].round(3).to_string(index = False))


if __name__ == '__main__':
    main()

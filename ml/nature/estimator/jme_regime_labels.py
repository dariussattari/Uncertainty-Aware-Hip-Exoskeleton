"""E45: regime labels per joint-moment estimator (JME), from how well that JME does on each Nature task.

    .venv/bin/python ml/nature/estimator/jme_regime_labels.py

For every candidate in ``data_processing/python/estimators.ESTIMATORS`` (plus the Nature Estimator, the paper's JME as
deployed, as a reference), on the Nature validation and test people (none of them in any candidate's training data),
D08's windows and predictions (``score_jme.py``'s ``d08_nature.npz``; the Lab Model's ``lab_model_nature.npz``).

Rule (fixed before the labels were read)
  samples     D08's validation and test windows, both legs pooled, hip moment N m/kg at the window end
  score       per task and person: R^2 of the estimate against inverse dynamics (the paper's headline metric); mean
              over seeds, then over people, so every person weighs the same
  ID-safe     score >= ``R2_ID`` (2/3): JME at 1.0. About the lowest per-task hip R^2 the paper ran full assistance
              at (0.65, stairs, Extended Data Fig. 4a)
  dangerous   score < ``R2_OFF`` (1/3): exo off
  OOD-safe    between: JME ramped down
  near        the participant-bootstrap 95% interval of the score contains a threshold
Context, not part of the rule: ``ev_off`` = 1 - SSE / sum(moment^2) (1 perfect, 0 = no closer to the moment than the
exo switched off), RMSE, normalized MAE (MAE / the moment's range, as the paper) and the wrong-direction share (E27).

Writes ``results/e45_jme_task_scores.csv`` (estimator x task), ``e45_jme_regime_labels.csv`` (task x estimator labels),
``e45_meta.json`` and ``e45_jme_regime_labels.png``.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import numpy.typing as npt
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RESULTS = HERE / 'results'
R2_ID = 2 / 3              # at or above: ID-safe (JME at 1.0)
R2_OFF = 1 / 3             # below: OOD-dangerous (exo off)
SIGN_FLOOR = 0.1           # N m/kg: below this the moment's sign is not meaningful (E27)
N_BOOT = 4_000
CI = (2.5, 97.5)
SEED = 0
REFERENCE = 'nature_estimator'
CLASSES = ('ID-safe', 'OOD-safe', 'OOD-dangerous')


def get_person_task_scores(pred: npt.NDArray[np.float64], truth: npt.NDArray[np.float64], task: npt.NDArray,
                           subject: npt.NDArray) -> pd.DataFrame:
    """Per (task, subject), over the windows where both are finite: pred, truth, task, subject all (N,) ->
    n, r2, ev_off, rmse, nmae, wrong_direction_pct."""
    if not (pred.shape == truth.shape == task.shape == subject.shape):
        raise ValueError(f'shapes differ: {pred.shape}, {truth.shape}, {task.shape}, {subject.shape}')
    ok = np.isfinite(pred) & np.isfinite(truth)
    p, y = pred[ok], truth[ok]
    big = np.abs(y) >= SIGN_FLOOR
    frame = pd.DataFrame({'task': task[ok], 'subject': subject[ok], 'se': (p - y) ** 2, 'ae': np.abs(p - y), 'y': y,
                          'y2': y ** 2, 'big': big, 'wrong': big & (np.sign(p) != np.sign(y))})
    g = frame.groupby(['task', 'subject'])
    n, sse = g.size(), g['se'].sum()
    out = pd.DataFrame({'n': n, 'r2': 1 - sse / (g['y2'].sum() - g['y'].sum() ** 2 / n), 'ev_off': 1 - sse / g['y2'].sum(),
                        'rmse': np.sqrt(sse / n), 'nmae': g['ae'].mean() / (g['y'].max() - g['y'].min()),
                        'wrong_direction_pct': 100 * g['wrong'].sum() / g['big'].sum().clip(lower = 1)})
    return out.reset_index()


def get_labels(score: npt.NDArray[np.float64], r2_id: float = R2_ID, r2_off: float = R2_OFF) -> npt.NDArray:
    """Regime per score (T,): ID-safe at or above ``r2_id``, OOD-dangerous below ``r2_off``, OOD-safe between."""
    return np.where(score >= r2_id, CLASSES[0], np.where(score < r2_off, CLASSES[2], CLASSES[1]))


def get_task_table(scores: pd.DataFrame, rng: np.random.Generator, r2_id: float = R2_ID, r2_off: float = R2_OFF,
                   n_boot: int = N_BOOT) -> pd.DataFrame:
    """Per task from per (seed, task, subject) scores: the mean over seeds then people of every measure, the label, the
    participant-bootstrap interval of R^2, whether it contains a threshold, and how many seeds give the same label."""
    person = scores.groupby(['task', 'subject'])[['r2', 'ev_off', 'rmse', 'nmae', 'wrong_direction_pct']].mean()
    r2 = person['r2'].unstack('task')                                                # (people, tasks)
    values = r2.to_numpy()                                                           # (P, T), NaN where absent
    pick = rng.integers(0, len(values), size = (n_boot, len(values)))                # (B, P) people per resample
    with np.errstate(invalid = 'ignore'):
        boot = np.nanmean(values[pick], axis = 1)                                    # (B, P, T) -> (B, T)
    lo, hi = np.nanpercentile(boot, CI, axis = 0)                                    # (T,), (T,)
    table = person.groupby('task').mean()
    table.insert(0, 'people', r2.notna().sum())
    table['r2_lo'], table['r2_hi'] = lo, hi
    table['label'] = get_labels(table['r2'].to_numpy(), r2_id, r2_off)
    table['near_boundary'] = ((lo <= r2_id) & (hi >= r2_id)) | ((lo <= r2_off) & (hi >= r2_off))
    per_seed = scores.groupby(['seed', 'task'])['r2'].mean().unstack('seed')         # (tasks, seeds)
    same = get_labels(per_seed.to_numpy(), r2_id, r2_off) == table['label'].to_numpy()[:, None]
    table['seeds_agree'] = [f'{k}/{per_seed.shape[1]}' for k in same.sum(axis = 1)]
    return table


def load_predictions() -> tuple[pd.DataFrame, npt.NDArray[np.float64], dict[str, list[npt.NDArray[np.float64]]],
                                dict[str, str], str]:
    """D08's Nature validation and test windows, inverse dynamics (N,), and per estimator its seeds' predictions (N,)
    (NaN where it was not run); display names; the data version."""
    sys.path[:0] = [str(REPO / 'deployment'), str(REPO / 'data_processing' / 'python')]
    import analyze_d08 as d08
    from estimators import ESTIMATORS
    w, index, truth, reference = d08.load_dataset('nature')
    preds, names, version = {}, {}, ''
    for e in ESTIMATORS:
        names[e.name] = e.label
        if e.lab:                                    # test people only, Sci-Rob cohort's average mounting (D08)
            lab = np.load(d08.LAB_NATURE)
            pos = np.searchsorted(index, lab['window'])
            if not np.array_equal(index[pos], lab['window']):
                raise ValueError(f'{d08.LAB_NATURE}: windows are not D08 Nature windows')
            pred = np.full(len(w), np.nan)
            pred[pos] = d08.SCIROB_SIGN * lab['pred']
            preds[e.name] = [pred]
        else:
            preds[e.name] = []
            for run in sorted((d08.RUNS / 'd08').glob(f'{e.name}_s[0-9]')):
                d = np.load(run / 'd08_nature.npz')
                if not np.array_equal(d['rows'], index):
                    raise ValueError(f'{run}: scored on other windows than the dataset holds now; rerun score_jme.py')
                preds[e.name].append(d['pred'].astype(np.float64))
                version = str(d['data_version'])
            if not preds[e.name]:
                raise FileNotFoundError(f'no d08_nature.npz for {e.name} under {d08.RUNS / "d08"}')
    preds[REFERENCE] = [reference]
    names[REFERENCE] = 'Nature Estimator (paper, reference)'
    return w, truth, preds, names, version


def plot_labels(tables: pd.DataFrame, names: dict[str, str], e18: pd.Series, out: Path) -> None:
    """Task x estimator grid: cell colour = regime, text = R^2 (italic if near a threshold); E18's label at the left."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'ID-safe': '#287da8', 'OOD-safe': '#dd791a', 'OOD-dangerous': '#a32d2d'}     # _latent_views.CLASS_C
    r2 = tables['r2'].unstack('estimator')[list(names)]
    order = r2.mean(axis = 1).sort_values(ascending = False).index
    fig, ax = plt.subplots(figsize = (1.55 * (len(names) + 1) + 2.2, 0.36 * len(order) + 2.2))
    for i, task in enumerate(order):
        ax.add_patch(plt.Rectangle((-1.96, i - 0.46), 0.92, 0.92, color = colors[e18[task]], alpha = 0.85, lw = 0))
        for j, name in enumerate(names):
            if (name, task) in tables.index:
                row = tables.loc[(name, task)]
                ax.add_patch(plt.Rectangle((j - 0.46, i - 0.46), 0.92, 0.92, color = colors[row['label']], alpha = 0.85, lw = 0))
                ax.text(j, i, f'{row["r2"]:.2f}', ha = 'center', va = 'center', color = 'white', fontsize = 8.5,
                        style = 'italic' if row['near_boundary'] else 'normal')
    ax.set_xlim(-2.0, len(names) - 0.5)
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xticks([-1.5, *range(len(names))], ['E18 label', *[n.replace(': ', ':\n').replace(' (', '\n(') for n in names.values()]],
                  fontsize = 8)
    ax.set_yticks(range(len(order)), [t.replace('_', ' ') for t in order], fontsize = 8.5)
    ax.xaxis.tick_top()
    ax.tick_params(length = 0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.legend(handles = [plt.Rectangle((0, 0), 1, 1, color = colors[c], alpha = 0.85) for c in CLASSES],
              labels = [f'ID-safe: JME at 1.0 (R² ≥ {R2_ID:.2f})', 'OOD-safe: JME ramped down',
                        f'OOD-dangerous: exo off (R² < {R2_OFF:.2f})'],
              loc = 'upper center', bbox_to_anchor = (0.5, -0.01), ncol = 3, frameon = False, fontsize = 8.5)
    ax.set_title('Regime per JME from its own per-task hip R² (Nature validation + test people; italic: near a threshold)',
                 fontsize = 10, pad = 34)
    fig.savefig(out, dpi = 180, bbox_inches = 'tight')
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__.split('\n')[0])
    parser.add_argument('--r2-id', type = float, default = R2_ID)
    parser.add_argument('--r2-off', type = float, default = R2_OFF)
    parser.add_argument('--seed', type = int, default = SEED)
    a = parser.parse_args()
    sys.path.insert(0, str(REPO / 'ml' / 'nature'))
    import nature_data as nt
    w, truth, preds, names, version = load_predictions()
    task, subject = w['task'].astype(str).to_numpy(), w['subject'].astype(str).to_numpy()
    tables = {}
    for name, seeds in preds.items():
        scores = pd.concat([get_person_task_scores(p, truth, task, subject).assign(seed = s) for s, p in enumerate(seeds)])
        tables[name] = get_task_table(scores, np.random.default_rng(a.seed), a.r2_id, a.r2_off)
    table = pd.concat(tables, names = ['estimator'])
    table['e18_label'] = [nt.get_controller_class(t) for t in table.index.get_level_values('task')]
    RESULTS.mkdir(exist_ok = True)
    table.round(4).to_csv(RESULTS / 'e45_jme_task_scores.csv')
    labels = table['label'].unstack('estimator')[list(names)]
    labels.insert(0, 'e18_label', [nt.get_controller_class(t) for t in labels.index])
    labels.to_csv(RESULTS / 'e45_jme_regime_labels.csv')
    sha = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd = REPO, capture_output = True, text = True).stdout.strip()
    meta = {'r2_id': a.r2_id, 'r2_off': a.r2_off, 'n_boot': N_BOOT, 'seed': a.seed, 'git_sha': sha, 'data_version': version,
            'people': {n: sorted(set(subject[np.isfinite(s[0])])) for n, s in preds.items()}, 'names': names}
    (RESULTS / 'e45_meta.json').write_text(json.dumps(meta, indent = 1))
    plot_labels(table, names, labels['e18_label'], RESULTS / 'e45_jme_regime_labels.png')
    pd.set_option('display.width', 250)
    print(labels.to_string())
    print(table.groupby('estimator')['label'].value_counts().unstack(fill_value = 0)[list(CLASSES)].loc[list(names)].to_string())


if __name__ == '__main__':
    main()

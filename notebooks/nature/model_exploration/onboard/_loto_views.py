"""Readers for the leave-task-out sweep (E43, ``ml/nature/awareness/loto.py``) used by notebook 15.

Each fold ``runs_loto/<fold>/fit_s<seed>.npz`` holds the test participants' smoothed regime probabilities and u for one
fold (tasks held out of every stage that learns), its u cutoffs and its held-out tasks; ``neighbours_s<seed>.csv`` holds
where the fold's TCN-VAE latent puts each held-out task (share of its k nearest training windows per seen task).
"""
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

import _regime_classifier as rc

KINDS = ('seen', 'task', 'family')                 # nothing held out; the task alone; its whole family


def get_kind(fold: str) -> str:
    return 'seen' if fold == 'none' else fold.split('_', 1)[0]


def load_fits(root: Path, test: pd.DataFrame) -> pd.DataFrame:
    """One row per (fold, seed, test window of a task the fold scores): the 'none' fold scores every task, the other
    folds only their held-out tasks. Columns: kind, fold, seed, task, regime, u, given (the banded regime)."""
    task, regime = test['task'].astype(str).to_numpy(), test['controller_class'].astype(str).to_numpy()
    parts = []
    for path in sorted(root.glob('*/fit_s*.npz')):
        d = np.load(path)
        if not (np.array_equal(d['rec'], test['rec'].to_numpy()) and np.array_equal(d['end'], test['end'].to_numpy())):
            raise ValueError(f'{path}: its windows are not the test participants\' windows in table order')
        held = d['held_out'].tolist()
        on = np.isin(task, held) if held else np.ones(len(task), bool)
        parts.append(pd.DataFrame({'kind': get_kind(path.parent.name), 'fold': path.parent.name, 'seed': int(path.stem[-1]),
                                   'task': task[on], 'regime': regime[on], 'u': d['u'][on],
                                   'given': rc.get_banded(d['u'][on], tuple(d['cutoffs']))}))
    return pd.concat(parts, ignore_index = True)


def get_cutoffs(root: Path) -> pd.DataFrame:
    """Each fit's two u cutoffs (chosen on the validation participants without the fold's tasks)."""
    rows = [{'fold': p.parent.name, 'seed': int(p.stem[-1]), 'cutoff 1': float(np.load(p)['cutoffs'][0]),
             'cutoff 2': float(np.load(p)['cutoffs'][1])} for p in sorted(root.glob('*/fit_s*.npz'))]
    return pd.DataFrame(rows)


def get_per_task(fits: pd.DataFrame) -> pd.DataFrame:
    """Per (kind, task, seed): u quartiles and the share of windows given each regime (%); then the mean over seeds."""
    g = fits.groupby(['kind', 'task', 'regime', 'seed'])
    stats = g['u'].quantile([.25, .5, .75]).unstack().rename(columns = {.25: 'u q25', .5: 'u median', .75: 'u q75'})
    for r in rc.REGIMES:
        stats[f'given {r} (%)'] = 100 * g['given'].apply(lambda s, r = r: np.mean(s == r))
    return stats.groupby(['kind', 'task', 'regime']).mean().reset_index()


def get_auroc(positive: npt.NDArray, negative: npt.NDArray) -> float:
    """P(a positive scores above a negative), ties half."""
    neg = np.sort(negative)
    below, tied = np.searchsorted(neg, positive, 'left'), np.searchsorted(neg, positive, 'right') - np.searchsorted(neg, positive, 'left')
    return float((below.sum() + 0.5 * tied.sum()) / (len(positive) * len(neg)))


def load_neighbours(root: Path) -> pd.DataFrame:
    """Every fold's neighbour shares: fold, seed, task, neighbour, share; with kind."""
    frame = pd.concat([pd.read_csv(p) for p in sorted(root.glob('*/neighbours_s*.csv'))], ignore_index = True)
    return frame.assign(kind = frame['fold'].map(get_kind))


def get_overlap(a: pd.Series, b: pd.Series) -> float:
    """Shared mass of two neighbour distributions (indexed by neighbour task): 1 = identical, 0 = disjoint."""
    return float(pd.concat([a, b], axis = 1).fillna(0).min(axis = 1).sum())


def get_jme_per_task(path: Path, family: str = 'paper', subset: str = 'all') -> pd.DataFrame:
    """The reproduced JME's (E40, Model A) hip error per task on the test participants, mean over seeds; tasks split by
    direction in the paper (incline walk, stairs) are averaged back to one task."""
    d = pd.read_csv(path)
    d = d[(d['family'] == family) & (d['subset'] == subset) & (d['joint'] == 'hip')]
    d = d.assign(task = d['task'].str.split(':').str[0])
    return d.groupby('task')[['r2', 'rmse', 'nmae']].mean()


def get_paper_per_task(path: Path) -> pd.DataFrame:
    """The JME paper's reported hip R², RMSE and normalized MAE per dataset task (Extended Data Fig. 4a/c/e, digitized; ``#`` header lines
    say how). A paper bar covering two folders ('curb_up+curb_down') is given to both; tasks with two bars (incline
    and declined walk, stair ascent and descent, jump in place and across) are averaged."""
    d = pd.read_csv(path, comment = '#')
    d = d.assign(task = d['dataset_task'].str.split('+')).explode('task')
    return (d.groupby('task')[['hip_r2', 'hip_rmse', 'hip_nmae_pct']].mean()
            .rename(columns = {'hip_r2': 'r2', 'hip_rmse': 'rmse', 'hip_nmae_pct': 'nmae'}))

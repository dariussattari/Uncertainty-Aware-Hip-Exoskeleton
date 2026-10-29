"""Score fine-tuned B1 (D06) on this lab's exo data: pick the cell on dev, then score it once on the 16 final participants.

    .venv/bin/python deployment/analyze_finetune.py                    # dev: every GRID cell vs B1, choose the cell
    .venv/bin/python deployment/analyze_finetune.py --final ft_head_all   # the chosen cell's 3 seeds and B1's on the final 16

Rules, fixed before any fine-tuned model was scored (D06): D03's scoring (``analyze_replay``: calibrated variant, B1 and
its fine-tuned versions at t - 10, the Sci Robotics Estimator at t, Ground Truth sign from dev, only samples where every
estimator exists). A cell is (arm, tasks); its score is the mean over seeds 0-2 of the pooled dev R^2, and B1 is scored
the same way over its three seeds. The chosen cell is the one with the highest mean dev R^2. ``--final`` scores the
16 final participants (scored once in D03; this is the second and last look) for that cell and for B1.
Writes data/replay/scirob/predictions/finetune_<dev|final>_scores.csv (per seed, subject and mode).
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ml' / 'nature' / 'estimator'))
import analyze_replay as ar  # noqa: E402
from finetune_moment import ARMS, TASKS  # noqa: E402

SEEDS = (0, 1, 2)
B1 = 'hip_thigh_aug'
SCIROB = 'Sci Robotics Estimator'


def get_cells() -> list[str]:
    return [B1, *[f'ft_{arm}_{tasks}' for arm in ARMS for tasks in TASKS]]


def get_scores(cells: list[str], subjects: list[str], sign: float) -> pd.DataFrame:
    """Per cell, seed and group (pooled, mode, subject): n, R^2 and RMSE of the cell and of the Sci Robotics Estimator."""
    out = []
    for cell in cells:
        for seed in SEEDS:
            source = f'{cell}_s{seed}'
            if not all((ar.PRED / source / f'{s}.npz').exists() for s in subjects):
                raise FileNotFoundError(f'{source}: replay predictions missing under {ar.PRED / source}; pull them or run replay_reference.py')
            rows = pd.concat([ar.get_rows(s, source) for s in subjects], ignore_index = True)
            rows[['trq_est', 'moment_t', 'moment_lag']] *= sign
            rows['pooled'] = 'all'
            for by in ('pooled', 'mode', 'subject'):
                t = ar.score(rows, [by]).rename(columns = {by: 'group'}).assign(by = by, cell = cell, seed = seed)
                out.append(t.rename(columns = lambda c: c.replace('B1 calibrated ', 'model ').replace(f'{SCIROB} ', 'scirob ')))
    return pd.concat(out, ignore_index = True)


def summarize(scores: pd.DataFrame, by: str) -> pd.DataFrame:
    """Mean and SD over seeds of R^2 per cell and group, with the Sci Robotics Estimator (seed-independent) beside it."""
    s = scores[scores['by'] == by]
    table = s.groupby(['cell', 'group'])['model r2'].agg(['mean', 'std']).unstack('group')
    scirob = s.groupby('group')['scirob r2'].first()
    table.loc[SCIROB] = pd.concat({'mean': scirob, 'std': scirob * 0})
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__.split('\n')[0])
    parser.add_argument('--final', metavar = 'CELL', help = 'the cell chosen on dev, e.g. ft_head_all')
    args = parser.parse_args()
    pd.set_option('display.width', 250)
    dev = ar.get_subjects('dev')
    sign = ar.get_sign(pd.concat([ar.get_rows(s, 'reference') for s in dev]))
    subjects, cells, tag = (dev, get_cells(), 'dev') if args.final is None else (ar.get_subjects('final'), [B1, args.final], 'final')
    scores = get_scores(cells, subjects, sign)
    scores.to_csv(ar.PRED / f'finetune_{tag}_scores.csv', index = False)
    pooled = summarize(scores, 'pooled')
    print(f'{tag} participants ({len(subjects)}), pooled hip R^2, mean +- SD over seeds:')
    print(pooled.round(3).to_string())
    print('\nper mode, mean over seeds:')
    print(summarize(scores, 'mode')['mean'].round(3).to_string())
    rmse = scores[scores['by'] == 'pooled'].groupby('cell')[['model rmse', 'scirob rmse']].mean()
    print('\npooled RMSE (N m/kg), mean over seeds:')
    print(rmse.round(3).to_string())
    if args.final is None:
        ft = pooled.loc[[c for c in pooled.index if c.startswith('ft_')], ('mean', 'all')]
        print(f'\nchosen on dev (highest mean pooled R^2): {ft.idxmax()} ({ft.max():.3f}; B1 {pooled.loc[B1, ("mean", "all")]:.3f})')


if __name__ == '__main__':
    main()

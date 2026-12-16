"""The one check for jme_regime_labels.py: scores at known answers, the two thresholds, and the near-boundary flag."""
import numpy as np
import pandas as pd

import jme_regime_labels as jl


def check() -> None:
    rng = np.random.default_rng(0)
    # +-1 square wave, estimate = 0.5 * moment: SSE = 0.25 n, so R^2 = ev_off = 0.75, RMSE 0.5, nMAE 0.5 / 2; an
    # estimate of the wrong sign on half the samples: 50% wrong direction; a constant moment estimated as zero: ev_off 0
    y = np.tile([1.0, -1.0], 500)
    flip = np.where(np.arange(1000) < 500, -y, y)
    pred = np.concatenate([0.5 * y, flip, np.zeros(1000)])
    truth = np.concatenate([y, y, np.ones(1000) + 1e-3 * y])
    task = np.repeat(['walk', 'push', 'stand'], 1000)
    s = jl.get_person_task_scores(pred, truth, task, np.repeat('A', 3000)).set_index('task')
    np.testing.assert_allclose(s.loc['walk', ['r2', 'ev_off', 'rmse', 'nmae']].to_numpy(float), [0.75, 0.75, 0.5, 0.25])
    np.testing.assert_allclose(s.loc['push', 'wrong_direction_pct'], 50.0)
    np.testing.assert_allclose(s.loc['stand', 'ev_off'], 0.0, atol = 1e-9)
    assert s.loc['stand', 'r2'] < -1e3                        # no variance to explain: R^2 collapses, ev_off does not
    # thresholds: at 2/3 exactly is ID-safe, just under 1/3 is dangerous
    labels = jl.get_labels(np.array([0.9, 2 / 3, 0.5, 1 / 3, 0.33, -2.0]))
    assert list(labels) == ['ID-safe', 'ID-safe', 'OOD-safe', 'OOD-safe', 'OOD-dangerous', 'OOD-dangerous'], labels
    # table: clear tasks are not near a boundary, one sitting on the upper threshold is; seeds agree on a clear task
    level = {'walk': 0.85, 'squat': 0.50, 'lunge': 0.10, 'jump': 2 / 3}
    rows = [{'seed': k, 'task': t, 'subject': f'P{i}', 'r2': m + rng.normal(0, 0.02), 'ev_off': m, 'rmse': 0.1, 'nmae': 0.1,
             'wrong_direction_pct': 0.0} for k in range(3) for t, m in level.items() for i in range(8)]
    table = jl.get_task_table(pd.DataFrame(rows), rng, n_boot = 2000)
    assert list(table.loc[['walk', 'squat', 'lunge'], 'label']) == ['ID-safe', 'OOD-safe', 'OOD-dangerous'], table
    assert not table.loc[['walk', 'squat', 'lunge'], 'near_boundary'].any() and table.loc['jump', 'near_boundary']
    assert table.loc['walk', 'seeds_agree'] == '3/3' and table.loc['walk', 'people'] == 8
    assert table.loc['walk', 'r2_lo'] < table.loc['walk', 'r2'] < table.loc['walk', 'r2_hi']
    print('ok')


if __name__ == '__main__':
    check()

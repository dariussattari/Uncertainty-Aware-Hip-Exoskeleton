"""Figures for D06 (B1 fine-tuned on Sci-Rob exo data): the dev trade-off, the final participants per mode, the Nature test
tasks, and example traces.

    .venv/bin/python deployment/plot_finetune.py          # after analyze_finetune.py (dev and --final ft_full_all)

Reads analyze_finetune's score tables (D03's scoring rules), each run's summary.json (Nature validation R^2 at the
chosen epoch) and preds_test.npz (Nature Phase 3 test windows, scored as plot_nature does). Writes
deployment/docs/figures/D06_*.png. Colors: D03's validated trio (B1 blue, the dataset's own estimator orange, fine-tuned
B1 aqua).
"""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'deployment'))
import analyze_replay as ar  # noqa: E402
import plot_nature as pn  # noqa: E402
from plot_replay import INK, MODE_NAMES, MUTED, SURFACE, save  # noqa: E402
import scirob_replay as sr  # noqa: E402

RUNS = REPO / 'ml' / 'nature' / 'estimator' / 'runs'
CHOSEN = 'ft_full_all'
B1, FT, REF = '#2a78d6', '#1baf7a', '#eb6834'
ARM_NAMES = {'head': 'head only', 'first': 'first block + head', 'full': 'all weights + Nature rehearsal'}


def get_nature_val(cell: str) -> list[float]:
    """Nature validation hip R^2 of each seed at its chosen epoch (B1: its own training summary)."""
    key = 'val_hip_r2' if cell == 'hip_thigh_aug' else 'nature_val_hip_r2'
    return [json.loads((RUNS / f'{cell}_s{s}' / 'summary.json').read_text())[key] for s in (0, 1, 2)]


def plot_tradeoff(dev: pd.DataFrame) -> None:
    """Each cell: dev R^2 (Sci-Rob exo) against Nature validation R^2 (forgetting), mean +- SD over seeds."""
    pooled = dev[dev['by'] == 'pooled']
    fig, ax = plt.subplots(figsize = (7.2, 4.4))
    for cell, g in pooled.groupby('cell'):
        y, x = g['model r2'].to_numpy(), np.array(get_nature_val(cell))
        color = B1 if cell == 'hip_thigh_aug' else FT
        marker = 'o' if cell == 'hip_thigh_aug' or cell.endswith('_all') else 's'
        ax.errorbar(x.mean(), y.mean(), xerr = x.std(ddof = 1), yerr = y.std(ddof = 1), fmt = marker, ms = 8, color = color,
                    mec = SURFACE, mew = 1.5, elinewidth = 1, capsize = 0, zorder = 3)
        label = 'B1 (no fine-tuning)' if cell == 'hip_thigh_aug' else \
            f"{ARM_NAMES[cell.split('_')[1]]}, {'all modes' if cell.endswith('_all') else 'level walking only'}"
        offset, ha = {'hip_thigh_aug': ((-9, 4), 'right'), 'ft_head_lg': ((-9, -10), 'right'), 'ft_first_lg': ((-9, -10), 'right'),
                      'ft_full_lg': ((-9, 6), 'right')}.get(cell, ((9, -3), 'left'))
        ax.annotate(label, (x.mean(), y.mean()), xytext = offset, textcoords = 'offset points', ha = ha, fontsize = 7.5, color = INK)
    scirob = pooled['scirob r2'].iloc[0]
    ax.axhline(scirob, color = REF, lw = 1.4, ls = '--', zorder = 2)
    ax.annotate(f'Sci Robotics Estimator on dev ({scirob:.2f})', (0.02, scirob), xycoords = ('axes fraction', 'data'),
                xytext = (0, 3), textcoords = 'offset points', fontsize = 7.5, color = MUTED)
    ax.set_xlabel('Nature validation hip R² (forgetting: lower = forgot Nature)')
    ax.set_ylabel('Sci-Rob exo dev hip R² (4 people)')
    ax.set_xlim(0.3, 0.86)
    ax.set_title('Dev: only all-weights fine-tuning with Nature rehearsal gains on this exo\nwithout forgetting Nature '
                 '(circles: all modes; squares: level walking only; bars: SD over 3 seeds)', loc = 'left', fontsize = 9,
                 fontweight = 'bold', color = INK)
    save(fig, 'D06_dev_tradeoff.png')


def plot_final_modes(final: pd.DataFrame) -> None:
    """Grouped bars per mode on the 16 final participants: B1, fine-tuned B1 (means over seeds), Sci Robotics Estimator."""
    s = final[final['by'] == 'mode']
    table = s.groupby(['group', 'cell'])['model r2'].mean().unstack('cell')
    table['scirob'] = s.groupby('group')['scirob r2'].first()
    n = s.groupby('group')['n'].first()
    modes = [m for m in ('LG', 'RA', 'RD', 'SA', 'SD', 'ST', 'TR') if m in table.index]
    series = [('B1', 'hip_thigh_aug', B1), ('Fine-tuned B1', CHOSEN, FT), ('Sci Robotics Estimator', 'scirob', REF)]
    fig, ax = plt.subplots(figsize = (8.6, 3.6))
    width = 0.26
    for i, (name, col, color) in enumerate(series):
        x = np.arange(len(modes)) + (i - 1) * width
        values = table.loc[modes, col].to_numpy()
        ax.bar(x, values, width - 0.02, color = color, label = name, zorder = 3)
        for xi, v in zip(x, values):
            ax.annotate(f'{v:.2f}', (xi, v), xytext = (0, 2 if v >= 0 else -9), textcoords = 'offset points', ha = 'center',
                        fontsize = 6.5, color = MUTED)
    ax.axhline(0, color = MUTED, lw = 0.8)
    ax.set_ylim(max(-0.6, float(table.loc[modes].min().min()) - 0.1), 1)
    ax.set_xticks(range(len(modes)), [f'{MODE_NAMES[m]}\nn={int(n[m]):,}' for m in modes], fontsize = 7.5)
    ax.set_ylabel('Hip moment R² vs Ground Truth')
    pooled = final[final['by'] == 'pooled'].groupby('cell')['model r2'].mean()
    ax.legend(loc = 'upper left', bbox_to_anchor = (1.01, 1), fontsize = 8,
              title = f"pooled: B1 {pooled['hip_thigh_aug']:.2f}, fine-tuned {pooled[CHOSEN]:.2f},\n"
                      f"Sci Robotics Est. {final[final['by'] == 'pooled']['scirob r2'].iloc[0]:.2f}", title_fontsize = 7.5)
    ax.set_title('Sci-Rob exo, 16 final participants (second look): fine-tuning closes most of the gap, most on stairs\n'
                 '(standing clipped at −0.6: little moment variance, R² unstable)', loc = 'left', fontsize = 9,
                 fontweight = 'bold', color = INK)
    save(fig, 'D06_final_r2_per_mode.png')


def get_nature_tasks() -> pd.DataFrame:
    """Per Nature Phase 3 test task: pooled-window R^2 of B1 and fine-tuned B1 (mean over seeds) and the Nature Estimator."""
    rows = []
    for cell, name in (('hip_thigh_aug', 'B1'), (CHOSEN, 'Fine-tuned B1')):
        for seed in (0, 1, 2):
            df = pn.load(RUNS / f'{cell}_s{seed}')
            for task, g in df.groupby('task'):
                rows.append({'task': task, 'model': name, 'seed': seed, 'r2': pn.get_r2(g['b1'].to_numpy(), g['truth'].to_numpy()),
                             'nature': pn.get_r2(g['nature'].to_numpy(), g['truth'].to_numpy()), 'trained': bool(g['paper_train'].iloc[0])})
    r = pd.DataFrame(rows)
    table = r.groupby(['task', 'model'])['r2'].mean().unstack('model')
    table['Nature Estimator'] = r.groupby('task')['nature'].first()
    table['trained'] = r.groupby('task')['trained'].first()
    return table.sort_values('Fine-tuned B1')


def plot_nature_tasks(table: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize = (7.6, 7.6))
    y = np.arange(len(table))
    h = 0.27
    for i, (name, color) in enumerate((('B1', B1), ('Fine-tuned B1', FT), ('Nature Estimator', REF))):
        ax.barh(y + (1 - i) * h, table[name], h - 0.02, color = color, label = name, zorder = 3)
    ax.set_yticks(y, [f"{t.replace('_', ' ')}{'' if tr else ' *'}" for t, tr in zip(table.index, table['trained'])], fontsize = 7.5)
    ax.axvline(0, color = MUTED, lw = 0.8)
    ax.set_xlim(min(0.0, float(table[['B1', 'Fine-tuned B1', 'Nature Estimator']].min().min()) - 0.05), 1)
    ax.set_xlabel('Hip moment R² vs Ground Truth (windows pooled per task; B1 models: mean of 3 seeds)')
    ax.grid(axis = 'y', visible = False)
    ax.legend(loc = 'upper left', bbox_to_anchor = (1.01, 1.0), fontsize = 8)
    ax.annotate('* task not in B1\'s training set', (0.0, -0.1), xycoords = 'axes fraction', fontsize = 7.5, color = MUTED)
    ax.set_title('Nature data (Phase 3 test participants): fine-tuning costs a little on Nature', loc = 'left', fontsize = 9.5,
                 fontweight = 'bold', color = INK)
    save(fig, 'D06_nature_r2_per_task.png')


def plot_traces(subject: str, sign: float) -> None:
    """Level walking and stair descent, left leg, seed 2: Ground Truth vs B1, fine-tuned B1 and the Sci Robotics Estimator."""
    data = np.load(sr.OUT / f'{subject}.npz')
    preds = {name: np.load(ar.PRED / f'{cell}_s2' / f'{subject}.npz')['pred_calibrated'][:, 0]
             for name, cell in (('B1', 'hip_thigh_aug'), ('Fine-tuned B1', CHOSEN))}
    fig, axes = plt.subplots(1, 2, figsize = (9.6, 3.2), sharey = True)
    for ax, mode in zip(axes, ('LG', 'SD')):
        trials = np.flatnonzero(data['mode'] == mode)
        cover = [np.isfinite(data['moment'][data['start'][k]:data['start'][k] + data['length'][k], 0]).mean() for k in trials]
        k = trials[int(np.argmax(cover))]                                     # the trial with the most ground truth
        s, n = int(data['start'][k]), int(data['length'][k])
        moment = sign * data['moment'][s:s + n, 0]
        ok = np.flatnonzero(np.isfinite(moment) & np.isfinite(preds['B1'][s:s + n]))
        a = ok[0] + 10 if len(ok) else 300
        span = slice(a, min(a + 4 * sr.nt.RATE_HZ, n))                         # 4 s
        t = np.arange(n)[span] / sr.nt.RATE_HZ
        lagged = np.r_[np.full(ar.LAG, np.nan), moment[:-ar.LAG]]           # the models at t estimate the moment at t - 10
        ax.plot(t, lagged[span], color = INK, lw = 2.2, label = 'Ground Truth (inverse dynamics), t − 50 ms')
        for name, color in (('B1', B1), ('Fine-tuned B1', FT)):
            yy = preds[name][s:s + n][span]
            ax.plot(t[np.isfinite(yy)], yy[np.isfinite(yy)], color = color, lw = 1.6, label = name)
        ax.plot(t, sign * data['trq_est'][s:s + n, 0][span], color = REF, lw = 1.6, label = 'Sci Robotics Estimator (t)')
        ax.set_title(f'{MODE_NAMES[mode].replace(chr(10), " ")}, {subject} left leg\n{data["trial"][k]}', loc = 'left',
                     fontsize = 8.5, color = INK)
        ax.set_xlabel('Time in trial (s)')
    axes[0].set_ylabel('Hip moment (N·m/kg, flexion +)')
    axes[1].legend(fontsize = 7.5, loc = 'upper left', bbox_to_anchor = (1.01, 1))
    fig.suptitle(f'Example traces, final participant {subject} (seed 2)', x = 0.01, ha = 'left', fontsize = 9.5,
                 fontweight = 'bold', color = INK)
    fig.tight_layout()
    save(fig, 'D06_final_example_traces.png')


def main() -> None:
    dev = pd.read_csv(ar.PRED / 'finetune_dev_scores.csv')
    final = pd.read_csv(ar.PRED / 'finetune_final_scores.csv')
    sign = ar.get_sign(pd.concat([ar.get_rows(s, 'reference') for s in ar.get_subjects('dev')]))
    plot_tradeoff(dev)
    plot_final_modes(final)
    table = get_nature_tasks()
    print(table.round(3).to_string())
    plot_nature_tasks(table)
    plot_traces('AB16', sign)


if __name__ == '__main__':
    main()

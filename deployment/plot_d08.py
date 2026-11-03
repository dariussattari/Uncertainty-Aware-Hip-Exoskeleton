"""Figures for D08 (joint-moment estimator dataset, sensor and perturbation ablation), from analyze_d08.py's tables.

    .venv/bin/python deployment/plot_d08.py

D08_val_ranking.png    every model's Sci-Rob validation walking RMSE (the selection rule), short list marked; the Lab Model
                       as a line at its test RMSE (it trained on the validation people)
D08_cross_dataset.png  test walking RMSE on Sci-Rob against Nature, every model (the cross-dataset view)
D08_scirob_modes.png   Sci-Rob test RMSE per mode: the short list, the Lab Model and the Sci Robotics Estimator
D08_gain.png           Sci-Rob test walking gain and peak ratios (undershoot below 1)

Colors by training family: Nature blue, Sci-Rob purple, fine-tuned aqua (D06's), the study estimators orange, the Lab
Model magenta. Filled markers: trained with IMU-fit randomization; open: without.
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'deployment'))
from plot_replay import INK, MODE_NAMES, MUTED, save  # noqa: E402

RESULTS = REPO / 'deployment' / 'results'
COLORS = {'nature': '#2a78d6', 'scirob': '#7a4fd0', 'ft': '#1baf7a', 'reference': '#eb6834', 'Lab Model': '#c23b6b'}
MODES = ('LG', 'RA', 'RD', 'SA', 'SD', 'ST', 'TR')
SENSORS = {'hip_thigh_pelvis': 'hip + thigh + pelvis', 'bilateral': 'both legs', 'hip_thigh': 'hip + thigh'}


def get_label(model: str) -> str:
    """Readable model name: family, sensors, perturbation."""
    if get_family(model) == 'reference':
        return model
    family = {'nature': 'Nature', 'scirob': 'Sci-Rob', 'ft': 'Nature → Sci-Rob'}[model.split('_')[0]]
    base = model.split(' (')[0]
    sensors = next(v for k, v in SENSORS.items() if k in base)
    note = ' (B1)' if model.endswith('(B1)') else ' (B0)' if model.endswith('(B0)') else ''
    return f'{family}: {sensors}{", perturbed" if "_aug" in base else ""}{note}'


def get_family(model: str) -> str:
    return 'reference' if model in ('Nature Estimator', 'Sci Robotics Estimator', 'Lab Model', 'D06 ft_full_all') else model.split('_')[0]


def get_color(model: str) -> str:
    return COLORS['Lab Model'] if model == 'Lab Model' else COLORS[get_family(model)]


def is_perturbed(model: str) -> bool:
    return '_aug' in model or model.startswith('ft_hip_thigh_aug')


def plot_ranking(sel: pd.DataFrame, lab_test_walk: float | None) -> None:
    """Validation ranking; the Lab Model, trained on the validation people, is marked at its test RMSE instead."""
    sel = sel.sort_values('val_walk_rmse', ascending = False)
    fig, ax = plt.subplots(figsize = (7.5, 0.28 * len(sel) + 1.2))
    y = np.arange(len(sel))
    ax.barh(y, sel['val_walk_rmse'], xerr = sel['val_walk_rmse_sd'], color = [get_color(m) for m in sel['model']],
            alpha = 0.9, error_kw = {'ecolor': MUTED, 'lw': 0.8}, zorder = 3)
    ax.set_yticks(y, [('★ ' if s else '') + get_label(m) for m, s in zip(sel['model'], sel['short_list'])], fontsize = 7.5)
    best = sel['val_walk_rmse'].min()
    ax.axvline(1.1 * best, color = MUTED, lw = 0.8, ls = ':')
    ax.annotate('best + 10%', (1.1 * best, len(sel) - 0.4), fontsize = 7, color = MUTED, ha = 'left')
    if lab_test_walk is not None:                 # not on validation: the lab trained it on AB12 / AB15 / AB19 / AB22
        ax.axvline(lab_test_walk, color = COLORS['Lab Model'], lw = 1.4, ls = '--', zorder = 4)
        ax.annotate(f'Lab Model = Sci-Rob (lab-trained): hip + thigh + pelvis\n{lab_test_walk:.3f} on the test people (AB25–AB34); '
                    'it trained on\nthe validation people, so it has no fair validation score', (lab_test_walk + 0.004, len(sel) - 1.6),
                    fontsize = 7, color = COLORS['Lab Model'], ha = 'left', va = 'top', zorder = 5,
                    bbox = {'boxstyle': 'round,pad=0.3', 'fc': 'white', 'ec': COLORS['Lab Model'], 'lw': 0.6})
    ax.set_xlabel('Sci-Rob validation, level walking: hip RMSE (N·m/kg), mean ± SD over 3 seeds')
    ax.set_title('Selection rule: ★ = short list (best per family, or within 10% of the best)', loc = 'left', fontsize = 9.5,
                 fontweight = 'bold', color = INK)
    save(fig, 'D08_val_ranking.png')


def plot_cross(m: pd.DataFrame) -> None:
    walk = m.query("split == 'test' and task == 'walk'")
    sr = walk[walk['dataset'] == 'scirob'].set_index('model')
    na = walk[walk['dataset'] == 'nature'].set_index('model')
    fig, ax = plt.subplots(figsize = (7.2, 5.4))
    for model in sr.index.intersection(na.index):
        c = get_color(model)
        ax.errorbar(sr.loc[model, 'rmse_mean'], na.loc[model, 'rmse_mean'], xerr = sr.loc[model, 'rmse_std'],
                    yerr = na.loc[model, 'rmse_std'], fmt = 'o', ms = 7, color = c, mfc = c if is_perturbed(model) else 'white',
                    mew = 1.5, capsize = 2, lw = 0.8, zorder = 3)
        ax.annotate(get_label(model).replace('Nature → Sci-Rob', 'FT'), (sr.loc[model, 'rmse_mean'], na.loc[model, 'rmse_mean']),
                    xytext = (5, 3), textcoords = 'offset points', fontsize = 6.5, color = INK)
    if 'Sci Robotics Estimator' in sr.index:
        ax.axvline(sr.loc['Sci Robotics Estimator', 'rmse_mean'], color = COLORS['reference'], ls = '--', lw = 1.2)
        ax.annotate('Sci Robotics Estimator', (sr.loc['Sci Robotics Estimator', 'rmse_mean'], ax.get_ylim()[1]), fontsize = 7,
                    color = COLORS['reference'], rotation = 90, va = 'top', ha = 'right')
    if 'Nature Estimator' in na.index:
        ax.axhline(na.loc['Nature Estimator', 'rmse_mean'], color = COLORS['reference'], ls = '--', lw = 1.2)
        ax.annotate('Nature Estimator', (ax.get_xlim()[1], na.loc['Nature Estimator', 'rmse_mean']), fontsize = 7,
                    color = COLORS['reference'], ha = 'right', va = 'bottom')
    ax.set_xlabel('Sci-Rob test (AB25–AB34), level walking: hip RMSE (N·m/kg)')
    ax.set_ylabel('Nature test (4 people), normal walking: hip RMSE (N·m/kg)')
    ax.set_title('Cross-dataset RMSE: lower-left is better on both\nfilled = trained with IMU-fit randomization, open = without',
                 loc = 'left', fontsize = 9.5, fontweight = 'bold', color = INK)
    save(fig, 'D08_cross_dataset.png')


def plot_modes(m: pd.DataFrame, models: list[str]) -> None:
    t = m.query("dataset == 'scirob' and split == 'test'").set_index(['model', 'task'])
    modes = [x for x in MODES if any((mm, x) in t.index for mm in models)]
    fig, ax = plt.subplots(figsize = (9, 3.8))
    width = 0.8 / len(models)
    x = np.arange(len(modes))
    for i, model in enumerate(models):
        vals = [t.loc[(model, md), 'rmse_mean'] if (model, md) in t.index else np.nan for md in modes]
        errs = [t.loc[(model, md), 'rmse_std'] if (model, md) in t.index else 0 for md in modes]
        ax.bar(x + (i - (len(models) - 1) / 2) * width, vals, width * 0.95, yerr = errs, color = get_color(model),
               alpha = 1.0 if i % 2 == 0 or get_family(model) == 'reference' else 0.65, label = get_label(model),
               error_kw = {'ecolor': MUTED, 'lw': 0.7}, zorder = 3)
    ax.set_xticks(x, [MODE_NAMES[md] for md in modes])
    ax.set_ylabel('hip RMSE (N·m/kg)')
    ax.legend(fontsize = 7, frameon = False, ncol = 2, loc = 'upper left')
    ax.set_title('Sci-Rob test participants (AB25–AB34) by mode: short list, Lab Model, Sci Robotics Estimator', loc = 'left',
                 fontsize = 9.5, fontweight = 'bold', color = INK)
    save(fig, 'D08_scirob_modes.png')


def plot_gain(m: pd.DataFrame, models: list[str]) -> None:
    t = m.query("dataset == 'scirob' and split == 'test' and task == 'walk'").set_index('model').loc[models]
    fig, axes = plt.subplots(1, 3, figsize = (10, 0.35 * len(models) + 1.4), sharey = True)
    y = np.arange(len(models))
    for ax, (col, title) in zip(axes, (('gain', 'gain (slope on inverse dynamics)'), ('peak_flex_ratio', 'flexion peak ratio'),
                                       ('peak_ext_ratio', 'extension peak ratio'))):
        ax.barh(y, t[f'{col}_mean'], xerr = t[f'{col}_std'].fillna(0), color = [get_color(mm) for mm in models],
                error_kw = {'ecolor': MUTED, 'lw': 0.7}, zorder = 3)
        ax.axvline(1, color = INK, lw = 0.9)
        ax.set_xlim(0.5, 1.2)
        ax.set_xlabel(title, fontsize = 8)
    axes[0].set_yticks(y, [get_label(mm) for mm in models], fontsize = 7.5)
    fig.suptitle('Sci-Rob test, level walking: below 1 = the estimate undershoots inverse dynamics', x = 0.02, ha = 'left',
                 fontsize = 9.5, fontweight = 'bold', color = INK)
    save(fig, 'D08_gain.png')


def main() -> None:
    m = pd.read_csv(RESULTS / 'd08_metrics.csv')
    sel = pd.read_csv(RESULTS / 'd08_selection.csv')
    lab = m.query("model == 'Lab Model' and dataset == 'scirob' and split == 'test' and task == 'walk'")['rmse_mean']
    plot_ranking(sel, float(lab.iloc[0]) if len(lab) else None)
    plot_cross(m)
    short = list(sel.loc[sel['short_list'], 'model'])
    refs = [r for r in ('Lab Model', 'Sci Robotics Estimator') if r in set(m['model'])]
    plot_modes(m, short + refs)
    plot_gain(m, short + refs)


if __name__ == '__main__':
    main()

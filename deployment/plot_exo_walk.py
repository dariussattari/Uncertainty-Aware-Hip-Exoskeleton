"""D09 figures: the lab-exo recording through the D08 short list (hip angles and right-leg estimates, segments
shaded), and with --compare every runnable D08 short-list model against the Lab Model and each other (laptop only).

    python deployment/plot_exo_walk.py data/exo_walk/2026-11-05 [--source laptop] [--compare]
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import numpy.typing as npt  # noqa: E402
from scipy.signal import butter, find_peaks, lfilter, lfilter_zi  # noqa: E402

FAMILIES = {'scirob_bilateral': ('#2a78d6', 'scirob_bilateral'), 'ft_nature_bilateral_aug': ('#eb6834', 'ft_nature_bilateral_aug')}
LEGS = {0: ('#2a78d6', 'left'), 1: ('#eb6834', 'right')}
INK, MUTED, GRID, BAND = '#2b2b29', '#6b6a63', '#e4e3df', '#efeeea'
FIG = Path(__file__).resolve().parent / 'docs' / 'figures'
# every short-listed D08 model this firmware can feed (no pelvis IMU), then the Lab Model: (color, line, label)
MODELS = {'ft_nature_bilateral_aug': ('#eb6834', '-', 'Nature → Sci-Rob: both legs, perturbed'),
          'scirob_bilateral': ('#2a78d6', '-', 'Sci-Rob: both legs'),
          'scirob_hip_thigh': ('#1baf7a', '-', 'Sci-Rob: hip + thigh'),
          'nature_bilateral_aug': ('#eda100', '-', 'Nature: both legs, perturbed'),
          'lab_model': ('#2b2b29', '-', 'Lab Model, as deployed'),
          'lab_model_angle_flipped': ('#2b2b29', (0, (3, 2)), 'Lab Model, hip angle sign flipped')}


def load_predictions(session: Path, source: str) -> tuple[np.ndarray, dict[str, list[np.ndarray]]]:
    """Time (N,) s and, per family, each seed's (N, 2) prediction."""
    preds: dict[str, list[np.ndarray]] = {f: [] for f in FAMILIES}
    t = None
    for f in sorted((session / 'predictions' / source).glob('*.npz')):
        d = np.load(f)
        family = next(k for k in FAMILIES if f.stem.split('__')[-1].startswith(k))
        preds[family].append(d['pred'])
        t = d['t_s']
    return t, preds


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__.split('\n')[0])
    parser.add_argument('session', type = Path)
    parser.add_argument('--source', default = 'laptop')
    parser.add_argument('--compare', action = 'store_true', help = 'the model comparison figure instead (laptop)')
    args = parser.parse_args()
    if args.compare:
        plot_comparison(args.session)
        return
    notes = json.loads((args.session / 'annotations.json').read_text())
    conv = np.load(next((args.session / 'converted').glob('*.npz')))
    t, preds = load_predictions(args.session, args.source)
    fig, axes = plt.subplots(2, 1, figsize = (11, 5.6), sharex = True, height_ratios = [1, 1.4])
    for ax in axes:
        for seg in notes['segments']:
            if seg['label'] in ('walk', 'squat'):
                ax.axvspan(seg['start_s'], seg['end_s'], color = BAND, zorder = 0, lw = 0)
        ax.grid(axis = 'y', color = GRID, lw = 0.8)
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_color(MUTED)
        ax.tick_params(colors = MUTED, labelsize = 9)
    for leg, (color, name) in LEGS.items():
        axes[0].plot(conv['t_s'], conv['x_calibrated'][:, leg, 0], color = color, lw = 1.2, label = f'{name} hip')
    axes[0].set_ylabel('hip angle (deg)\nflexion negative', color = INK, fontsize = 9)
    axes[0].legend(frameon = False, fontsize = 9, loc = 'lower left', ncols = 2)
    for seg in notes['segments']:
        axes[0].text((seg['start_s'] + seg['end_s']) / 2, axes[0].get_ylim()[1], seg['label'], ha = 'center', va = 'bottom',
                     fontsize = 9, color = MUTED)
    for family, (color, name) in FAMILIES.items():
        seeds = np.stack(preds[family])[:, :, 1]                                   # (S, N) right leg
        ok = np.isfinite(seeds[0])
        for s in seeds:
            axes[1].plot(t[ok], s[ok], color = color, lw = 0.6, alpha = 0.35)
        axes[1].plot(t[ok], seeds[:, ok].mean(0), color = color, lw = 1.6, label = f'{name} (mean of {len(seeds)} seeds)')
    axes[1].axhline(0, color = MUTED, lw = 0.8)
    axes[1].set_ylabel('right hip moment estimate (N·m/kg)\nflexion positive', color = INK, fontsize = 9)
    axes[1].set_xlabel('time after power-on (s)', color = INK, fontsize = 9)
    axes[1].legend(frameon = False, fontsize = 9, loc = 'lower left')
    fig.suptitle(f'Lab exo, zero torque, {Path(notes["recording"]).stem}: D08 short list ({args.source})', color = INK,
                 fontsize = 11, x = 0.01, ha = 'left')
    fig.tight_layout()
    FIG.mkdir(parents = True, exist_ok = True)
    out = FIG / f'D09_exo_walk_{args.source}.png'
    fig.savefig(out, dpi = 150, facecolor = 'white')
    print(out)


def get_filtered(pred: npt.NDArray) -> npt.NDArray:
    """main.py's output filter (2nd-order Butterworth, 6 Hz, at the 100 Hz tick rate, seeded on the first value) per
    leg on the ticks of a (N, 2) prediction; NaN elsewhere."""
    b, a = butter(2, 6.0, fs = 100)
    ticks = np.flatnonzero(np.isfinite(pred[:, 0]))
    out = np.full(pred.shape, np.nan)
    for leg in range(2):
        v = pred[ticks, leg].astype(np.float64)
        out[ticks, leg] = lfilter(b, a, v, zi = lfilter_zi(b, a) * v[0])[0]
    return out


def load_models(session: Path) -> tuple[npt.NDArray, dict[str, npt.NDArray]]:
    """Time (N,) s and, per model, every seed's output-filtered prediction (S, N, 2), from predictions/laptop."""
    preds: dict[str, list[npt.NDArray]] = {m: [] for m in MODELS}
    t = None
    for f in sorted((session / 'predictions' / 'laptop').glob('*.npz')):
        run = f.stem.split('__')[-1]
        model = run if run in MODELS else run.rsplit('_s', 1)[0]
        if model in MODELS:
            d = np.load(f)
            preds[model].append(get_filtered(d['pred']))
            t = d['t_s']
    return t, {m: np.stack(p) for m, p in preds.items() if p}


def get_strides(angle_deg: npt.NDArray, t: npt.NDArray, window: tuple[float, float]) -> list[tuple[int, int]]:
    """Stride bounds (sample indices) per leg's peak hip flexion (the angle's minima: flexion-negative) inside the
    walking window: peaks at least 0.8 s apart and 8 deg prominent."""
    inside = np.flatnonzero((t >= window[0]) & (t < window[1]))
    peaks, _ = find_peaks(-angle_deg[inside], distance = 160, prominence = 8)
    return list(zip(inside[peaks[:-1]], inside[peaks[1:]]))


def get_summary(t: npt.NDArray, angle: npt.NDArray, preds: dict[str, npt.NDArray], notes: dict) -> dict[str, dict]:
    """Per model and seed: median per-stride peak flexion and extension on walking (both legs), mean over the squats,
    mean over the standing bouts; and each model's (mean over seeds) RMS difference to every other on walk + squats."""
    seg = {s['label']: (s['start_s'], s['end_s']) for s in notes['segments'] if s['label'] in ('walk', 'squat')}
    stand = np.zeros(len(t), bool)
    for s in notes['segments']:
        stand |= (s['label'] == 'stand') & (t >= s['start_s']) & (t < s['end_s'])
    strides = {leg: get_strides(angle[:, leg], t, seg['walk']) for leg in range(2)}
    squat = (t >= seg['squat'][0]) & (t < seg['squat'][1])
    active = squat | ((t >= seg['walk'][0]) & (t < seg['walk'][1]))
    out = {}
    for m, p in preds.items():
        flex = [[np.nanmax(s[a:b, leg]) for leg in range(2) for a, b in strides[leg]] for s in p]   # (S, strides)
        ext = [[np.nanmin(s[a:b, leg]) for leg in range(2) for a, b in strides[leg]] for s in p]
        mean = p.mean(axis = 0)                                                          # (N, 2) over seeds, NaN off-tick
        out[m] = {'flex': np.median(flex, axis = 1), 'ext': np.median(ext, axis = 1),
                  'squat': np.nanmean(p[:, squat], axis = (1, 2)), 'stand': np.nanmean(p[:, stand], axis = (1, 2)),
                  'rms_to': {o: float(np.sqrt(np.nanmean((mean[active] - q.mean(0)[active]) ** 2)))
                             for o, q in preds.items()},
                  'n_strides': len(flex[0])}
    return out


def plot_comparison(session: Path) -> None:
    """Walk and squat traces of every model (right leg, mean over seeds), per-stride peaks and squat level per seed,
    and the pairwise RMS difference."""
    notes = json.loads((session / 'annotations.json').read_text())
    conv = np.load(next((session / 'converted').glob('*.npz')))
    t, preds = load_models(session)
    if not np.allclose(t, conv['t_s']):
        raise ValueError('predictions and the converted recording are on different time grids')
    angle = conv['x_calibrated'][:, :, 0]                                                # (N, 2) deg, flexion-negative
    summary = get_summary(t, angle, preds, notes)
    seg = {s['label']: (s['start_s'], s['end_s']) for s in notes['segments'] if s['label'] in ('walk', 'squat')}
    fig = plt.figure(figsize = (12, 9.5))
    grid = fig.add_gridspec(3, 2, height_ratios = [1, 1, 1.15], hspace = 0.4, wspace = 0.28, top = 0.9)
    trace_axes = [fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, :])]
    ax_peak, ax_rms = fig.add_subplot(grid[2, 0]), fig.add_subplot(grid[2, 1])
    for ax, (label, (a, b)) in zip(trace_axes, seg.items()):
        win = (t >= a) & (t < b)
        for m, p in preds.items():
            color, ls, name = MODELS[m]
            mean = p[:, :, 1].mean(axis = 0)
            ok = win & np.isfinite(mean)
            ax.plot(t[ok], mean[ok], color = color, ls = ls, lw = 1.5 if m.startswith('lab') else 1.2, label = name)
        ax.axhline(0, color = MUTED, lw = 0.8)
        ax.set_xlim(a, b)
        ax.set_ylabel('right hip moment (N·m/kg)\nflexion positive', color = INK, fontsize = 9)
        ax.set_title(f'{label} ({a:.0f}–{b:.0f} s), mean over seeds, 6 Hz output filter', loc = 'left', color = INK, fontsize = 10)
    fig.legend(*trace_axes[0].get_legend_handles_labels(), frameon = False, fontsize = 8.5, ncols = 3, loc = 'upper left',
               bbox_to_anchor = (0.01, 0.965))
    trace_axes[1].set_xlabel('time after power-on (s)', color = INK, fontsize = 9)
    names = list(preds)
    for i, m in enumerate(names):
        color, _, _ = MODELS[m]
        s = summary[m]
        for key, marker in (('flex', 'o'), ('ext', 'o'), ('squat', 'D')):
            ax_peak.scatter(s[key], np.full(len(s[key]), i), color = color, marker = marker, s = 22, zorder = 3,
                            facecolors = 'none' if key == 'squat' else color)
    lab = summary['lab_model']
    for key in ('flex', 'ext', 'squat'):
        ax_peak.axvline(np.mean(lab[key]), color = MUTED, lw = 0.8, ls = ':')
    ax_peak.axvline(0, color = MUTED, lw = 0.8)
    ax_peak.set_yticks(range(len(names)), [MODELS[m][2] for m in names], fontsize = 8.5)
    ax_peak.invert_yaxis()
    ax_peak.set_xlabel('N·m/kg (flexion positive); one marker per seed', color = INK, fontsize = 9)
    ax_peak.set_title(f'walking: median per-stride peak (●, {summary[names[0]]["n_strides"]} strides, both legs)\n'
                      'squats: mean moment (◇); dotted: Lab Model as deployed', loc = 'left', color = INK, fontsize = 10)
    rms = np.array([[summary[m]['rms_to'][o] for o in names] for m in names])
    ax_rms.imshow(rms, cmap = 'Blues', vmin = 0, vmax = rms.max())
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j:
                ax_rms.text(j, i, f'{rms[i, j]:.2f}', ha = 'center', va = 'center', fontsize = 8.5,
                            color = 'white' if rms[i, j] > 0.6 * rms.max() else INK)
    short = ['Nat→SR both', 'SR both', 'SR hip+thigh', 'Nat both', 'Lab', 'Lab flipped'][:len(names)]
    ax_rms.set_xticks(range(len(names)), short, fontsize = 8.5, rotation = 30, ha = 'right')
    ax_rms.set_yticks(range(len(names)), short, fontsize = 8.5)
    ax_rms.set_title('RMS difference between models (N·m/kg)\nwalk + squats, both legs, mean over seeds',
                     loc = 'left', color = INK, fontsize = 10)
    for ax in (*trace_axes, ax_peak):
        ax.grid(axis = 'y' if ax is not ax_peak else 'x', color = GRID, lw = 0.8)
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_color(MUTED)
        ax.tick_params(colors = MUTED, labelsize = 9)
    fig.suptitle(f'Lab exo, zero torque, {Path(notes["recording"]).stem}: runnable D08 short list against the Lab Model '
                 '(laptop, PyTorch fp32)', color = INK, fontsize = 11, x = 0.01, y = 0.995, ha = 'left')
    out = FIG / 'D09_model_comparison.png'
    fig.savefig(out, dpi = 150, facecolor = 'white', bbox_inches = 'tight')
    print(out)
    for m in names:
        s = summary[m]
        print(f'{m:26s} walk peak flex {s["flex"].mean():+.3f} (seeds {np.ptp(s["flex"]):.3f}) ext {s["ext"].mean():+.3f} '
              f'(seeds {np.ptp(s["ext"]):.3f}) | squat mean {s["squat"].mean():+.3f} (seeds {s["squat"].min():+.3f}..'
              f'{s["squat"].max():+.3f}) | stand {s["stand"].mean():+.3f} | RMS to Lab {s["rms_to"]["lab_model"]:.3f}, '
              f'to flipped {s["rms_to"]["lab_model_angle_flipped"]:.3f}')


if __name__ == '__main__':
    main()

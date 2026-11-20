"""Run one lab-exo recording through the candidate joint-moment estimators (JMEs) and/or the deployed awareness layer,
as deployed (one window per control tick), and plot the raw outputs in screen-sized chunks.

    python data_processing/python/plot_model_output.py --path data/exo_walk/2026-11-05_treadmill/raw/HIP012.bin
    python data_processing/python/plot_model_output.py --path data/offline_from_jae/HIP010.csv --models awareness
    python data_processing/python/plot_model_output.py --path <file> --middle 60 --strides          # quick look
    python data_processing/python/plot_model_output.py --path <file> --stand 45 49 --walk 97 117 --span 90 150
    python data_processing/python/plot_model_output.py --path <file> --interactive                   # draw the span

Pipeline, one module per step:
1. ``exo_log``         read the .bin SD log or .csv export (firmware names and units), check it, 100 Hz grid, bouts.
2. ``nature_frame``    calibrate into the Nature frame: IMU gravity "up" from the still bout (the hip angle as recorded,
                       or shifted to read 0 there with --zero-angle),
                       the rotation about gravity from walking, pelvis too when logged; 100 -> 200 Hz.
3. ``estimators``      the JMEs (``--models jme``): our D08 short list on the Nature-frame inputs, 3 seeds each; with a
                       pelvis IMU in the file also ``scirob_hip_thigh_pelvis`` and the Lab Model (raw sensor frames,
                       its own pipeline); without one, those are left out. One window per 100 Hz tick.
4. ``awareness_replay`` the awareness layer (``--models awareness``): 3 s windows every 50 ms, 3 seeds, u and regime.
5. ``strides``         with ``--strides``: D10's stride metrics against the Sci-Rob reference.

``--middle S`` / ``--span A B`` restrict inference (all models, the same ticks) and plots to part of the recording, for
speed; calibration always uses the whole recording, and each window still reaches back before the span. The span is
then moved to the nearest stretch of the same length without recording gaps, its history included (``analysis_span``;
``--allow-gaps`` keeps it as asked). ``--interactive`` first shows the whole recording (hip angles, thigh rotation
speed, gaps) and lets you draw the still bout, the walk and the span (keys 1 / 2 / 3), starting from the detected ones:
the way through recordings the detector cannot calibrate (too short, no 20 s walk, no still bout).

Plots show the raw model output at the time each model gives it: no output filter, no 50 ms delay shift (the stride
metrics apply D10's 6 Hz filter and delay shift). Writes into ``--output`` (default ``data/model_output/<stem>``):
``<stem>_<models>_pNN.png``, ``<stem>_outputs.npz``, ``<stem>_outputs.csv`` (the span at 200 Hz: raw fields, model
inputs and outputs time aligned, for MATLAB: ``build_output_table``) and, with ``--strides``, ``<stem>_strides.png``, ``_peaks.png``,
``_stride_metrics.csv``, ``_pairwise.csv``.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt  # noqa: E402  (backend chosen in main: a window only for --interactive)
import numpy as np  # noqa: E402
import numpy.typing as npt  # noqa: E402
import pandas as pd  # noqa: E402

import analysis_span as asp  # noqa: E402
import exo_log  # noqa: E402
import nature_frame as nf  # noqa: E402
import estimators as est  # noqa: E402
import awareness_replay as ar  # noqa: E402
import strides as st  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
INK, MUTED, GRID, ISSUE = '#2b2b29', '#6b6a63', '#e4e3df', '#d03b3b'
HIP_COLORS = ('#8fb3e0', '#f0a77f')                                                      # left, right hip angle (u panel)
LEGS = {'right': 1, 'left': 0}
REGIME_STYLE = {ar.aw.ID: ('#1baf7a', 'ID-safe: JME 1.0'), ar.aw.SAFE: ('#eda100', 'OOD-safe: JME ramped down'),
                ar.aw.DANGEROUS: ('#d03b3b', 'OOD-dangerous: exo off')}
STYLE = {e.name: e for e in est.ESTIMATORS}
BY_LABEL = {e.label: e for e in est.ESTIMATORS}


def get_lookback_s(models: str) -> float:
    """How far before the span the models' first windows reach (s): the awareness layer's 3 s window plus its 0.5 s
    causal median, or the JMEs' 1.245 s (the Lab Model's 0.47 s is shorter)."""
    samples = ar.WINDOW - 1 + ar.SMOOTH if 'awareness' in models else est.WINDOW - 1
    return samples / nf.RATE_HZ


def choose_windows(records: npt.NDArray[np.void], t100: npt.NDArray, f: dict[str, npt.NDArray], filled100: npt.NDArray,
                   bouts: list, args: argparse.Namespace) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float] | None]:
    """The still bout, the walk and the requested span (None = whole recording): from the flags, else detected; with
    --interactive, drawn on the whole recording starting from those (``analysis_span.select_windows``)."""
    found = exo_log.get_calibration_windows(bouts)
    stand = tuple(args.stand) if args.stand else found['stand']
    walk = tuple(args.walk) if args.walk else found['walk']
    requested = asp.get_requested_span(t100, args.middle, args.span)
    if args.interactive:
        motor = np.column_stack([f[f'{s}_motor_pos'] for s in exo_log.SIDES])               # (n, 2) firmware sign
        flexion = -nf.get_angle_sign(records) * motor                                        # flexion up, as recorded
        gyro = np.stack([np.linalg.norm(np.rad2deg(np.column_stack([f[f'{s}_imu_gyro_{a}'] for a in 'xyz'])), axis = 1)
                         for s in exo_log.SIDES], axis = 1)                                  # (n, 2) deg/s
        mid = t100[len(t100) // 2]
        initial = requested or (mid - asp.QUICK_LOOK_S / 2, mid + asp.QUICK_LOOK_S / 2)
        chosen = asp.select_windows(t100, flexion, gyro, filled100, {'stand': stand, 'walk': walk, 'span': initial},
                                    get_lookback_s(args.models), args.path.name)
        plt.switch_backend('Agg')                                                           # the pages render off-screen
        stand, walk, requested = ((round(float(a), 2), round(float(b), 2)) for a, b in (chosen[k] for k in ('stand', 'walk', 'span')))
        print('drawn: ' + ', '.join(f'{k} {a:.1f}-{b:.1f} s' for k, (a, b) in chosen.items()))
    elif stand is None or walk is None:
        missing = ' and no '.join(k for k, w in (('still bout (--stand)', stand), ('20 s walk (--walk)', walk)) if w is None)
        raise SystemExit(f'{args.path.name}: found no {missing} automatically. Pass --stand A B --walk A B, or use '
                         '--interactive to draw them (a shorter walk works: it only sets the thigh IMU heading)')
    return stand, walk, requested


def resolve_span(inputs: nf.NatureInputs, requested: tuple[float, float] | None, allow_gaps: bool,
                 lookback_s: float) -> npt.NDArray[np.bool_]:
    """(N,) mask of the analysed samples: the requested span, moved to the nearest gap-free one of the same length
    (unless ``allow_gaps``), or the whole recording."""
    t = inputs.t_s
    span_s = (t[0], t[-1]) if requested is None else requested
    if requested is not None and not allow_gaps:
        try:
            span_s = asp.find_continuous_span(t, inputs.filled, *requested, lookback_s)
            shift = (span_s[0] + span_s[1] - requested[0] - requested[1]) / 2
            print(f'asked for {requested[0]:.1f}-{requested[1]:.1f} s; '
                  + (f'moved {shift:+.1f} s to the nearest gap-free span' if abs(shift) >= 0.05 else 'it is gap-free')
                  + f' (with {lookback_s:.1f} s of history)')
        except ValueError as err:                                                        # run it anyway, gaps marked
            print(f'WARNING: {err}. Running the span as asked; the gaps are marked on the plots')
    mask = (t >= span_s[0]) & (t <= span_s[1])
    if not mask.any():
        raise ValueError(f'the span {span_s[0]:.1f}-{span_s[1]:.1f} s is outside the recording ({t[0]:.1f}-{t[-1]:.1f} s)')
    if inputs.filled[mask].any():
        print(f'note: {inputs.filled[mask].mean():.1%} of the analysed samples are interpolated over recording gaps')
    return mask


def style(ax: plt.Axes) -> None:
    ax.grid(axis = 'y', color = GRID, lw = 0.8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color(MUTED)
    ax.tick_params(colors = MUTED, labelsize = 9)


def plot_jme(ax: plt.Axes, t: npt.NDArray, means: dict[str, npt.NDArray], win: npt.NDArray, leg: str) -> None:
    for name, mean in means.items():
        e = STYLE[name]
        ok = win & np.isfinite(mean)
        ax.plot(t[ok], mean[ok], color = e.color, ls = e.linestyle, lw = 1.2, label = e.label)
    ax.axhline(0, color = MUTED, lw = 0.8)
    ax.set_ylabel(f'{leg} hip moment (N·m/kg)\nflexion positive', color = INK, fontsize = 9)


def plot_uncertainty(ax: plt.Axes, t: npt.NDArray, aware: dict, a: float, b: float, flexion_deg: npt.NDArray) -> None:
    """Mean u over seeds, the seeds' range, the mean cutoffs, and the regime of the mean u as a strip on top; both
    hip angles (N, 2) flexion-up on a second axis, on the same clock. Each u sits at the end of the 3 s window it
    scored, after the 0.5 s causal median: it describes the motion behind it."""
    te = t[aware['ends']]
    win = (te >= a) & (te < b)
    u = aware['u'][:, win]                                                                   # (S, T_win), NaN = no u
    mean = u.mean(axis = 0)                                                                  # NaN propagates
    ax.fill_between(te[win], u.min(axis = 0), u.max(axis = 0), color = INK, alpha = 0.15, lw = 0,
                    label = 'u, range over 3 seeds')
    ax.plot(te[win], mean, color = INK, lw = 1.2, label = 'u (uncertainty), mean over seeds')
    refused = np.isnan(u).all(axis = 0)                                                      # no seed gave a u
    if refused.any():
        ax.fill_between(te[win], 0, 1, where = refused, transform = ax.get_xaxis_transform(), facecolor = 'none',
                        edgecolor = ISSUE, hatch = '///', lw = 0, label = 'no u: window refused (rhythm undefined)')
    cutoffs = aware['cutoffs'].mean(axis = 0)
    for c, regime in zip(cutoffs, ar.aw.REGIMES[1:]):
        ax.axhline(c, color = REGIME_STYLE[regime][0], ls = '--', lw = 0.9)
    regime = np.where(np.isfinite(mean), np.searchsorted(cutoffs, np.nan_to_num(mean), side = 'right'), -1)
    for k, r in enumerate(ar.aw.REGIMES):
        color, label = REGIME_STYLE[r]
        ax.fill_between(te[win], 1.03, 1.12, where = regime == k, color = color, lw = 0, label = label)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel('u', color = INK, fontsize = 9)
    angle_ax = ax.twinx()                                                                    # hip angles, right axis
    win_t = (t >= a) & (t <= b)
    for leg, (name, color) in enumerate((('left', HIP_COLORS[0]), ('right', HIP_COLORS[1]))):
        angle_ax.plot(t[win_t], flexion_deg[win_t, leg], color = color, lw = 0.9, alpha = 0.8, zorder = 1)
        ax.plot([], [], color = color, lw = 0.9, label = f'{name} hip flexion (deg, right axis)')   # legend entry
    angle_ax.set_ylabel('hip flexion (deg)', color = MUTED, fontsize = 9)
    angle_ax.tick_params(colors = MUTED, labelsize = 9)
    angle_ax.spines[['top', 'left', 'bottom']].set_visible(False)
    angle_ax.spines['right'].set_color(MUTED)
    ax.set_zorder(angle_ax.get_zorder() + 1)                                                 # u drawn over the angles
    ax.patch.set_visible(False)


def get_issues(filled: npt.NDArray, span: npt.NDArray, aware: dict | None, dead_legs: list[str]) -> list[str]:
    """One line per data problem in the analysed span, for the page titles."""
    issues = [f'{" and ".join(dead_legs)} hip motor dead (no data): the both-legs JMEs, the Lab Model, the awareness '
              f'layer and that leg\'s own estimate read it'] if dead_legs else []
    if filled[span].any():
        issues.append(f'{filled[span].mean():.1%} of the span interpolated over recording gaps (red bands)')
    if aware is not None and np.isnan(aware['u']).all(axis = 0).any():
        issues.append(f'no u for {np.isnan(aware["u"]).all(axis = 0).mean():.0%} of the awareness windows: the device '
                      'refuses windows whose rhythm features are undefined (hatched)')
    return issues


def plot_pages(t: npt.NDArray, jme: dict, aware: dict | None, filled: npt.NDArray, span: npt.NDArray, leg: str,
               title: str, chunk_s: float, rows: int, out_stem: Path, dead_legs: list[str],
               flexion_deg: npt.NDArray) -> list[Path]:
    """The span in consecutive ``chunk_s`` chunks, ``rows`` per page: JME traces (mean over seeds) and u under them.
    Data problems are marked: recording gaps as red bands, a dead hip motor as a red line on every moment panel and in
    the title, windows the awareness layer refused as hatching."""
    means = {m: p[:, :, LEGS[leg]].mean(axis = 0) for m, p in jme.items()}                  # (N,) per model
    issues = get_issues(filled, span, aware, dead_legs)
    dead_note = (f'⚠ {" and ".join(dead_legs)} hip motor dead: models reading that hip angle are not meaningful'
                 + (f' (this is the {leg} leg\'s own estimate)' if leg in dead_legs else '')) if dead_legs else ''
    ts = t[span]
    chunk_s = min(chunk_s, ts[-1] - ts[0])                                                  # a short span fills its panel
    starts = np.arange(ts[0], ts[-1], chunk_s)
    panels = [p for p, on in (('jme', bool(jme)), ('u', aware is not None)) if on]
    height = {'jme': 2.6, 'u': 1.3}
    n_pages = -(-len(starts) // rows)
    pages = []
    for page in range(n_pages):
        chunk = starts[page * rows:(page + 1) * rows]
        heights = [height[p] for _ in chunk for p in panels]
        fig_h = sum(heights) + 1.0
        fig, axes = plt.subplots(len(heights), 1, figsize = (14, fig_h), squeeze = False,
                                 gridspec_kw = {'height_ratios': heights, 'hspace': 0.6, 'top': 1 - 0.3 / fig_h,
                                                'bottom': 0.55 / fig_h})
        axes = axes[:, 0].reshape(len(chunk), len(panels))
        for row, a in zip(axes, chunk):
            b = min(a + chunk_s, ts[-1])
            win = (t >= a) & (t <= b)
            for k, (ax, panel) in enumerate(zip(row, panels)):
                if (win & filled).any():
                    ax.fill_between(t[win], 0, 1, where = filled[win], transform = ax.get_xaxis_transform(),
                                    color = ISSUE, alpha = 0.2, lw = 0, label = 'recording gap (samples interpolated)')
                if panel == 'jme':
                    plot_jme(ax, t, means, win, leg)
                    if dead_note:
                        ax.text(0.005, 0.97, dead_note, transform = ax.transAxes, color = ISSUE, fontsize = 8.5,
                                va = 'top', ha = 'left', bbox = {'facecolor': 'white', 'edgecolor': ISSUE, 'lw': 0.8})
                else:
                    plot_uncertainty(ax, t, aware, a, b, flexion_deg)
                if k == 0:
                    ax.set_title(f'{a:.0f}–{b:.0f} s', loc = 'left', color = INK, fontsize = 10)
                ax.set_xlim(a, a + chunk_s)
                style(ax)
        axes[-1, -1].set_xlabel('time (s, recording clock)', color = INK, fontsize = 9)
        handles = {}
        for ax in axes.ravel():
            handles.update({label: h for h, label in zip(*ax.get_legend_handles_labels())})
        fig.legend(list(handles.values()), list(handles), frameon = False, fontsize = 8.5, ncols = 4,
                   loc = 'lower left', bbox_to_anchor = (0.01, 1.0))
        legend_in = 0.25 * -(-len(handles) // 4) + 0.1
        fig.suptitle(f'{title}  (page {page + 1} of {n_pages})' + ''.join(f'\n⚠ {issue}' for issue in issues),
                     color = ISSUE if issues else INK, fontsize = 11, x = 0.01,
                     y = 1.0 + legend_in / fig.get_figheight(), ha = 'left', va = 'bottom')
        out = out_stem.with_name(f'{out_stem.name}_p{page + 1:02d}.png')
        fig.savefig(out, dpi = 130, facecolor = 'white', bbox_inches = 'tight')
        plt.close(fig)
        pages.append(out)
    return pages


def plot_strides(curves: dict, parts: list[dict], ref: dict, models: list[str], title: str, out: Path) -> Path:
    """Stride-averaged curves per walking bout: each model (mean over seeds; thin: seeds) and the matched reference."""
    fig, axes = plt.subplots(1, len(parts), figsize = (4.2 * len(parts), 3.8), sharey = True, squeeze = False)
    for ax, p in zip(axes[0], parts):
        tag = st.get_speed_tag(p['ref_speed'])
        ax.fill_between(st.PHASE, ref[f'{tag}_mean'] - ref[f'{tag}_sd'], ref[f'{tag}_mean'] + ref[f'{tag}_sd'], color = GRID, lw = 0)
        ax.plot(st.PHASE, ref[f'{tag}_mean'], color = INK, lw = 1.6, ls = (0, (3, 2)),
                label = 'Sci-Rob inverse dynamics, AB15–AB24 (mean ± SD over people)')
        n = 0
        for model in models:
            e = STYLE[model]
            seeds = [c.mean(0) for (m, _, part), c in curves.items() if m == model and part == p['part']]
            for c in seeds:
                ax.plot(st.PHASE, c, color = e.color, ls = e.linestyle, lw = 0.6, alpha = 0.4)
            if seeds:
                ax.plot(st.PHASE, np.mean(seeds, 0), color = e.color, ls = e.linestyle, lw = 1.6, label = e.label)
                n = len(curves[(model, 0, p['part'])])
        ax.axhline(0, color = MUTED, lw = 0.8)
        ax.set_title(f'{p["part"]} ({p["start_s"]:.0f}–{p["end_s"]:.0f} s, {n} strides)\nreference {p["ref_speed"]} m/s, '
                     f'matched on stride {p["stride_s"]:.2f} s', loc = 'left', color = INK, fontsize = 9.5)
        ax.set_xlabel('% stride, from peak hip flexion', color = INK, fontsize = 9)
        style(ax)
    axes[0, 0].set_ylabel('hip moment (N·m/kg)\nflexion positive', color = INK, fontsize = 9)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon = False, fontsize = 8.5, ncols = 3, loc = 'upper left',
               bbox_to_anchor = (0.01, 0.0))
    fig.suptitle(f'{title}: stride-averaged estimates (6 Hz output filter, 50 ms delay removed from our JMEs)',
                 color = INK, fontsize = 11, x = 0.01, ha = 'left')
    fig.tight_layout()
    fig.savefig(out, dpi = 150, facecolor = 'white', bbox_inches = 'tight')
    plt.close(fig)
    return out


def plot_peaks(metrics: pd.DataFrame, models: list[str], out: Path) -> Path:
    """Median per-stride peak flexion and extension per bout (x: stride time): each model (seed mean, bars: seed
    range) and the matched reference."""
    fig, axes = plt.subplots(1, 2, figsize = (10, 3.8))
    ref = metrics.groupby('part')[['stride_s', 'ref_flex', 'ref_ext']].first().sort_values('stride_s')
    for ax, key, rkey, title in ((axes[0], 'peak_flex', 'ref_flex', 'peak flexion'), (axes[1], 'peak_ext', 'ref_ext', 'peak extension')):
        ax.plot(ref['stride_s'], ref[rkey], color = INK, lw = 1.6, ls = (0, (3, 2)), marker = 's', ms = 5,
                label = 'Sci-Rob reference (matched speed)')
        for k, model in enumerate(models):
            e = BY_LABEL[model]
            s = metrics[metrics['model'] == model].groupby('part').agg(
                x = ('stride_s', 'first'), mean = (key, 'mean'), lo = (key, 'min'), hi = (key, 'max')).sort_values('x')
            ax.errorbar(s['x'] + (k - (len(models) - 1) / 2) * 0.004, s['mean'], yerr = [s['mean'] - s['lo'], s['hi'] - s['mean']],
                        color = e.color, ls = e.linestyle, marker = 'o', ms = 5, lw = 1.4, capsize = 0, label = e.label)
        ax.set_title(f'median per-stride {title}', loc = 'left', color = INK, fontsize = 10)
        ax.set_xlabel('median stride time of the bout (s); shorter = faster', color = INK, fontsize = 9)
        ax.invert_xaxis()
        style(ax)
    axes[0].set_ylabel('N·m/kg, flexion positive', color = INK, fontsize = 9)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon = False, fontsize = 8.5, ncols = 3, loc = 'upper left',
               bbox_to_anchor = (0.01, 0.0))
    fig.tight_layout()
    fig.savefig(out, dpi = 150, facecolor = 'white', bbox_inches = 'tight')
    plt.close(fig)
    return out


def hold_last(x: npt.NDArray, at: npt.NDArray[np.int64], n: int) -> npt.NDArray[np.float64]:
    """Values (T, ...) given at 200 Hz rows ``at`` (T,) -> (n, ...) held until the next one (the device holds its last
    output between ticks); NaN before the first."""
    out = np.full((n,) + x.shape[1:], np.nan)
    idx = np.full(n, -1)
    idx[at] = np.arange(len(at))
    idx = np.maximum.accumulate(idx)                                                         # (n,) last output so far
    out[idx >= 0] = x[idx[idx >= 0]]
    return out


def build_output_table(t100: npt.NDArray, f: dict[str, npt.NDArray], inputs: nf.NatureInputs, jme: dict,
                       aware: dict | None, span: npt.NDArray[np.bool_]) -> pd.DataFrame:
    """The analysed span as one 200 Hz table for MATLAB: raw firmware fields (100 Hz, linearly interpolated as the
    models see them), the Nature-frame model inputs, every JME (per seed and mean) and the awareness layer (u, regime
    per seed and of the mean u). Model outputs are held between the ticks they are given at (``jme_tick``,
    ``awareness_tick`` mark those rows), so they plot as lines; no output filter, no delay shift (as the plots)."""
    t, n = inputs.t_s, len(inputs.t_s)
    cols = {'t_s': t, 'filled': inputs.filled.astype(int), 'tick_100hz': np.isin(np.round(t * 1e3), np.round(t100 * 1e3)).astype(int)}
    cols.update({f'raw_{k}': np.interp(t, t100, v) for k, v in f.items()})                 # firmware units and frames
    for i, s in enumerate(exo_log.SIDES):
        names = [c.replace('<leg>', s).replace(' (causal derivative)', '_vel') for c in nf.LEG8]
        cols.update({f'in_{c}': inputs.x[:, i, j] for j, c in enumerate(names)})          # own leg's 8, unmirrored
    if inputs.pelvis is not None:
        cols.update({f'in_{c}': inputs.pelvis[:, j] for j, c in enumerate(nf.PELVIS)})
    if jme:
        cols['jme_tick'] = np.any([np.isfinite(p[0, :, 1]) for p in jme.values()], axis = 0).astype(int)
        for m, p in jme.items():                                                            # (S, N, 2)
            ticks = np.flatnonzero(np.isfinite(p[0, :, 1]))                                 # (T,) this model's ticks
            held = hold_last(np.moveaxis(p[:, ticks], 1, 0), ticks, n)                     # (T, S, 2) -> (N, S, 2)
            for i, s in enumerate(exo_log.SIDES):
                cols[f'jme_{m}_{s}_mean'] = held[:, :, i].mean(axis = 1)
                cols.update({f'jme_{m}_{s}_s{k}': held[:, k, i] for k in range(len(p))} if len(p) > 1 else {})
    if aware is not None:
        ends = aware['ends']
        cutoffs = aware['cutoffs'].mean(axis = 0)                                          # (2,) as the plots
        mean = aware['u'].mean(axis = 0)                                                    # (T,) NaN = refused
        regime = np.where(np.isfinite(mean), np.searchsorted(cutoffs, np.nan_to_num(mean), side = 'right'), -1)
        u = hold_last(np.column_stack([aware['u'].T, mean]), ends, n)                       # (N, S + 1)
        r = hold_last(np.column_stack([aware['regime'].T, regime]).astype(float), ends, n)
        cols['awareness_tick'] = np.isin(np.arange(n), ends).astype(int)
        for k, name in enumerate([f's{s}' for s in ar.SEEDS] + ['mean']):
            cols[f'u_{name}'], cols[f'regime_{name}'] = u[:, k], r[:, k]
        cols['u_cutoff_ood_safe'], cols['u_cutoff_ood_dangerous'] = np.full(n, cutoffs[0]), np.full(n, cutoffs[1])
    return pd.DataFrame(cols)[span].reset_index(drop = True)


def run_strides(inputs: nf.NatureInputs, jme: dict, bouts: list, span: npt.NDArray, title: str, out_stem: Path) -> None:
    """D10's stride metrics and figures (``strides``); the IMU calibration walk is not compared."""
    ref = st.load_reference()
    ca, cb = inputs.calibration['walk_s']
    usable = ~inputs.filled & ~((inputs.t_s >= ca) & (inputs.t_s < cb))
    parts = st.get_parts(inputs.t_s, inputs.x[:, :, 0].astype(np.float64), usable, bouts, span, ref)
    if not parts:
        print(f'--strides: no walking bout in the span with {st.MIN_STRIDES}+ strides outside the calibration walk')
    else:
        curves = st.get_curves(jme, parts)
        metrics, pairwise = st.get_metrics(curves, parts, ref), st.get_pairwise(curves)
        metrics['model'] = metrics['model'].map(est.LABELS)                               # D08 display names
        pairwise[['a', 'b']] = pairwise[['a', 'b']].apply(lambda c: c.map(est.LABELS))
        metrics.to_csv(f'{out_stem}_stride_metrics.csv', index = False, float_format = '%.4g')
        pairwise.to_csv(f'{out_stem}_pairwise.csv', index = False, float_format = '%.4g')
        with pd.option_context('display.width', 200, 'display.precision', 3):
            print(metrics.groupby(['model', 'part'], sort = False)[['r', 'rms', 'peak_flex', 'peak_ext', 'flex_ratio',
                                                                    'ext_ratio', 'stride_sd', 'strides']].mean())
        print(plot_strides(curves, parts, ref, list(jme), title, Path(f'{out_stem}_strides.png')))
        print(plot_peaks(metrics, [est.LABELS[m] for m in jme], Path(f'{out_stem}_peaks.png')))


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--path', type = Path, required = True, help = '.bin SD log or .csv export')
    parser.add_argument('--models', choices = ('jme', 'awareness', 'jme+awareness'), default = 'jme+awareness')
    parser.add_argument('--output', type = Path, help = 'output folder (default data/model_output/<file stem>)')
    parser.add_argument('--device', choices = ('laptop', 'jetson'), default = 'laptop',
                        help = 'where the models run (laptop: PyTorch fp32 on the CPU)')
    parser.add_argument('--stand', type = float, nargs = 2, metavar = ('A', 'B'), help = 'still bout (s): IMU gravity "up" (and, with --zero-angle, the hip angle zero)')
    parser.add_argument('--zero-angle', action = 'store_true',
                        help = "subtract each leg's standing hip angle (D09/D10); default: the angle as recorded")
    parser.add_argument('--walk', type = float, nargs = 2, metavar = ('A', 'B'), help = 'walking bout (s) for the IMU heading')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--middle', type = float, metavar = 'S', help = 'analyse only the middle S seconds (same ticks for every model)')
    group.add_argument('--span', type = float, nargs = 2, metavar = ('A', 'B'), help = 'analyse only A-B s')
    parser.add_argument('--interactive', action = 'store_true',
                        help = 'show the whole recording and draw the still bout, the walk and the span (keys 1/2/3)')
    parser.add_argument('--allow-gaps', action = 'store_true',
                        help = 'keep the span as asked even if it holds recording gaps (default: move to the nearest gap-free one)')
    parser.add_argument('--strides', action = 'store_true', help = "D10's stride metrics against the Sci-Rob reference (JMEs)")
    parser.add_argument('--leg', choices = tuple(LEGS), default = 'right', help = 'leg whose JME output is plotted')
    parser.add_argument('--chunk-s', type = float, default = 20.0, help = 'seconds per panel')
    parser.add_argument('--rows', type = int, default = 3, help = 'panels per page')
    args = parser.parse_args()
    if args.device == 'jetson':
        parser.error('--device jetson is not built yet (it needs the Jetson connected to build and check); the D10 '
                     'Jetson flow is in deployment/run_d10.sh at commit c8f0999')
    if args.strides and 'jme' not in args.models:
        parser.error('--strides needs the JMEs (--models jme or jme+awareness)')
    if not args.interactive:
        plt.switch_backend('Agg')                                                           # no window, e.g. in a loop
    out_dir = args.output or REPO / 'data' / 'model_output' / args.path.stem
    out_dir.mkdir(parents = True, exist_ok = True)
    out_stem = out_dir / args.path.stem

    # 1. read and check
    records, n_dropped = exo_log.read_log(args.path)
    summary = exo_log.summarize_log(records, n_dropped)
    print(f'{args.path.name}: {summary["records"]:.0f} records, {summary["duration_s"]:.1f} s, {summary["missing_samples"]:.0f} '
          f'missing samples, {summary["dropped_bad_sync"]:.0f} dropped, pelvis IMU '
          f'{"logged" if exo_log.has_pelvis(records) else "not logged"}')
    dead = exo_log.get_dead_legs(records)
    if dead:
        print(f'WARNING: the {" and ".join(dead)} hip motor never moved in this recording (no data from it). Only the '
              f'single-leg models (Sci-Rob: hip + thigh[, + pelvis]) on the other leg mean anything; the both-legs '
              f'models, the Lab Model and the awareness layer read the dead hip angle')
    t100, f, filled100 = exo_log.get_uniform(records)
    bouts = exo_log.get_bouts(t100, np.column_stack([f[f'{s}_motor_pos'] for s in exo_log.SIDES]))
    print('bouts: ' + (', '.join(f'{label} {a:.0f}-{b:.0f} s' for label, a, b in bouts) or 'none of the minimum length'))
    stand, walk, requested = choose_windows(records, t100, f, filled100, bouts, args)

    # 2. Nature frame
    inputs = nf.calibrate(records, list(stand), list(walk), args.path.stem, n_dropped, args.zero_angle)
    span = resolve_span(inputs, requested, args.allow_gaps, get_lookback_s(args.models))
    print(f'analysing {inputs.t_s[span][0]:.1f}-{inputs.t_s[span][-1]:.1f} s')

    # 3. JMEs, 4. awareness
    jme, aware = {}, None
    if 'jme' in args.models:
        for e in est.get_available(inputs.pelvis is not None):
            print(f'  {e.label} ({e.name}: {e.inputs})')
            jme[e.name] = est.predict_lab(t100, f, e, span) if e.lab else est.predict_jme(inputs, e, span)   # (S, N, 2)
        skipped = [e.name for e in est.ESTIMATORS if e.name not in jme]
        if skipped:
            print(f'  left out, no pelvis IMU in the file: {", ".join(est.LABELS[m] for m in skipped)}')
    if 'awareness' in args.models:
        aware = ar.predict_awareness(inputs, span)

    saved = {f'jme__{m}': p for m, p in jme.items()}
    saved.update({f'awareness__{k}': v for k, v in (aware or {}).items()})
    np.savez(f'{out_stem}_outputs.npz', t_s = inputs.t_s, filled = inputs.filled, span = span, source = str(args.path),
             calibration = json.dumps(inputs.calibration), **saved)
    build_output_table(t100, f, inputs, jme, aware, span).to_csv(f'{out_stem}_outputs.csv', index = False, float_format = '%.6g')
    what = {'jme': 'candidate JMEs', 'awareness': 'awareness layer', 'jme+awareness': 'candidate JMEs and awareness layer'}
    title = (f'{args.path.name}: {what[args.models]} (laptop, PyTorch fp32, as deployed'
             + ('; JMEs: mean over seeds, raw output)' if jme else ')'))
    pages = plot_pages(inputs.t_s, jme, aware, inputs.filled, span, args.leg, title, args.chunk_s, args.rows,
                       out_dir / f'{args.path.stem}_{args.models.replace("+", "_")}', dead,
                       -inputs.x[:, :, 0])                                                   # hip angles, flexion up
    print('\n'.join(str(p) for p in pages))
    if args.strides:
        run_strides(inputs, jme, bouts, span, args.path.name, out_stem)


if __name__ == '__main__':
    main()

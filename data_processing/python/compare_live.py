"""Compare the live controller's output (the GUI's CSV, 10 Hz status) with the same models replayed offline on the
STM32's SD log of the same walk.

    python data_processing/python/compare_live.py --path data/exo_walk/8DEC/HIP389.BIN \
        --live data/exo_walk/8DEC/live_20261206_030141.csv --stand 203.1 205.7 --walk 183.5 192.1

Offline, as live: the seed in ``live_config.json`` of each JME the GUI selected (its ``jme`` column), one window per
100 Hz tick, the live 2nd-order 10 Hz causal low-pass; the awareness layer's ``awareness_seed``. The two clocks
(Jetson monotonic, STM32 ms) share nothing, so the offset is the one that best correlates the live moments with the
offline ones (both legs, per row the model that was live). The live calibration (stand only, saved on the Jetson) is
not in either file, so the offline one comes from ``--stand`` (the same stand-only calibration; ``--walk`` only
validates); ``--angle-sign`` reproduces a run made with another angle sign.

Plots and scores only the span of ``plot_model_output``'s run (``<output>/<stem>_outputs.npz``: run that first), on the
same time axis as its ``<stem>_jme_awareness_p01.png``. Writes ``<output>/<stem>_live_compare.png`` (default
``data/model_output/<stem>``).

``--deployed`` overlays ``deployed_replay.py`` CSVs (one per JME the live run used): the SD log streamed through the
current live code, low-passed as the GUI's 10 Hz status, so the old live dots sit next to what the new code shows.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.signal import butter, lfilter

import awareness_replay as ar
import estimators as est
import exo_log
import nature_frame as nf

REPO = Path(__file__).resolve().parents[2]
TICK_HZ = 100                                            # live control rate (live_runtime.TICK_HZ)
OFFSET_STEP_S = 0.01
MIN_OVERLAP_ROWS = 80                                    # live rows (8 s) that must land on the SD recording
REGIME_COLORS = ('#1baf7a', '#f0a30a', '#d03b3b')        # ID-safe, OOD-safe, OOD-dangerous (as plot_model_output)


def filter_live(pred: npt.NDArray[np.float32], t_s: npt.NDArray, lowpass_hz: float
                ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Offline (N, 2) on 200 Hz samples, NaN off the ticks -> tick times (T,) and the live low-pass over them (T, 2)."""
    b, a = butter(2, lowpass_hz, fs = TICK_HZ)
    ticks = np.flatnonzero(np.isfinite(pred[:, 0]))
    return t_s[ticks], lfilter(b, a, pred[ticks].astype(np.float64), axis = 0)          # zero initial state, as live


def find_offset(live: pd.DataFrame, t_sd: npt.NDArray, offline: dict[int, tuple[npt.NDArray, npt.NDArray]]) -> tuple[float, float, float]:
    """Live time = SD time + offset. Grid search over every offset that overlaps the two by ``MIN_OVERLAP_ROWS``
    (either can start or end first); score = correlation of the live (moment_l, moment_r) with the offline model that was live on each row. Returns
    (offset, best r, best r more than 1.5 s away from it)."""
    t_live = live['t_s'].to_numpy()
    y_live = live[['moment_l', 'moment_r']].to_numpy()                                    # (R, 2)
    jme = live['jme'].astype(int).to_numpy()
    offsets = np.arange(t_live[0] - t_sd[-1], t_live[-1] - t_sd[0], OFFSET_STEP_S)
    scores = np.full(len(offsets), np.nan)
    for i, o in enumerate(offsets):
        inside = (t_live - o >= t_sd[0]) & (t_live - o <= t_sd[-1])
        pred = np.full((len(t_live), 2), np.nan)
        for k, (t_k, p) in offline.items():
            rows = inside & (jme == k) & (t_live - o >= t_k[0])
            pred[rows] = np.column_stack([np.interp(t_live[rows] - o, t_k, p[:, leg]) for leg in range(2)])
        ok = np.isfinite(pred).all(axis = 1)
        if ok.sum() >= MIN_OVERLAP_ROWS:
            scores[i] = np.corrcoef(pred[ok].ravel(), y_live[ok].ravel())[0, 1]
    best = int(np.nanargmax(scores))
    far = np.abs(offsets - offsets[best]) > 1.5                                         # beyond a stride
    result = (float(offsets[best]), float(scores[best]), float(np.nanmax(scores[far])))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--path', type = Path, required = True, help = '.bin SD log')
    parser.add_argument('--live', type = Path, required = True, help = "the live GUI's CSV")
    parser.add_argument('--stand', type = float, nargs = 2, required = True, metavar = ('A', 'B'))
    parser.add_argument('--walk', type = float, nargs = 2, metavar = ('A', 'B'), help = 'walking bout: validation only')
    parser.add_argument('--angle-sign', type = float, choices = (-1.0, 1.0),
                        help = 'override live_inputs.get_angle_sign (diagnosis: what the live run used)')
    parser.add_argument('--standing-range', type = float, nargs = 2, metavar = ('LO', 'HI'),
                        help = 'override standing_angle_range_deg (needed with a wrong --angle-sign)')
    parser.add_argument('--config', type = Path, default = REPO / 'deployment' / 'live_config.json')
    parser.add_argument('--output', type = Path)
    parser.add_argument('--deployed', type = Path, nargs = '+', default = [],
                        help = 'deployed_replay CSVs (the current live code), one per JME used live')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    config['standing_angle_range_deg'] = args.standing_range or config['standing_angle_range_deg']

    records, n_dropped = exo_log.read_log(args.path)
    inputs = nf.calibrate(records, list(args.stand), args.path.stem, n_dropped, walk_s = args.walk, config = config,
                          angle_sign = args.angle_sign)
    span = np.ones(len(inputs.t_s), bool)
    live = pd.read_csv(args.live)

    # offline, as live: each selected JME's run, filtered like the controller
    used = sorted(live['jme'].astype(int).unique())
    offline, names = {}, {}
    for k in used:
        entry = config['jmes'][k]
        if entry.get('kind') == 'lab' or entry.get('group') == 'pelvis':
            raise ValueError(f'jme {k} ({entry["name"]}) needs the pelvis IMU / raw frames: not replayed here')
        pred = est.predict_run(inputs.x, list(nf.CHANNELS), REPO / entry['run'], span)    # (N, 2)
        offline[k], names[k] = filter_live(pred, inputs.t_s, config['lowpass_hz']), entry['name']
    seed = config['awareness_seed']
    aware = ar.predict_awareness(inputs, span)
    u_off = aware['u'][ar.SEEDS.index(seed)]                                              # (T,)
    t_u = inputs.t_s[aware['ends']]
    cutoffs = aware['cutoffs'][ar.SEEDS.index(seed)]

    offset, r_best, r_next = find_offset(live, inputs.t_s, offline)
    print(f'offset: live t = SD t {offset:+.2f} s (r = {r_best:.3f}; best r more than 1.5 s away {r_next:.3f})')
    t_live = live['t_s'].to_numpy() - offset                                              # live rows on the SD clock
    out_dir = args.output or REPO / 'data' / 'model_output' / args.path.stem
    saved = np.load(out_dir / f'{args.path.stem}_outputs.npz')
    x0, x1 = saved['t_s'][saved['span']][[0, -1]]                                         # plot_model_output's span (s)
    seen = (t_live >= x0) & (t_live <= x1)
    lv = live[seen].assign(t = t_live[seen])
    jme_live = lv['jme'].astype(int).to_numpy()

    # agreement on the live rows, per leg; u where both have one
    stats = []
    for leg, s in enumerate(('l', 'r')):
        pred = np.full(len(lv), np.nan)
        for k in used:
            t_k, p = offline[k]
            rows = (jme_live == k) & (lv['t'].to_numpy() >= t_k[0])
            pred[rows] = np.interp(lv['t'][rows], t_k, p[:, leg])
        ok = np.isfinite(pred)
        err = lv[f'moment_{s}'].to_numpy()[ok] - pred[ok]
        stats.append(f'{s}: r {np.corrcoef(pred[ok], lv[f"moment_{s}"].to_numpy()[ok])[0, 1]:.2f}, '
                     f'RMSE {np.sqrt(np.mean(err ** 2)):.3f}, bias {np.mean(err):+.3f} N m/kg')
    u_at = np.interp(lv['t'], t_u[np.isfinite(u_off)], u_off[np.isfinite(u_off)], left = np.nan, right = np.nan)
    both = np.isfinite(u_at) & lv['u'].notna().to_numpy()
    du = lv['u'].to_numpy()[both] - u_at[both]
    stats.append(f'u: MAE {np.mean(np.abs(du)):.3f}, bias {np.mean(du):+.3f} ({both.sum()} rows)')
    print('\n'.join(stats))

    # current live code on the same SD log, as the GUI's status shows it (10 Hz LP of jme_raw)
    new = {}
    for path in args.deployed:
        d = pd.read_csv(path)
        ok = d['jme_raw_l'].notna().to_numpy()
        b, a = butter(2, config['lowpass_hz'], fs = TICK_HZ)
        dec = d['u'].notna().to_numpy()
        new[int(d['jme'].iloc[0])] = (d['t_s'].to_numpy()[ok], lfilter(b, a, d.loc[ok, ['jme_raw_l', 'jme_raw_r']].to_numpy(), axis = 0),
                                      d['t_s'].to_numpy()[dec], d['u'].to_numpy()[dec])            # (T, 2) moments, (D,) u
    missing = set(used) - set(new)
    if new and missing:
        raise ValueError(f'--deployed has no CSV for live JME(s) {sorted(missing)}')

    # figure: left moment, right moment, u + regimes
    fig, axes = plt.subplots(3, 1, figsize = (14, 9), sharex = True, height_ratios = (1, 1, 1.1))
    colors = {k: c for k, c in zip(used, ('#1baf7a', '#7a4fd0', '#2a78d6'))}
    for leg, (ax, side) in enumerate(zip(axes[:2], ('left', 'right'))):
        for k in used:
            ax.plot(offline[k][0], offline[k][1][:, leg], color = colors[k], lw = 1.2, alpha = 0.35 if not (jme_live == k).any() else 0.9,
                    label = f'offline: {names[k]} s{config["jmes"][k]["run"][-1]}, 10 Hz LP')
        for k in new:
            ax.plot(new[k][0], new[k][1][:, leg], color = 'k', ls = '--', lw = 1, alpha = 0.9 if (jme_live == k).any() else 0.3,
                    label = f'current live code on the SD log: {config["jmes"][k]["name"]}')
        ax.plot(lv['t'], lv[f'moment_{"lr"[leg]}'], 'k.', ms = 4, label = 'recorded live (old code, GUI 10 Hz status)')
        ax.axhline(0, color = '0.6', lw = 0.6)
        ax.set_ylabel(f'{side} hip moment\n(N m/kg, flexion +)')
        ax.text(0.005, 0.95, stats[leg], transform = ax.transAxes, va = 'top', fontsize = 9)
    switches = lv['t'][np.r_[False, np.diff(jme_live) != 0]]
    for t in switches:
        for ax in axes:
            ax.axvline(t, color = '0.3', ls = ':', lw = 1)
    axes[0].legend(loc = 'upper right', fontsize = 8, ncol = 3)

    ax = axes[2]
    ax.plot(t_u, u_off, color = '#2a78d6', lw = 1.5, label = f'offline u (seed {seed})')
    for k in list(new)[:1]:                                                               # u does not depend on the JME
        ax.plot(new[k][2], new[k][3], color = 'k', ls = '--', lw = 1, label = 'current live code u')
    ax.plot(lv['t'], lv['u'], 'k.', ms = 4, label = f'recorded live u (old code, seed {seed})')
    for c, ls in zip(cutoffs, ('--', '--')):
        ax.axhline(c, color = '0.5', ls = ls, lw = 0.8)
    for y0, t, reg in ((1.06, t_u, aware['regime'][ar.SEEDS.index(seed)]), (1.0, lv['t'].to_numpy(), lv['regime'].to_numpy())):
        for i in range(3):
            m = np.asarray(reg) == i
            ax.scatter(np.asarray(t)[m], np.full(m.sum(), y0), color = REGIME_COLORS[i], marker = '|', s = 60)
    ax.text(x0, 1.06, 'offline ', ha = 'right', va = 'center', fontsize = 8)
    ax.text(x0, 1.0, 'live ', ha = 'right', va = 'center', fontsize = 8)
    ax.set_ylim(0, 1.1)
    ax.set_yticks(np.arange(0, 0.81, 0.2))                                               # keep 1.0 for the regime bars
    ax.set_ylabel('u')
    ax.set_xlabel(f'time (s, SD clock; live = SD {offset:+.2f} s)')
    ax.legend(loc = 'center right', fontsize = 8)
    ax.text(0.005, 0.85, stats[2] + '   regime bars: ID-safe green, OOD-safe orange, OOD-dangerous red',
            transform = ax.transAxes, fontsize = 9)
    for a in axes:
        a.set_xlim(x0, x1)
        a.spines[['top', 'right']].set_visible(False)
    fig.suptitle(f'{args.path.name} vs {args.live.name}: live controller vs offline replay '
                 f'(alignment r = {r_best:.2f}, next best {r_next:.2f}; dotted = JME switch)', fontsize = 11)
    fig.tight_layout()
    out = out_dir / f'{args.path.stem}_live_compare.png'
    fig.savefig(out, dpi = 130)
    print(out)


if __name__ == '__main__':
    main()

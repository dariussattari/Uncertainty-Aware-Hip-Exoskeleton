"""Analysis and figures for D04 (device timing and stability), from the overnight battery's outputs pulled to the Mac.

    .venv/bin/python deployment/analyze_device.py
    .venv/bin/python deployment/analyze_device.py --budget      # only the latency-budget figure (D04 update)

Reads data/replay/scirob/{soak/soak.npz, latency_budget.json, predictions/{jitter_*, jetson, jetson_fp16},
overnight_logs/tegrastats.log} and the dev reference predictions; prints the D04 numbers and writes
deployment/docs/figures/D04_*.png.

Soak stalls are split by cause: the harness saves its timing arrays every 10 minutes inside the loop (soak_test.py), so a
run of missed ticks that starts within ``SAVE_WINDOW_TICKS`` after a 10-minute boundary is the harness, not the
inference path; everything else is the device's own jitter.
"""
import json
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_replay as ar  # noqa: E402
import scirob_replay as sr  # noqa: E402
from plot_replay import FIGURES, GRID, INK, MUTED, SURFACE, save  # noqa: E402  (same figure style as D03)

ROOT = sr.OUT
CONDITIONS = {'baseline': 'jitter_baseline', 'GC frozen': 'jitter_gcfreeze', 'pinned core 3': 'jitter_cpu', 'both': 'jitter_both'}
COLORS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']                  # dataviz reference palette, validated for 4
TICKS_PER_SAVE = 60_000                                                  # 600 s / 10 ms
SAVE_WINDOW_TICKS = 200
DEPLOYED_BUDGET = Path(__file__).resolve().parent / 'artifacts' / 'latency_budget_s0.json'   # latency_budget.py, D04 update


def get_soak() -> dict:
    d = np.load(ROOT / 'soak' / 'soak.npz')
    step, late, missed = d['step_ms'], d['late_ms'], d['missed']
    idx = np.flatnonzero(missed)
    starts = idx[np.r_[True, np.diff(idx) > 1]] if len(idx) else idx
    harness_run = (starts % TICKS_PER_SAVE) < SAVE_WINDOW_TICKS
    in_harness = np.zeros(len(step), bool)
    for s in starts[harness_run]:
        end = s
        for e in range(s, min(s + 100_000, len(step))):                     # the stall and its catch-up
            if not missed[e]:
                break
            end = e
        in_harness[s:end + 1] = True
    peak = np.array([late[s:s + 60].max() for s in starts])
    return {'step': step, 'late': late, 'missed': missed, 'starts': starts, 'harness_run': harness_run, 'peak': peak,
            'in_harness': in_harness, 'rss': d['rss']}


def get_tegrastats() -> pd.DataFrame:
    rows = []
    pattern = re.compile(r'^(\S+ \S+) RAM (\d+)/\d+MB.*GR3D_FREQ (\d+)%.*cpu@([\d.]+)C.*gpu@([\d.]+)C.*tj@([\d.]+)C.*VDD_IN (\d+)mW')
    for line in (ROOT / 'overnight_logs' / 'tegrastats.log').read_text().splitlines():
        m = pattern.match(line)
        if m:
            rows.append((m[1], int(m[2]), int(m[3]), float(m[4]), float(m[5]), float(m[6]), int(m[7])))
    df = pd.DataFrame(rows, columns = ['time', 'ram_mb', 'gpu_pct', 'cpu_c', 'gpu_c', 'tj_c', 'power_mw'])
    df['time'] = pd.to_datetime(df['time'], format = '%m-%d-%Y %H:%M:%S')
    return df


def get_steps(folder: str) -> np.ndarray:
    return np.concatenate([np.load(ROOT / 'predictions' / folder / f'{s}.npz')['step_ms'] for s in sr.DEV])


def describe(step: np.ndarray) -> dict[str, float]:
    return {'steps': len(step), 'median': np.median(step), 'p99': np.percentile(step, 99), 'p99.9': np.percentile(step, 99.9),
            'p99.99': np.percentile(step, 99.99), '>5 ms': int((step > 5).sum()), '>10 ms': int((step > 10).sum()), 'max': step.max()}


def plot_soak(soak: dict) -> None:
    hours = soak['starts'] / 360_000
    fig, ax = plt.subplots(figsize = (7.2, 3.3))
    h = soak['harness_run']
    ax.scatter(hours[h], soak['peak'][h], s = 22, color = COLORS[1], label = f'harness checkpoint save, every 10 min ({h.sum()} runs)',
               zorder = 3, edgecolor = SURFACE, linewidth = 1)
    ax.scatter(hours[~h], soak['peak'][~h], s = 22, color = COLORS[0], label = f'device jitter ({(~h).sum()} runs)', zorder = 3,
               edgecolor = SURFACE, linewidth = 1)
    ax.axhline(10, color = INK, lw = 1, ls = '--')
    ax.annotate('10 ms tick', (1.0, 10), xycoords = ('axes fraction', 'data'), xytext = (2, 3), textcoords = 'offset points', fontsize = 7.5)
    ax.set_yscale('log')
    ax.set_xlabel('Hours into the soak')
    ax.set_ylabel('Worst tick start delay in the run (ms, log)')
    ax.legend(fontsize = 8, loc = 'upper left')
    ax.set_title('Missed ticks: the big ones are the test harness saving every 10 min, not inference', loc = 'left', fontsize = 9.5,
                 fontweight = 'bold', color = INK)
    save(fig, 'D04_soak_stalls.png')


def plot_jitter(conditions: dict[str, np.ndarray]) -> None:
    fig, ax = plt.subplots(figsize = (7.2, 3.3))
    for (name, step), color in zip(conditions.items(), COLORS):
        x = np.sort(step)
        ccdf = 1 - np.arange(len(x)) / len(x)
        ax.step(x, ccdf, where = 'post', color = color, lw = 1.8, label = f'{name}: {int((step > 5).sum())} steps > 5 ms, {int((step > 10).sum())} > 10 ms')
    ax.set_yscale('log')
    ax.set_xlim(1.5, 20)
    ax.axvline(10, color = INK, lw = 1, ls = '--')
    ax.set_xlabel('Step time (ms): window, copy, engine, copy back')
    ax.set_ylabel('Share of steps slower (log)')
    ax.legend(fontsize = 7.5, loc = 'upper right')
    ax.set_title('Jitter is the same with or without GC freezing and core pinning', loc = 'left', fontsize = 9.5, fontweight = 'bold',
                 color = INK)
    save(fig, 'D04_jitter_conditions.png')


def plot_budget(d04: dict, now: dict) -> None:
    """D04's budget (stand-in weights, TCN-VAE in PyTorch, LOF) against the deployed layer (latency_budget.py, one seed),
    and the JME tick with and without the awareness loop running beside it."""
    rows = [('JME engine (both legs)', 'B1 engine (two legs)', 'JME engine (both legs)'),
            ('LSTM-VAE encoder\n(PyTorch)', 'LSTM-VAE encoder, fp32', 'LSTM-VAE encoder, PyTorch'),
            ('TCN-VAE encoder\n(PyTorch -> TensorRT)', 'TCN-VAE encoder, fp32', 'TCN-VAE encoder, TensorRT'),
            ('Novelty scores\n(LOF dropped, E42)', next(k for k in d04 if k.startswith('novelty scores')),
             'novelty scores (Mahalanobis + variance)'),
            (f"Regime classifier\n({now['n_trees']} trees)", 'regime classifier (183 trees)', 'regime classifier'),
            ('Smoothing, u, regime', 'causal median + u + regime', 'causal median + u + regime'),
            ('Awareness step,\nwhole window', 'awareness total per window (fp32 encoders, medians summed)', 'awareness step (whole window)')]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize = (10.4, 3.9), gridspec_kw = {'width_ratios': [2.2, 1]})
    y = np.arange(len(rows))[::-1].astype(float)
    old = [d04[k]['median'] for _, k, _ in rows]
    new = [now[k]['median'] for _, _, k in rows]
    p99 = [now[k]['p99'] for _, _, k in rows]
    ax.barh(y + 0.19, old, height = 0.36, color = GRID, edgecolor = MUTED, linewidth = 0.6, zorder = 3, label = 'D04 (Oct 27)')
    ax.barh(y - 0.19, new, height = 0.36, color = COLORS[0], zorder = 3, label = f"deployed now (seed {now['seed']})")
    for yi, o, n, p in zip(y, old, new, p99):
        ax.annotate(f'{o:.2f}', (o, yi + 0.19), xytext = (3, 0), textcoords = 'offset points', va = 'center', fontsize = 7,
                    color = MUTED)
        ax.annotate(f'{n:.2f} ms (p99 {p:.2f})', (n, yi - 0.19), xytext = (3, 0), textcoords = 'offset points', va = 'center',
                    fontsize = 7.5, color = INK)
    ax.set_yticks(y, [r[0] for r in rows], fontsize = 8)
    ax.axhline(y[-1] + 0.5, color = MUTED, lw = 0.6)
    ax.axvline(10, color = INK, lw = 1, ls = '--')
    ax.annotate('10 ms JME tick', (10, y[0] + 0.55), xytext = (3, 0), textcoords = 'offset points', fontsize = 7.5)
    ax.set_xlim(0, 24)
    ax.set_xlabel('Median time per call, batch 1 (ms), default dynamic GPU clock; the awareness step runs every 50 ms')
    ax.grid(axis = 'y', visible = False)
    ax.legend(fontsize = 8, loc = 'center right')
    ax.set_title(f"Awareness step {old[-1]:.1f} → {new[-1]:.1f} ms: TensorRT TCN-VAE, no LOF, one GPU wait", loc = 'left',
                 fontsize = 9.5, fontweight = 'bold', color = INK)

    loops = {'JME alone': now['two loops, JME alone'], 'JME + awareness\nthread': now['two loops, JME + awareness thread']}
    x = np.arange(len(loops))
    for i, (metric, label) in enumerate((('JME call', 'JME call'), ('JME tick start delay', 'tick start delay'))):
        med = [v[metric]['median'] for v in loops.values()]
        p99s = [v[metric]['p99'] for v in loops.values()]
        offset = (i - 0.5) * 0.36
        ax2.bar(x + offset, p99s, width = 0.34, color = COLORS[i], zorder = 3, label = f'{label}, p99')
        for xi, m, p in zip(x, med, p99s):
            ax2.annotate(f'{p:.2f}\n(med {m:.2f})', (xi + offset, p), xytext = (0, 2), textcoords = 'offset points', ha = 'center',
                         fontsize = 7, color = INK)
    ax2.axhline(10, color = INK, lw = 1, ls = '--')
    ax2.annotate('10 ms tick', (1.0, 10), xycoords = ('axes fraction', 'data'), xytext = (-2, 3), textcoords = 'offset points',
                 ha = 'right', fontsize = 7.5)
    ax2.set_xticks(x, list(loops), fontsize = 8)
    ax2.set_ylabel('ms')
    ax2.set_ylim(0, 14)
    ax2.grid(axis = 'x', visible = False)
    ax2.legend(fontsize = 7.5, loc = 'upper left', ncols = 2)
    both = now['two loops, JME + awareness thread']
    late, seconds = both['JME ticks started > 10 ms late'], round(both['JME ticks'] / 100)
    ax2.set_title(f'Both loops at once ({seconds} s each):\n{late} JME ticks over 10 ms late', loc = 'left',
                  fontsize = 9, color = INK)
    fig.tight_layout()
    save(fig, 'D04_latency_budget.png')


def plot_thermal(teg: pd.DataFrame, soak_start: pd.Timestamp) -> None:
    hours = (teg['time'] - teg['time'].iloc[0]).dt.total_seconds() / 3600
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize = (9.6, 3.0))
    smooth = lambda s: s.rolling(60, min_periods = 1).median()            # noqa: E731  (1 min)
    ax1.plot(hours, smooth(teg['tj_c']), color = COLORS[1], lw = 1.6, label = 'junction (tj)')
    ax1.plot(hours, smooth(teg['gpu_c']), color = COLORS[0], lw = 1.2, label = 'GPU')
    ax1.set_ylabel('Temperature (°C, 1 min median)')
    ax1.legend(fontsize = 8, loc = 'upper right')
    ax2.plot(hours, smooth(teg['power_mw']) / 1000, color = COLORS[0], lw = 1.6)
    ax2.set_ylabel('Board input power (W, 1 min median)')
    soak_h = (soak_start - teg['time'].iloc[0]).total_seconds() / 3600
    for ax in (ax1, ax2):
        ax.axvline(soak_h, color = MUTED, lw = 1, ls = ':')
        ax.annotate('soak starts', (soak_h, ax.get_ylim()[1]), xytext = (3, -10), textcoords = 'offset points', fontsize = 7.5,
                    color = MUTED)
        ax.set_xlabel('Hours since the battery started')
    ax1.set_title(f'Temperature: max tj {teg["tj_c"].max():.1f} °C', loc = 'left', fontsize = 9, color = INK)
    ax2.set_title(f'Power: median {teg["power_mw"].median() / 1000:.1f} W', loc = 'left', fontsize = 9, color = INK)
    fig.tight_layout()
    save(fig, 'D04_thermal_power.png')


def report_device(budget: dict) -> None:
    """D04's soak, jitter, fp16, budget and thermal numbers, and their figures (needs the battery's outputs pulled here)."""
    pd.set_option('display.width', 200)
    soak = get_soak()
    step, missed = soak['step'], soak['missed']
    own = missed & ~soak['in_harness']
    hours = np.arange(len(step)) // 360_000
    print(f"SOAK: {len(step):,} ticks (12 h), missed {int(missed.sum())} ({missed.mean():.1e})")
    print(f"  harness-save runs: {int(soak['harness_run'].sum())}, peak delay {soak['peak'][soak['harness_run']].min():.0f}"
          f"-{soak['peak'][soak['harness_run']].max():.0f} ms, {int(soak['in_harness'].sum())} missed ticks")
    print(f"  device's own misses: {int(own.sum())} ({own.mean():.1e}) in {int((~soak['harness_run']).sum())} runs; "
          f"steps > 10 ms {int((step > 10).sum())} ({(step > 10).mean():.1e}), > 5 ms {int((step > 5).sum())}")
    print(f"  step median {np.median(step):.2f}, p99 {np.percentile(step, 99):.2f}, p99.99 {np.percentile(step, 99.99):.2f}, max {step.max():.1f} ms")
    per_hour = pd.DataFrame({'hour': range(12), 'step p99': [np.percentile(step[hours == h], 99) for h in range(12)],
                             'step p99.99': [np.percentile(step[hours == h], 99.99) for h in range(12)],
                             "device's own misses": [int(own[hours == h].sum()) for h in range(12)]})
    print(per_hour.round(2).to_string(index = False))
    rss = soak['rss']
    print(f"  resident memory: {rss[1, 1]:.0f} MB at 1 min, {rss[-1, 1]:.0f} MB at 12 h (max {rss[:, 1].max():.0f})")

    conditions = {name: get_steps(folder) for name, folder in CONDITIONS.items()}
    print('\nJITTER (dev replay, calibrated, flat out):')
    print(pd.DataFrame({k: describe(v) for k, v in conditions.items()}).T.round(2).to_string())

    fp16, fp32 = get_steps('jetson_fp16'), np.concatenate(
        [np.load(ROOT / 'predictions' / 'jitter_baseline' / f'{s}.npz')['step_ms'] for s in sr.DEV])
    diffs = []
    for s in sr.DEV:
        a = np.load(ROOT / 'predictions' / 'jetson' / f'{s}.npz')['pred_calibrated']
        b = np.load(ROOT / 'predictions' / 'jetson_fp16' / f'{s}.npz')['pred_calibrated']
        if not np.array_equal(np.isfinite(a), np.isfinite(b)):
            raise AssertionError(f'{s}: fp16 and fp32 replays predicted on different samples')
        diffs.append(np.abs(a - b)[np.isfinite(a)])
    d = np.concatenate(diffs)
    print(f'\nFP16 vs FP32 on the dev replay: {len(d):,} predictions, max |diff| {d.max():.2e}, p99.9 {np.percentile(d, 99.9):.2e} N m/kg; '
          f'step median {np.median(fp16):.2f} vs {np.median(fp32):.2f} ms, p99 {np.percentile(fp16, 99):.2f} vs {np.percentile(fp32, 99):.2f}')
    dev = ar.get_subjects('dev')
    sign = ar.get_sign(pd.concat([ar.get_rows(s, 'reference') for s in dev]))
    for source in ('jetson', 'jetson_fp16'):
        rows = pd.concat([ar.get_rows(s, source) for s in dev], ignore_index = True)
        rows[['trq_est', 'moment_t', 'moment_lag']] *= sign
        rows['pooled'] = 'all'
        t = ar.score(rows, ['pooled'])
        print(f"  {source}: B1 calibrated R² {t['B1 calibrated r2'].iloc[0]:.4f}, RMSE {t['B1 calibrated rmse'].iloc[0]:.4f}")

    print('\nLATENCY BUDGET (median / p99 ms):')
    for k, v in budget.items():
        print(f"  {k:58s} {v['median']:6.2f} {v.get('p99', float('nan')):6.2f}")

    teg = get_tegrastats()
    soak_start = pd.Timestamp('2026-10-27 19:33:34')
    s = teg[teg['time'] >= soak_start]
    print(f"\nTEGRASTATS ({len(teg):,} s): tj max {teg['tj_c'].max():.1f} °C, during soak median {s['tj_c'].median():.1f} "
          f"(first hour {s[s['time'] < soak_start + pd.Timedelta('1h')]['tj_c'].median():.1f}, last hour "
          f"{s[s['time'] > s['time'].max() - pd.Timedelta('1h')]['tj_c'].median():.1f}); power median {teg['power_mw'].median() / 1000:.2f} W, "
          f"max {teg['power_mw'].max() / 1000:.2f} W; RAM used {teg['ram_mb'].min()}-{teg['ram_mb'].max()} MB of 7620")

    plot_soak(soak)
    plot_jitter(conditions)
    plot_thermal(teg, soak_start)


def main() -> None:
    FIGURES.mkdir(parents = True, exist_ok = True)
    budget = pd.read_json(ROOT / 'latency_budget.json').to_dict()
    plot_budget(budget, json.loads(DEPLOYED_BUDGET.read_text()))
    if '--budget' not in sys.argv:                                     # the soak / jitter outputs stay on the Jetson
        report_device(budget)


if __name__ == '__main__':
    main()

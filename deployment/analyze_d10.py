"""D10 and later: treadmill walking on the lab exo through the runnable D08 short list (and, with --lab, the Lab
Model), against a Sci-Rob reference curve.

    python deployment/analyze_d10.py template data/exo_walk/<session>        # bouts -> annotations.template.json, new D
    python deployment/analyze_d10.py reference                               # Sci-Rob reference curves (cached in results/)
    python deployment/analyze_d10.py analyze data/exo_walk/<session> [--lab] # metrics, verdicts, figures

Each session is its own deployment experiment: ``template`` takes the next free D number (after the highest
``docs/D<NN>_*.md``), writes it to the template as ``experiment``, and creates ``docs/D<NN>_lab_exo_<session>.md`` (D10's
protocol, hypotheses and metrics; results pending) with its row in ``docs/EXPERIMENTS.md``. A session without
``experiment`` (the 2026-11-05 treadmill recording) is D10.

``template`` marks still and walking bouts from the hip angles (rolling 2 s SD of each hip angle, averaged over legs,
above 3 deg = walking; walking bouts under 20 s and still bouts under 3 s dropped) and writes a template to check and save as
``annotations.json``. Each walking segment carries ``speed_mps`` (a number, or null when the treadmill speed is not
known) and may be split into parts by hand. Calibration: the first still bout (1 s in, at most 4 s) zeroes the angle;
the first 30 s of walking rotate the thigh IMUs into the Nature frame (standing fixes only gravity, not the rotation
about it).

``analyze`` follows D10's Method. Per walking segment and model seed:
- predictions through main.py's 6 Hz output filter, interpolated between ticks, and shifted 50 ms back (``HIP_DELAY``);
  the Lab Model estimates the present sample and is not shifted;
- strides from one peak hip flexion to the next per leg (the angle's minima, 8 deg prominent, at least 0.8 s apart);
  strides with a filled sample, inside the calibration bout, or longer than 1.5x the segment's median dropped; each
  resampled to 101 points.
The reference is Sci-Rob inverse dynamics on AB15-AB24 treadmill level walking, segmented the same way from the hip
encoder, averaged per person and then across people, sign flipped to flexion-positive. A segment with a known speed is
matched to that speed; one without (D10's recording, 2026-11-05) to the reference speed whose median stride time is
closest to the segment's.

With ``--lab`` the Lab Model (``exo_sd_replay.py lab``: as deployed and with the hip-angle sign flipped, one run
each) joins the metrics and every figure; the hypotheses stay judged on the four short-list models.

Writes, for experiment D<NN>, ``deployment/results/d<nn>_metrics.csv`` (model, seed, segment: r, RMS, peaks and ratios,
stride SD, strides), ``d<nn>_pairwise.csv``, ``d<nn>_device.csv`` (Jetson vs laptop, when ``predictions/jetson/``
exists), and ``docs/figures/D<NN>_strides.png``, ``D<NN>_peaks.png`` and ``D<NN>_model_comparison.png`` (D09's model
traces); prints the verdict of every hypothesis.
"""
import argparse
import json
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import numpy.typing as npt  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.signal import find_peaks  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plot_exo_walk as pew  # noqa: E402
import read_sd_log as rsl  # noqa: E402
import exo_sd_replay as esr  # noqa: E402

RATE_HZ = 200
DELAY = 10                                                    # HIP_DELAY: our estimate refers to 50 ms earlier
PHASE = np.linspace(0, 100, 101)                              # % stride, peak flexion to peak flexion
MODELS = ['ft_nature_bilateral_aug', 'scirob_bilateral', 'scirob_hip_thigh', 'nature_bilateral_aug']
DEVICE_DATA = MODELS[:3]                                      # trained on Sci-Rob data (H4)
LAB = ['lab_model', 'lab_model_angle_flipped']                # one run each, no seeds (exo_sd_replay.py lab)
SEEDS = (0, 1, 2)
REF_SPEEDS = (0.75, 0.8, 1.0, 1.2, 1.25, 1.4, 1.5, 1.6, 1.75)  # m/s, Sci-Rob treadmill speeds of AB15-AB24
REF_PEOPLE = [f'AB{i}' for i in range(15, 25)]                # train + validation; AB25-AB34 are spent (D08)
MIN_PEOPLE = 5
CALIB_WALK_S = 30.0
MOLINARO = HERE.parent / 'data' / 'molinaro-raw'
RESULTS = HERE / 'results'
REFERENCE = RESULTS / 'd10_reference.npz'
DOCS = HERE / 'docs'
FIG = DOCS / 'figures'
D09_PAIRWISE_MAX = 0.19                                       # D09 walk + squat pairwise RMS, N m/kg (H5)


def get_bouts(t: npt.NDArray, angle_deg: npt.NDArray) -> list[tuple[str, float, float]]:
    """(label, start s, end s) of still and walking bouts, in time order, from the rolling 2 s SD of each hip angle
    (n, 2) at 100 Hz."""
    w = 2 * 100
    # per leg, then averaged: the legs swing in antiphase, so the SD of their mean nearly cancels while walking
    sd = pd.DataFrame(angle_deg).rolling(w, center = True, min_periods = w // 2).std().mean(axis = 1).to_numpy()
    walking = sd > 3.0
    bounds = np.r_[0, np.flatnonzero(np.diff(walking.astype(int))) + 1, len(t)]
    bouts = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        label = 'walk' if walking[a] else 'stand'
        if t[b - 1] - t[a] >= (20.0 if label == 'walk' else 3.0):
            bouts.append((label, float(t[a]), float(t[b - 1])))
    return bouts


def get_calibration(bouts: list[tuple[str, float, float]]) -> dict[str, list[float]]:
    """The converter's calibration windows (s) from ``get_bouts``: the first still bout, trimmed (angle zero and
    gravity up), and the first ``CALIB_WALK_S`` of the first walk (rotation about gravity)."""
    walks = [b for b in bouts if b[0] == 'walk']
    stands = [b for b in bouts if b[0] == 'stand']
    if not walks or not stands:
        raise ValueError(f'found {len(walks)} walking and {len(stands)} still bouts; set the calibration windows by hand')
    (_, wa, wb), (_, sa, sb) = walks[0], stands[0]
    return {'thigh_imu_walk': [round(wa, 1), round(min(wa + CALIB_WALK_S, wb), 1)],
            'hip_angle_zero_stand': [round(sa + 1.0, 1), round(min(sb - 0.5, sa + 5.0), 1)]}


def get_experiment(notes: dict) -> str:
    """The session's deployment experiment, e.g. 'D11'; sessions from before the field existed are D10."""
    return notes.get('experiment', 'D10')


def get_next_experiment() -> str:
    """The D number after the highest docs/D<NN>_*.md."""
    numbers = [int(p.name[1:3]) for p in DOCS.glob('D[0-9][0-9]_*.md')]
    return f'D{max(numbers, default = 0) + 1:02d}'


def write_experiment_doc(experiment: str, session: Path, notes: dict) -> Path:
    """docs/<experiment>_lab_exo_<session>.md and its row in EXPERIMENTS.md, unless the doc exists. Results pending."""
    found = sorted(DOCS.glob(f'{experiment}_*.md'))
    out = found[0] if found else DOCS / f'{experiment}_lab_exo_{session.name}.md'
    if not found:
        session_rel = Path(os.path.relpath(session.resolve(), HERE.parent))
        nn = experiment.lower()
        out.write_text(f"""# {experiment}: Lab-exo treadmill session {session.name}, replayed through the D08 short list

| Field | Value |
|---|---|
| ID | {experiment} |
| Date | {pd.Timestamp.today():%Y-%m-%d} (recorded; analysis pending) |
| Dataset | `{session_rel}/` (git-ignored): `{notes['recording']}` read-only, segments in `annotations.json` |
| Firmware | {notes['firmware']} |
| Status | Recorded; analysis pending |
| Sources | [D10](D10_lab_exo_treadmill_replay.md): protocol, hypotheses H1–H5, metrics and method, unchanged |
| Code | `deployment/run_d10.sh {session_rel} [--no-jetson] [--lab]` (`read_sd_log.py`, `exo_sd_replay.py`, `analyze_d10.py`) |
| Runs | `ml/nature/estimator/runs/d08/{{ft_nature_bilateral_aug,scirob_bilateral,scirob_hip_thigh,nature_bilateral_aug}}_s{{0,1,2}}`; with `--lab`, the Lab Model (recorded pelvis IMU) |

## Goal

Repeat D10 on a new treadmill session.

## Result

Pending. `run_d10.sh` writes `deployment/results/{nn}_*.csv` and:

![Model traces](figures/{experiment}_model_comparison.png)

![Stride-averaged curves](figures/{experiment}_strides.png)

![Peaks](figures/{experiment}_peaks.png)

## Conclusion

Pending.
""")
        index = DOCS / 'EXPERIMENTS.md'
        lines = index.read_text().splitlines(keepends = True)
        last = max(i for i, line in enumerate(lines) if line.startswith('| [D'))
        lines.insert(last + 1, f'| [{experiment}]({out.name}) | {pd.Timestamp.today():%b} {pd.Timestamp.today().day} | '
                               f'Lab-exo treadmill session {session.name} through the D08 short list (D10\'s protocol) | '
                               'Recorded; analysis pending |\n')
        index.write_text(''.join(lines))
    return out


def write_template(session: Path) -> Path:
    """annotations.template.json from the recording's bouts, and the session's experiment doc (see module docstring)."""
    raw = sorted((session / 'raw').glob('*.bin'), key = lambda p: p.stat().st_mtime)
    if not raw:
        raise FileNotFoundError(f'no raw/*.bin in {session}')
    records, _ = rsl.read_sd_log(raw[-1])
    t, f, _ = esr.get_uniform(records)
    bouts = get_bouts(t, np.column_stack([f[f'{s}_motor_pos'] for s in esr.SIDES]))
    walks = [b for b in bouts if b[0] == 'walk']
    stands = [b for b in bouts if b[0] == 'stand']
    if not walks or not stands:
        raise ValueError(f'found {len(walks)} walking and {len(stands)} still bouts; set the segments by hand')
    segments = [{'label': label, 'start_s': round(a, 1), 'end_s': round(b, 1), **({'speed_mps': None} if label == 'walk' else {})}
                for label, a, b in bouts]
    previous = [json.loads(p.read_text()) for p in (session / 'annotations.json', session / 'annotations.template.json')
                if p.exists()]
    experiment = previous[0]['experiment'] if previous and 'experiment' in previous[0] else get_next_experiment()
    firmware = ('HipExoController 7ae7593 onward layout (51 floats, pelvis IMU)' if 'pelvis_acc_x' in f
                else 'HipExoController 61d53e8..7b6d329 layout (39 floats, no pelvis IMU)')
    notes = {'experiment': experiment, 'recording': f'raw/{raw[-1].name}', 'wearer': 'Darius', 'firmware': firmware,
             'settings': 'board power on, control mode (top-right switch) off: zero torque',
             'times_s': 'seconds after power-on (time_ms / 1000); bouts detected by analyze_d10.py template: CHECK',
             'segments': segments,
             'calibration': get_calibration(bouts)}
    out = session / 'annotations.template.json'
    out.write_text(json.dumps(notes, indent = 2) + '\n')
    print(f'{experiment}: {write_experiment_doc(experiment, session, notes)}')
    for s in segments:
        print(f"  {s['label']:5s} {s['start_s']:7.1f}-{s['end_s']:7.1f} s ({s['end_s'] - s['start_s']:5.1f} s)")
    print(f'{out}: check the bouts (split walking into parts if the speed changed), then save it as annotations.json')
    return out


def get_strides(angle_deg: npt.NDArray, valid: npt.NDArray) -> list[tuple[int, int]]:
    """(start, end) sample indices at 200 Hz between consecutive peak flexions (the angle's minima) of one leg, kept
    when every sample is valid and the stride is at most 1.5x the median length."""
    peaks, _ = find_peaks(-angle_deg, distance = int(0.8 * RATE_HZ), prominence = 8.0)
    pairs = [(a, b) for a, b in zip(peaks[:-1], peaks[1:]) if valid[a:b + 1].all()]
    if pairs:
        median = np.median([b - a for a, b in pairs])
        pairs = [(a, b) for a, b in pairs if b - a <= 1.5 * median]
    return pairs


def get_normalized(x: npt.NDArray, strides: list[tuple[int, int]]) -> npt.NDArray:
    """Each stride of a (n,) signal resampled to 101 points: (strides, 101)."""
    out = np.array([np.interp(PHASE, np.linspace(0, 100, b - a + 1), x[a:b + 1]) for a, b in strides])
    return out.reshape(len(strides), len(PHASE))


def get_speed_tag(speed: float) -> str:
    """1.0 -> 'S1p0', 0.8 -> 'S0p8', 1.25 -> 'S1p25' (Molinaro trial names)."""
    text = f'{speed:.2f}'.rstrip('0')
    return 'S' + (text + '0' if text.endswith('.') else text).replace('.', 'p')


def build_reference() -> dict[str, npt.NDArray]:
    """Sci-Rob reference per speed with at least MIN_PEOPLE people: mean stride curve over people (101,) N m/kg
    flexion-positive, its SD over people, the median per-stride peak flexion and extension, and the median stride
    time (s), each averaged over people. Cached in REFERENCE."""
    out: dict[str, npt.NDArray] = {}
    for speed in REF_SPEEDS:
        tag = get_speed_tag(speed)
        per_person, flex, ext, stride_s = [], [], [], []
        for person in REF_PEOPLE:
            curves, lengths = [], []
            for trial in sorted((MOLINARO / person).glob(f'LG_C0p0_{tag}_*')):
                exo = pd.read_csv(trial / 'exo.csv', usecols = ['enc_angle_l', 'enc_angle_r'])
                moment = pd.read_csv(trial / 'moment.csv', usecols = ['hip_moment_l', 'hip_moment_r'])
                n = min(len(exo), len(moment))
                for s in 'lr':
                    angle = np.rad2deg(exo[f'enc_angle_{s}'].to_numpy(np.float64)[:n])           # flexion-negative
                    m = -moment[f'hip_moment_{s}'].to_numpy(np.float64)[:n]                         # -> flexion-positive
                    strides = get_strides(angle, np.isfinite(angle) & np.isfinite(m))
                    curves.append(get_normalized(m, strides))
                    lengths += [(b - a) / RATE_HZ for a, b in strides]
            curves = np.concatenate(curves) if curves else np.empty((0, len(PHASE)))
            if len(curves) >= 5:
                per_person.append(curves.mean(0))
                flex.append(np.median(curves.max(1)))
                ext.append(np.median(curves.min(1)))
                stride_s.append(np.median(lengths))
        if len(per_person) >= MIN_PEOPLE:
            per_person = np.stack(per_person)                                                     # (P, 101)
            out[f'{tag}_mean'], out[f'{tag}_sd'] = per_person.mean(0), per_person.std(0)
            out[f'{tag}_peaks'] = np.array([np.mean(flex), np.mean(ext)])
            out[f'{tag}_stride_s'] = np.array(np.mean(stride_s))
            out[f'{tag}_people'] = np.array(len(per_person))
            print(f'reference {tag}: {len(per_person)} people, stride {np.mean(stride_s):.2f} s, '
                  f'peak flexion {np.mean(flex):+.3f}, extension {np.mean(ext):+.3f} N m/kg')
    RESULTS.mkdir(parents = True, exist_ok = True)
    np.savez(REFERENCE, **out)
    return out


def load_reference() -> dict[str, npt.NDArray]:
    """The cached reference, rebuilt when missing or from an older layout."""
    ref = dict(np.load(REFERENCE)) if REFERENCE.exists() else {}
    if not any(k.endswith('_stride_s') for k in ref):
        ref = build_reference()
    return ref


def get_ref_speeds(ref: dict) -> dict[float, float]:
    """Reference speed (m/s) -> median stride time (s)."""
    return {s: float(ref[f'{get_speed_tag(s)}_stride_s']) for s in REF_SPEEDS if f'{get_speed_tag(s)}_stride_s' in ref}


def get_parts(session: Path, notes: dict, ref: dict) -> list[dict]:
    """Walking segments with each leg's strides (200 Hz indices), their median stride time, and the matched reference
    speed (given, or the closest stride time)."""
    conv = np.load(next((session / 'converted').glob('*.npz')))
    t, angle, filled = conv['t_s'], conv['x_calibrated'][:, :, 0].astype(np.float64), conv['filled']
    ca, cb = notes['calibration']['thigh_imu_walk']
    usable = ~filled & ~((t >= ca) & (t < cb))                            # the calibration bout is not compared
    ref_speeds = get_ref_speeds(ref)
    parts = []
    for k, seg in enumerate(s for s in notes['segments'] if s['label'] == 'walk'):
        idx = np.flatnonzero((t >= seg['start_s']) & (t < seg['end_s']))  # contiguous
        legs = {leg: [(idx[0] + i, idx[0] + j) for i, j in get_strides(angle[idx, leg], usable[idx])] for leg in range(2)}
        lengths = [(b - a) / RATE_HZ for s in legs.values() for a, b in s]
        if len(lengths) >= 10:
            stride_s = float(np.median(lengths))
            given = seg.get('speed_mps')
            speed = given if given is not None else min(ref_speeds, key = lambda s: abs(ref_speeds[s] - stride_s))
            if get_speed_tag(speed) + '_mean' not in ref:
                raise ValueError(f'no reference at {speed} m/s')
            parts.append({'part': f'walk {k + 1}', 'start_s': seg['start_s'], 'end_s': seg['end_s'], 'legs': legs,
                          'stride_s': stride_s, 'ref_speed': speed, 'speed_known': given is not None})
    return parts


def get_runs(model: str) -> list[tuple[int, str]]:
    """(seed, run name) of a model: three seeds, or the Lab Model's single run as seed 0."""
    return [(0, model)] if model in LAB else [(s, f'{model}_s{s}') for s in SEEDS]


def get_dense(pred: npt.NDArray, delay: int) -> npt.NDArray:
    """A (N, 2) prediction on ticks -> 6 Hz output-filtered, interpolated to every 200 Hz sample, and shifted ``delay``
    samples back to the time it estimates (sample i holds the estimate made at i + delay); NaN where undefined."""
    filtered = pew.get_filtered(pred)
    out = np.full(pred.shape, np.nan)
    i = np.arange(len(pred))
    for leg in range(2):
        ok = np.flatnonzero(np.isfinite(filtered[:, leg]))
        out[:len(pred) - delay, leg] = np.interp(i, ok, filtered[ok, leg], left = np.nan, right = np.nan)[delay:]
    return out


def get_model_curves(session: Path, source: str, parts: list[dict], models: list[str]) -> dict[tuple[str, int, str], npt.NDArray]:
    """(model, seed, part) -> normalized strides of both legs (strides, 101), output-filtered and delay-aligned."""
    curves = {}
    for model in models:
        for seed, run in get_runs(model):
            f = next((session / 'predictions' / source).glob(f'*__{run}.npz'), None)
            if f is not None:
                dense = get_dense(np.load(f)['pred'], 0 if model in LAB else DELAY)
                for p in parts:
                    c = np.concatenate([get_normalized(dense[:, leg], s) for leg, s in p['legs'].items()])
                    if not np.isfinite(c).all():
                        raise FloatingPointError(f'{f.name} {p["part"]}: a stride has no prediction')
                    curves[(model, seed, p['part'])] = c
    return curves


def get_metrics(curves: dict, parts: list[dict], ref: dict) -> pd.DataFrame:
    """One row per (model, seed, part): the D10 metrics."""
    info = {p['part']: p for p in parts}
    rows = []
    for (model, seed, part), c in curves.items():
        p = info[part]
        tag = get_speed_tag(p['ref_speed'])
        mean, rmean = c.mean(0), ref[f'{tag}_mean']
        rflex, rext = ref[f'{tag}_peaks']
        flex, ext = np.median(c.max(1)), np.median(c.min(1))
        rows.append({'model': model, 'seed': seed, 'part': part, 'stride_s': p['stride_s'], 'ref_speed_mps': p['ref_speed'],
                     'speed_known': p['speed_known'], 'strides': len(c),
                     'r': float(np.corrcoef(mean, rmean)[0, 1]), 'rms': float(np.sqrt(np.mean((mean - rmean) ** 2))),
                     'peak_flex': flex, 'peak_ext': ext, 'ref_flex': rflex, 'ref_ext': rext,
                     'flex_ratio': flex / rflex, 'ext_ratio': ext / rext, 'stride_sd': float(c.std(0).mean())})
    return pd.DataFrame(rows)


def get_pairwise(curves: dict) -> pd.DataFrame:
    """RMS difference between models' stride-averaged curves (mean over seeds) per part."""
    rows = []
    for part in sorted({k[2] for k in curves}):
        means = {m: np.mean([curves[(m, s, part)].mean(0) for s in SEEDS if (m, s, part) in curves], 0)
                 for m in dict.fromkeys(k[0] for k in curves) if (m, 0, part) in curves}
        names = list(means)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                rows.append({'part': part, 'a': a, 'b': b, 'rms': float(np.sqrt(np.mean((means[a] - means[b]) ** 2)))})
    return pd.DataFrame(rows)


def get_device(session: Path) -> pd.DataFrame:
    """Jetson vs laptop per run: absolute difference on the shared ticks and the Jetson step latency."""
    rows = []
    for f in sorted((session / 'predictions' / 'jetson').glob('*.npz')):
        lap = session / 'predictions' / 'laptop' / f.name
        if lap.exists():
            j, l = np.load(f), np.load(lap)
            if (np.isfinite(j['pred']) != np.isfinite(l['pred'])).any():
                raise ValueError(f'{f.name}: Jetson and laptop predicted on different ticks')
            both = np.isfinite(j['pred'])
            d = np.abs(j['pred'][both] - l['pred'][both])
            rows.append({'run': f.stem.split('__')[-1], 'ticks_per_leg': int(both[:, 0].sum()), 'max': d.max(),
                         'p99': np.percentile(d, 99), 'median': np.median(d),
                         'step_ms_median': float(np.median(j['step_ms'])), 'step_ms_p99': float(np.percentile(j['step_ms'], 99)),
                         'engine_ms_median': float(np.median(j['engine_ms']))})
    return pd.DataFrame(rows)


def print_verdicts(metrics: pd.DataFrame, pairwise: pd.DataFrame, device: pd.DataFrame) -> None:
    """H1-H5 as fixed in D10 (seed means), on the four short-list models only. Without known speeds, H2 is judged on
    every part and H3 on stride time."""
    metrics = metrics[metrics['model'].isin(MODELS)]
    pairwise = pairwise[pairwise['a'].isin(MODELS) & pairwise['b'].isin(MODELS)] if len(pairwise) else pairwise
    by = metrics.groupby(['model', 'part']).mean(numeric_only = True).reset_index()
    if len(device):
        ok = (device['max'] <= 2e-3).all() and (device['step_ms_p99'] <= 10).all()
        print(f'H1 device = laptop: {"holds" if ok else "FAILS"} (max {device["max"].max():.1e} N m/kg, '
              f'step p99 up to {device["step_ms_p99"].max():.2f} ms, {len(device)} runs)')
    else:
        print('H1 device = laptop: not judged (no predictions/jetson)')
    print(f'H2 shape (r >= 0.8, every model and part): {"holds" if (by["r"] >= 0.8).all() else "FAILS"}; '
          + ', '.join(f'{r.model} {r.part} r {r.r:.2f}' for r in by.itertuples()))
    parts = by.groupby('part')['stride_s'].first().sort_values(ascending = False)              # slowest first
    if len(parts) >= 2:
        mono = {m: all((np.diff(g.set_index('part').loc[parts.index, k].abs()) > 0).all() for k in ('peak_flex', 'peak_ext'))
                for m, g in by.groupby('model')}
        print(f'H3 peaks grow as strides shorten ({", ".join(f"{p} {s:.2f} s" for p, s in parts.items())}): '
              f'{"holds" if all(mono.values()) else "FAILS"}; ' + ', '.join(f'{m} {"yes" if v else "no"}' for m, v in mono.items()))
    dd = by[by['model'].isin(DEVICE_DATA)]
    within = ((dd['flex_ratio'] - 1).abs() <= 0.3) & ((dd['ext_ratio'] - 1).abs() <= 0.3)
    print(f'H4 device-data models within +-30% of the reference peaks: {"holds" if within.all() else "FAILS"}; '
          + '; '.join(f'{r.model} {r.part}: flex x{r.flex_ratio:.2f} ext x{r.ext_ratio:.2f}' for r in by.itertuples()))
    if len(pairwise):
        print(f'H5 pairwise RMS below D09 (max {D09_PAIRWISE_MAX}): {"holds" if (pairwise["rms"] < D09_PAIRWISE_MAX).all() else "FAILS"}; '
              f'range {pairwise["rms"].min():.3f}-{pairwise["rms"].max():.3f} N m/kg')


def style(ax: plt.Axes) -> None:
    ax.grid(axis = 'y', color = pew.GRID, lw = 0.8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color(pew.MUTED)
    ax.tick_params(colors = pew.MUTED, labelsize = 9)


def plot_strides(curves: dict, parts: list[dict], ref: dict, models: list[str], out: Path) -> Path:
    """Stride-averaged curves per part: each model (mean over seeds; thin: seeds) and the matched reference."""
    fig, axes = plt.subplots(1, len(parts), figsize = (4.2 * len(parts), 3.8), sharey = True, squeeze = False)
    for ax, p in zip(axes[0], parts):
        tag = get_speed_tag(p['ref_speed'])
        ax.fill_between(PHASE, ref[f'{tag}_mean'] - ref[f'{tag}_sd'], ref[f'{tag}_mean'] + ref[f'{tag}_sd'], color = pew.GRID, lw = 0)
        ax.plot(PHASE, ref[f'{tag}_mean'], color = pew.INK, lw = 1.6, ls = (0, (3, 2)),
                label = 'Sci-Rob inverse dynamics, AB15–AB24 (mean ± SD over people)')
        n = 0
        for model in models:
            color, ls, name = pew.MODELS[model]
            seeds = [curves[(model, s, p['part'])].mean(0) for s in SEEDS if (model, s, p['part']) in curves]
            for c in seeds:
                ax.plot(PHASE, c, color = color, ls = ls, lw = 0.6, alpha = 0.4)
            if seeds:
                ax.plot(PHASE, np.mean(seeds, 0), color = color, ls = ls, lw = 1.6, label = name)
                n = len(curves[(model, SEEDS[0], p['part'])])
        ax.axhline(0, color = pew.MUTED, lw = 0.8)
        how = 'speed given' if p['speed_known'] else f'matched on stride {p["stride_s"]:.2f} s'
        ax.set_title(f'{p["part"]} ({p["start_s"]:.0f}–{p["end_s"]:.0f} s, {n} strides)\nreference {p["ref_speed"]} m/s, {how}',
                     loc = 'left', color = pew.INK, fontsize = 9.5)
        ax.set_xlabel('% stride, from peak hip flexion', color = pew.INK, fontsize = 9)
        style(ax)
    axes[0, 0].set_ylabel('hip moment (N·m/kg)\nflexion positive', color = pew.INK, fontsize = 9)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon = False, fontsize = 8.5, ncols = 3, loc = 'upper left',
               bbox_to_anchor = (0.01, 0.0))
    fig.suptitle('Lab exo, treadmill, zero torque: stride-averaged estimates (6 Hz output filter, 50 ms delay removed '
                 'from the short list)', color = pew.INK, fontsize = 11, x = 0.01, ha = 'left')
    fig.tight_layout()
    fig.savefig(out, dpi = 150, facecolor = 'white', bbox_inches = 'tight')
    return out


def plot_peaks(metrics: pd.DataFrame, models: list[str], out: Path) -> Path:
    """Median per-stride peak flexion and extension per part (x: stride time): each model (seed mean, bars: seed
    range) and the matched reference."""
    fig, axes = plt.subplots(1, 2, figsize = (10, 3.8))
    ref = metrics.groupby('part')[['stride_s', 'ref_flex', 'ref_ext']].first().sort_values('stride_s')
    for ax, key, rkey, title in ((axes[0], 'peak_flex', 'ref_flex', 'peak flexion'), (axes[1], 'peak_ext', 'ref_ext', 'peak extension')):
        ax.plot(ref['stride_s'], ref[rkey], color = pew.INK, lw = 1.6, ls = (0, (3, 2)), marker = 's', ms = 5,
                label = 'Sci-Rob reference (matched speed)')
        for k, model in enumerate(models):
            g = metrics[metrics['model'] == model].groupby('part')
            if len(g):
                color, ls, name = pew.MODELS[model]
                s = g.agg(x = ('stride_s', 'first'), mean = (key, 'mean'), lo = (key, 'min'), hi = (key, 'max')).sort_values('x')
                ax.errorbar(s['x'] + (k - (len(models) - 1) / 2) * 0.004, s['mean'], yerr = [s['mean'] - s['lo'], s['hi'] - s['mean']],
                            color = color, ls = ls, marker = 'o', ms = 5, lw = 1.4, capsize = 0, label = name)
        ax.set_title(f'median per-stride {title}', loc = 'left', color = pew.INK, fontsize = 10)
        ax.set_xlabel('median stride time of the part (s); shorter = faster', color = pew.INK, fontsize = 9)
        ax.invert_xaxis()
        style(ax)
    axes[0].set_ylabel('N·m/kg, flexion positive', color = pew.INK, fontsize = 9)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon = False, fontsize = 8.5, ncols = 3, loc = 'upper left',
               bbox_to_anchor = (0.01, 0.0))
    fig.tight_layout()
    fig.savefig(out, dpi = 150, facecolor = 'white', bbox_inches = 'tight')
    return out


def plot_comparison(session: Path, parts: list[dict], models: list[str], out: Path, excerpt_s: float = 15.0) -> Path:
    """D09's model traces (plot_exo_walk.plot_comparison, top panels) on the treadmill parts: a ``excerpt_s`` excerpt
    from the middle of each walking part, right leg, mean over seeds, 6 Hz output filter, at the time each model
    outputs it (no delay shift, as D09)."""
    notes = json.loads((session / 'annotations.json').read_text())
    t, preds = pew.load_models(session)
    means = {m: preds[m][:, :, 1].mean(axis = 0) for m in models if m in preds}          # (S, N, 2) -> (N,) right leg
    height_in = 3.1 * len(parts) + 0.6
    fig, axes = plt.subplots(len(parts), 1, figsize = (12, height_in), squeeze = False)
    for ax, p in zip(axes[:, 0], parts):
        mid = (p['start_s'] + p['end_s']) / 2
        a, b = mid - excerpt_s / 2, mid + excerpt_s / 2
        win = (t >= a) & (t < b)
        for m, mean in means.items():
            color, ls, name = pew.MODELS[m]
            ok = win & np.isfinite(mean)
            ax.plot(t[ok], mean[ok], color = color, ls = ls, lw = 1.2, label = name)
        ax.axhline(0, color = pew.MUTED, lw = 0.8)
        ax.set_xlim(a, b)
        ax.set_ylabel('right hip moment (N·m/kg)\nflexion positive', color = pew.INK, fontsize = 9)
        ax.set_title(f'{p["part"]} ({p["start_s"]:.0f}–{p["end_s"]:.0f} s, stride {p["stride_s"]:.2f} s): middle '
                     f'{excerpt_s:.0f} s, mean over seeds, 6 Hz output filter', loc = 'left', color = pew.INK, fontsize = 10)
        style(ax)
    axes[-1, 0].set_xlabel('time after power-on (s)', color = pew.INK, fontsize = 9)
    ncols = 3
    fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon = False, fontsize = 8.5, ncols = ncols, loc = 'lower left',
               bbox_to_anchor = (0.01, 1.0))
    legend_rows = -(-len(means) // ncols)
    lab = next((session / 'predictions' / 'laptop').glob('*__lab_model.npz'), None) if set(LAB) & set(means) else None
    against = f' and the Lab Model (pelvis IMU {np.load(lab)["pelvis"]})' if lab is not None else ''
    fig.suptitle(f'Lab exo, treadmill, zero torque, {Path(notes["recording"]).stem}: runnable D08 short list{against} '
                 '(laptop, PyTorch fp32)', color = pew.INK, fontsize = 11, x = 0.01, y = 1.0 + (0.28 * legend_rows + 0.1) / height_in, ha = 'left', va = 'bottom')
    fig.tight_layout()
    fig.savefig(out, dpi = 150, facecolor = 'white', bbox_inches = 'tight')
    return out


def analyze(session: Path, lab: bool = False) -> None:
    """D10's metrics, verdicts and figures for one annotated, converted, predicted session; ``lab`` adds the Lab
    Model (its predictions must exist)."""
    notes = json.loads((session / 'annotations.json').read_text())
    experiment = get_experiment(notes)
    models = MODELS + (LAB if lab else [])
    if lab and not all(next((session / 'predictions' / 'laptop').glob(f'*__{m}.npz'), None) for m in LAB):
        raise FileNotFoundError(f'--lab: no Lab Model predictions; run exo_sd_replay.py lab {session} --require-pelvis')
    ref = load_reference()
    parts = get_parts(session, notes, ref)
    if not parts:
        raise ValueError('no walking segment with 10 or more usable strides')
    for p in parts:
        print(f'{p["part"]} {p["start_s"]:.0f}-{p["end_s"]:.0f} s: {len(p["legs"][0])} left + {len(p["legs"][1])} right strides, '
              f'median {p["stride_s"]:.2f} s -> reference {p["ref_speed"]} m/s ({"given" if p["speed_known"] else "by stride time"})')
    curves = get_model_curves(session, 'laptop', parts, models)
    if not curves:
        raise FileNotFoundError(f'no laptop predictions in {session / "predictions" / "laptop"}')
    metrics, pairwise, device = get_metrics(curves, parts, ref), get_pairwise(curves), get_device(session)
    RESULTS.mkdir(parents = True, exist_ok = True)
    nn = experiment.lower()
    metrics.to_csv(RESULTS / f'{nn}_metrics.csv', index = False, float_format = '%.4f')
    pairwise.to_csv(RESULTS / f'{nn}_pairwise.csv', index = False, float_format = '%.4f')
    if len(device):
        device.to_csv(RESULTS / f'{nn}_device.csv', index = False, float_format = '%.3g')
    summary = metrics.groupby(['model', 'part']).agg(r = ('r', 'mean'), r_sd = ('r', 'std'), rms = ('rms', 'mean'),
                                                     flex = ('peak_flex', 'mean'), ext = ('peak_ext', 'mean'),
                                                     flex_ratio = ('flex_ratio', 'mean'), ext_ratio = ('ext_ratio', 'mean'),
                                                     stride_sd = ('stride_sd', 'mean'), strides = ('strides', 'first'))
    with pd.option_context('display.width', 200, 'display.precision', 3):
        print(summary)
        print(pairwise.pivot_table(index = ['a', 'b'], columns = 'part', values = 'rms'))
        if len(device):
            print(device)
    print_verdicts(metrics, pairwise, device)
    FIG.mkdir(parents = True, exist_ok = True)
    print(plot_strides(curves, parts, ref, models, FIG / f'{experiment}_strides.png'))
    print(plot_peaks(metrics, models, FIG / f'{experiment}_peaks.png'))
    print(plot_comparison(session, parts, models, FIG / f'{experiment}_model_comparison.png'))


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__.split('\n')[0])
    parser.add_argument('step', choices = ('template', 'reference', 'analyze'))
    parser.add_argument('session', type = Path, nargs = '?')
    parser.add_argument('--lab', action = 'store_true', help = 'analyze: add the Lab Model (exo_sd_replay.py lab first)')
    args = parser.parse_args()
    if args.step == 'reference':
        build_reference()
    elif args.session is None:
        parser.error(f'{args.step} needs the session folder')
    elif args.step == 'template':
        write_template(args.session)
    else:
        analyze(args.session, args.lab)


if __name__ == '__main__':
    main()

"""Stride metrics of the JME outputs against a Sci-Rob reference curve (D10's method, ``--strides``).

Per walking bout (``exo_log.get_bouts``, at least 20 s) inside the analysed span, per model and seed:
- predictions through main.py's 6 Hz output filter, interpolated between ticks, and shifted 50 ms back (``HIP_DELAY``)
  to the time they estimate; the Lab Model estimates the present sample and is not shifted;
- strides from one peak hip flexion to the next per leg (the angle's minima, 8 deg prominent, at least 0.8 s apart);
  strides with a filled sample, inside the IMU calibration walk, or longer than 1.5x the bout's median are dropped;
  each resampled to 101 points.
Reference: Sci-Rob inverse dynamics, treadmill level walking, AB15-AB24 (AB25-AB34 are spent, D08), segmented the same
way, averaged per person then across people, flipped to flexion-positive; matched to the bout by the closest median
stride time (treadmill speeds are not logged). Cached in ``deployment/results/d10_reference.npz``.

Metrics per (model, seed, bout): r and RMS of the stride-averaged curve against the reference, median per-stride peak
flexion / extension and their ratio to the reference, stride-to-stride SD; and the pairwise RMS between models.
"""
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.signal import butter, find_peaks, lfilter, lfilter_zi

import estimators as est

REPO = Path(__file__).resolve().parents[2]
RATE_HZ = 200
DELAY = 10                                                    # HIP_DELAY: our estimate refers to 50 ms earlier
PHASE = np.linspace(0, 100, 101)                              # % stride, peak flexion to peak flexion
REF_SPEEDS = (0.75, 0.8, 1.0, 1.2, 1.25, 1.4, 1.5, 1.6, 1.75)  # m/s, Sci-Rob treadmill speeds of AB15-AB24
REF_PEOPLE = [f'AB{i}' for i in range(15, 25)]
MIN_PEOPLE = 5
MIN_STRIDES = 10
MOLINARO = REPO / 'data' / 'molinaro-raw'
REFERENCE = REPO / 'deployment' / 'results' / 'd10_reference.npz'


def get_strides(angle_deg: npt.NDArray, valid: npt.NDArray) -> list[tuple[int, int]]:
    """(start, end) 200 Hz indices between consecutive peak flexions (the angle's minima) of one leg, kept when every
    sample is valid and the stride is at most 1.5x the median."""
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
    """Per speed with at least MIN_PEOPLE people: mean stride curve (101,) N m/kg flexion-positive and its SD over
    people, median per-stride peak flexion and extension, and median stride time (s), averaged over people."""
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
    REFERENCE.parent.mkdir(parents = True, exist_ok = True)
    np.savez(REFERENCE, **out)
    return out


def load_reference() -> dict[str, npt.NDArray]:
    """The cached reference, rebuilt when missing."""
    ref = dict(np.load(REFERENCE)) if REFERENCE.exists() else {}
    return ref if any(k.endswith('_stride_s') for k in ref) else build_reference()


def get_parts(t: npt.NDArray, angle_deg: npt.NDArray, usable: npt.NDArray, bouts: list[tuple[str, float, float]],
              span: npt.NDArray, ref: dict) -> list[dict]:
    """Walking bouts inside the span with each leg's strides (200 Hz indices), their median stride time and the
    reference speed with the closest stride time. angle_deg (N, 2); usable, span (N,)."""
    ref_speeds = {s: float(ref[f'{get_speed_tag(s)}_stride_s']) for s in REF_SPEEDS if f'{get_speed_tag(s)}_stride_s' in ref}
    parts = []
    for k, (_, a, b) in enumerate(bout for bout in bouts if bout[0] == 'walk'):
        idx = np.flatnonzero((t >= a) & (t < b) & span)
        if len(idx):
            idx = np.arange(idx[0], idx[-1] + 1)                                                   # contiguous
            legs = {leg: [(idx[0] + i, idx[0] + j) for i, j in get_strides(angle_deg[idx, leg], usable[idx])]
                    for leg in range(2)}
            lengths = [(j - i) / RATE_HZ for s in legs.values() for i, j in s]
            if len(lengths) >= MIN_STRIDES:
                stride_s = float(np.median(lengths))
                speed = min(ref_speeds, key = lambda s: abs(ref_speeds[s] - stride_s))
                parts.append({'part': f'walk {k + 1}', 'start_s': float(t[idx[0]]), 'end_s': float(t[idx[-1]]),
                              'legs': legs, 'stride_s': stride_s, 'ref_speed': speed})
    return parts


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


def get_dense(pred: npt.NDArray, delay: int) -> npt.NDArray:
    """(N, 2) on ticks -> output-filtered, interpolated to every 200 Hz sample, shifted ``delay`` samples back."""
    filtered = get_filtered(pred)
    out = np.full(pred.shape, np.nan)
    i = np.arange(len(pred))
    for leg in range(2):
        ok = np.flatnonzero(np.isfinite(filtered[:, leg]))
        out[:len(pred) - delay, leg] = np.interp(i, ok, filtered[ok, leg], left = np.nan, right = np.nan)[delay:]
    return out


def get_curves(preds: dict[str, npt.NDArray], parts: list[dict]) -> dict[tuple[str, int, str], npt.NDArray]:
    """(model, seed, part) -> normalized strides of both legs (strides, 101). ``preds``: model -> (S, N, 2)."""
    labs = {e.name for e in est.ESTIMATORS if e.lab}
    curves = {}
    for model, seeds in preds.items():
        for seed, pred in enumerate(seeds):
            dense = get_dense(pred, 0 if model in labs else DELAY)
            for p in parts:
                c = np.concatenate([get_normalized(dense[:, leg], s) for leg, s in p['legs'].items()])
                if not np.isfinite(c).all():
                    raise FloatingPointError(f'{model} seed {seed} {p["part"]}: a stride has no prediction')
                curves[(model, seed, p['part'])] = c
    return curves


def get_metrics(curves: dict, parts: list[dict], ref: dict) -> pd.DataFrame:
    """One row per (model, seed, part)."""
    info = {p['part']: p for p in parts}
    rows = []
    for (model, seed, part), c in curves.items():
        p = info[part]
        tag = get_speed_tag(p['ref_speed'])
        mean, rmean = c.mean(0), ref[f'{tag}_mean']
        rflex, rext = ref[f'{tag}_peaks']
        flex, ext = np.median(c.max(1)), np.median(c.min(1))
        rows.append({'model': model, 'seed': seed, 'part': part, 'stride_s': p['stride_s'], 'ref_speed_mps': p['ref_speed'],
                     'strides': len(c), 'r': float(np.corrcoef(mean, rmean)[0, 1]),
                     'rms': float(np.sqrt(np.mean((mean - rmean) ** 2))), 'peak_flex': flex, 'peak_ext': ext,
                     'ref_flex': rflex, 'ref_ext': rext, 'flex_ratio': flex / rflex, 'ext_ratio': ext / rext,
                     'stride_sd': float(c.std(0).mean())})
    return pd.DataFrame(rows)


def get_pairwise(curves: dict) -> pd.DataFrame:
    """RMS difference between models' stride-averaged curves (mean over seeds) per part."""
    rows = []
    for part in sorted({k[2] for k in curves}):
        models = list(dict.fromkeys(k[0] for k in curves if k[2] == part))
        means = {m: np.mean([c.mean(0) for (mm, _, p), c in curves.items() if mm == m and p == part], 0) for m in models}
        for i, a in enumerate(models):
            for b in models[i + 1:]:
                rows.append({'part': part, 'a': a, 'b': b, 'rms': float(np.sqrt(np.mean((means[a] - means[b]) ** 2)))})
    return pd.DataFrame(rows)

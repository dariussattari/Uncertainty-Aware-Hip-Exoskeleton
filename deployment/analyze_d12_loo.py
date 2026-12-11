"""Leave-one-out fixed IMU -> Nature transform vs the per-person standing calibration, on one held-out recording.

Fixed transform: per leg, "up" = mean of the per-recording gravity directions over upright still bouts of every OTHER
recording (equal weight per recording); heading from the mount reference (HIP014 walking solve), as the runtime does.
The held-out recording never contributes. Angle: firmware position x sign minus a constant (no per-person zero).

    .venv/bin/python -I deployment/analyze_d12_loo.py HIP006 [--walk 100 200]   # D12, ~5 min on the Apple GPU
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import numpy.typing as npt
import torch

REPO = Path('/Users/dariussattari/Documents/thesis/Uncertainty-Aware-Hip-Exoskeleton')
sys.path[:0] = [str(REPO / 'deployment'), str(REPO / 'data_processing' / 'python')]
import estimators as est  # noqa: E402
import exo_log  # noqa: E402
import live_inputs as li  # noqa: E402
import moment_model as mm  # noqa: E402
import nature_frame as nf  # noqa: E402

NATURE_STANDING_DEG = np.array([-1.9, -2.6])   # (left, right) deg: median quiet upright standing angle of the 14 Nature
                                                # training people (D12 Nature part; D11's -7.2 included sitting / poses)
G_TOL = 0.05                     # upright still bout: |g| within 5% of 9.81
ANGLE_RANGE = (-20.0, 5.0)       # live_config standing_angle_range_deg
MAX_TILT = 20.0                  # vs the mount's up (live_inputs.MAX_TILT_DEG)


def get_source(stem: str) -> Path:
    src = Path(str(np.load(REPO / 'data' / 'model_output' / stem / f'{stem}_outputs.npz', allow_pickle = True)['source']))
    return src if src.is_absolute() else REPO / src


def get_upright_ups(stem: str, config: dict, mount_frames: npt.NDArray) -> npt.NDArray[np.float64]:
    """Per leg the mean gravity direction (IMU coords) over this recording's upright still bouts: (2, 3), NaN rows for a
    leg with none (dead motor, or no upright bout)."""
    records, _ = exo_log.read_log(get_source(stem))
    raw = nf.get_raw(records)
    t, angle, acc = raw['t_s'], raw['angle_fw'], raw['acc']
    sign = li.get_angle_sign(records.dtype.names, config)
    dead = [li.SIDES.index(s[0]) for s in exo_log.get_dead_legs(records)]
    ups = [[] for _ in range(2)]
    for kind, a, b in exo_log.get_bouts(t, angle):
        m = (t >= a + 1.0) & (t < b - 0.5)                          # as get_calibration_windows: skip edges
        if kind != 'stand' or m.sum() < 100:
            continue
        g = acc[m].mean(axis = 0)                                   # (2, 3)
        norm = np.linalg.norm(g, axis = 1)
        up = g / norm[:, None]
        tilt = np.degrees(np.arccos(np.clip(np.einsum('lj,lj->l', up, mount_frames[:, 0]), -1, 1)))
        stand_deg = sign * angle[m].mean(axis = 0)
        for leg in range(2):
            ok = (leg not in dead and abs(norm[leg] - 9.81) < G_TOL * 9.81 and tilt[leg] < MAX_TILT
                  and ANGLE_RANGE[0] <= stand_deg[leg] <= ANGLE_RANGE[1])
            if ok:
                ups[leg].append(up[leg])
    out = np.full((2, 3), np.nan)
    for leg in range(2):
        if ups[leg]:
            mean = np.mean(ups[leg], axis = 0)
            out[leg] = mean / np.linalg.norm(mean)
    return out


def build_fixed_rotations(up: npt.NDArray, mount_frames: npt.NDArray, nature: npt.NDArray) -> npt.NDArray[np.float64]:
    """(2, 3) up -> (2, 3, 3) IMU -> Nature rotations, heading from the mount (live_inputs.get_standing_rotation)."""
    rotations = []
    for leg in range(2):
        ml = mount_frames[leg, 1] - (mount_frames[leg, 1] @ up[leg]) * up[leg]
        ml = ml / np.linalg.norm(ml)
        rotations.append(nature[leg].T @ np.vstack([up[leg], ml, np.cross(up[leg], ml)]))
    return np.stack(rotations)


def get_rotation_angle_deg(a: npt.NDArray, b: npt.NDArray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(a @ b.T) - 1) / 2, -1, 1))))


def build_inputs(raw: dict, cal: li.Calibration) -> nf.NatureInputs:
    """nature_frame.calibrate's conversion with a given calibration."""
    legs = li.convert_legs(raw['angle_fw'], raw['acc'], raw['gyr'], cal)                   # (N, 2, 8)
    t2 = np.arange(len(legs)) / li.RATE_HZ + raw['t_s'][0]
    filled2 = np.interp(t2, raw['t_s'], raw['filled'].astype(float)) > 0
    x = li.to_bilateral(legs)[:, :, :len(nf.CHANNELS)]
    pelvis = None if raw['pelvis'] is None else li.convert_pelvis(raw['pelvis'], cal)
    return nf.NatureInputs(t2, x.astype(np.float32), None if pelvis is None else pelvis.astype(np.float32), filled2, {})


def resolve_device() -> torch.device:
    return torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')


@torch.inference_mode()
def predict_run_on(x: npt.NDArray[np.float32], have: list[str], run: Path, span: npt.NDArray[np.bool_],
                   device: torch.device) -> npt.NDArray[np.float32]:
    """estimators.predict_run on ``device``: same windows, same left-leg mirror, (N, 2) N m/kg, NaN off the ticks."""
    model, meta = mm.load_run(run)
    model = model.to(device)
    cols = [have.index(c) for c in meta['channels']]
    window = model.model.receptive_field
    sign = torch.from_numpy(mm.get_left_sign(meta['channels']))                           # (C,)
    ends = est.get_ticks(len(x), window, span)
    idx = torch.from_numpy(ends)[:, None] - torch.arange(window - 1, -1, -1)               # (T, W) oldest first
    xt = torch.from_numpy(x)
    pred = np.full((len(x), 2), np.nan, np.float32)
    for leg in range(2):
        w = xt[idx, leg][..., cols] * (sign if leg == 0 else 1.0)                          # (T, W, C)
        pred[ends, leg] = torch.cat([model(b.transpose(1, 2).contiguous().to(device))[:, 0].cpu()
                                     for b in w.split(1024)]).numpy()                      # (T, C, W) -> (T,)
    if not np.isfinite(pred[ends]).all():
        raise FloatingPointError(f'{run.name}: non-finite predictions')
    return pred


def predict_jme_on(inputs: nf.NatureInputs, e: est.Estimator, span: npt.NDArray[np.bool_], device: torch.device
                   ) -> npt.NDArray[np.float32]:
    """estimators.predict_jme on ``device``: (S, N, 2)."""
    x, have = inputs.x, list(nf.CHANNELS)
    if e.needs_pelvis:
        x = np.concatenate([x, np.broadcast_to(inputs.pelvis[:, None], (len(x), 2, 6))], axis = 2)   # (N, 2, 22)
        have += nf.PELVIS
    return np.stack([predict_run_on(x, have, est.RUNS / f'{e.name}_s{s}', span, device) for s in est.SEEDS])


def check_device(inputs: nf.NatureInputs, device: torch.device) -> None:
    """GPU vs the CPU reference (estimators.predict_jme) on the first 2 s of ticks: fail unless they agree."""
    span = np.zeros(len(inputs.x), bool)
    span[est.WINDOW:est.WINDOW + 400] = True
    e = est.ESTIMATORS[0]
    ref, got = est.predict_jme(inputs, e, span), predict_jme_on(inputs, e, span, device)
    np.testing.assert_allclose(got, ref, rtol = 0, atol = 1e-4, equal_nan = True)
    print(f'device {device}: matches the CPU reference to {np.nanmax(np.abs(got - ref)):.1e} N m/kg')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('held_out')
    parser.add_argument('--walk', type = float, nargs = 2, default = (100.0, 200.0))
    args = parser.parse_args()
    config = li.read_config()
    mount = li.load_calibration(REPO / config['mount_reference'])
    nature = li.build_nature_frames(REPO / config['nature_frames'])
    mount_frames = nature @ np.asarray(mount.rotations)                                   # (2, 3, 3)

    stems = sorted(d.name for d in (REPO / 'data' / 'model_output').iterdir()
                   if not d.name.endswith('_zeroed') and (d / f'{d.name}_outputs.npz').exists())
    pool = {s: get_upright_ups(s, config, mount_frames) for s in stems if s != args.held_out}
    ups = np.stack(list(pool.values()))                                                     # (R, 2, 3)
    up_fix = np.nanmean(ups, axis = 0)
    up_fix = up_fix / np.linalg.norm(up_fix, axis = 1, keepdims = True)
    spread = [np.degrees(np.arccos(np.clip(ups[~np.isnan(ups[:, leg, 0]), leg] @ up_fix[leg], -1, 1))) for leg in range(2)]
    used = {leg: [s for s, u in pool.items() if np.isfinite(u[leg, 0])] for leg in range(2)}
    print(f'pool (held out {args.held_out}): left {used[0]}\n  right {used[1]}')
    print(f'per-recording up vs pooled up, deg: left {np.round(spread[0], 1)}, right {np.round(spread[1], 1)}')
    r_fix = build_fixed_rotations(up_fix, mount_frames, nature)

    records, _ = exo_log.read_log(get_source(args.held_out))
    raw = nf.get_raw(records)
    bouts = exo_log.get_bouts(raw['t_s'], raw['angle_fw'])
    stand_cal = exo_log.get_calibration_windows(bouts)['stand']                          # what the runtime would use
    stands_eval = [(a + 1.0, b - 0.5) for k, a, b in bouts if k == 'stand' and a > stand_cal[1]]  # never the calib bout
    config_zero = {**config, 'zero_hip_angle': True}
    cal_pp = nf.build_calibration(records, list(stand_cal), args.held_out, config_zero)
    sign = cal_pp.angle_sign
    r_pp = np.asarray(cal_pp.rotations)
    print(f'{args.held_out}: calibration bout {stand_cal} s, standing {np.round(cal_pp.standing_deg, 2)} deg; '
          f'per-person R vs fixed R: left {get_rotation_angle_deg(r_pp[0], r_fix[0]):.1f} deg, '
          f'right {get_rotation_angle_deg(r_pp[1], r_fix[1]):.1f} deg; vs mount R: '
          f'{[round(get_rotation_angle_deg(r_pp[i], np.asarray(mount.rotations)[i]), 1) for i in range(2)]}')

    def make(rot: npt.NDArray, zero: npt.NDArray, label: str) -> li.Calibration:
        return li.Calibration(np.asarray(rot).tolist(), cal_pp.standing_deg, [label], label, cal_pp.pelvis_rotation
                              if label.startswith('per-person') else mount.pelvis_rotation, sign, None, np.asarray(zero).tolist())

    standing = np.asarray(cal_pp.standing_deg)
    variants = {
        'per-person R, standing -> 0 (current)': make(r_pp, standing, 'per-person 0'),
        'per-person R, standing -> Nature': make(r_pp, standing - NATURE_STANDING_DEG, 'per-person Nature'),
        'fixed R, power-on origin = 0': make(r_fix, np.zeros(2), 'fixed 0'),
        'fixed R, power-on origin = Nature': make(r_fix, -NATURE_STANDING_DEG, 'fixed Nature'),
    }
    device = resolve_device()
    results = {}
    for name, cal in variants.items():
        inputs = build_inputs(raw, cal)
        if not results:
            check_device(inputs, device)
        t = inputs.t_s
        walk = (t >= args.walk[0]) & (t < args.walk[1])
        stand = np.zeros_like(walk)
        for a, b in stands_eval:
            stand |= (t >= a) & (t < b)
        span = walk | stand
        row = {}
        for e in est.get_available(inputs.pelvis is not None):
            if not e.lab:
                p = predict_jme_on(inputs, e, span, device)                                          # (S, N, 2)
                row[e.name] = {'walk_mean': np.nanmean(p[:, walk], axis = 1),                   # (S, 2)
                               'walk_p2': np.nanpercentile(p[:, walk], 2, axis = 1),
                               'walk_p98': np.nanpercentile(p[:, walk], 98, axis = 1),
                               'stand_mean': np.nanmean(p[:, stand], axis = 1)}
        results[name] = row
        print(f'done: {name} (walk {args.walk} s, standing {[(round(a, 1), round(b, 1)) for a, b in stands_eval]} s)')

    for metric in ('walk_mean', 'stand_mean', 'walk_p2', 'walk_p98'):
        print(f'\n{metric}, N m/kg, mean +- SD over 3 seeds, (left, right)')
        for model in results[next(iter(results))]:
            cells = []
            for name in variants:
                v = results[name][model][metric]                                                # (S, 2)
                cells.append(f'{np.round(v.mean(0), 3)} +- {np.round(v.std(0), 3)}')
            print(f'  {model}')
            for name, c in zip(variants, cells):
                print(f'      {name:40s} {c}')
    out = REPO / 'deployment' / 'results' / f'd12_loo_{args.held_out}.json'
    out.write_text(json.dumps({n: {m: {k: v.tolist() for k, v in d.items()} for m, d in r.items()} for n, r in results.items()}))
    print(f'\nsaved {out}')


if __name__ == '__main__':
    main()

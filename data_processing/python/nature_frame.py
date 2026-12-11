"""Lab-exo sensors -> the Nature frame, the input space of every model of ours (all D08 JMEs, Sci-Rob-trained and
fine-tuned ones included, and both awareness encoders were trained on Nature-frame inputs). The Lab Model is the one
candidate that does NOT go through here: it reads the raw sensor frames (``estimators.get_lab_rows``).

The live runtime's own calibration and conversion (``deployment/live_inputs.py``) run here too, so a recording replayed
offline sees exactly the inputs the Jetson computes: ``live_inputs.build_standing_calibration`` and ``convert_legs``.
Calibration only translates the sensors into the Nature frame; it never adapts to the gait (no walking calibration):

1. **Hip angle**: deg, flexion-negative as the contract: ``live_inputs.get_angle_sign`` x the firmware Position (+1 on
   the actuators since 2026-11-19, -1 on the 51-float logs of the older ones). Otherwise as recorded by default (the
   still bout's mean is logged as ``standing_angle_deg`` and must lie in ``standing_angle_range_deg``). With
   ``zero_hip_angle`` (``live_config.json``, default on; ``zero_angle`` overrides) that mean is subtracted per leg by
   the live calibration itself, as D09/D10 did (Sci-Rob reads ~0 deg standing).
2. **Gravity "up"** per IMU: the mean accelerometer reading over the still bout.
3. **Rotation about gravity**: from the IMU's fixed mount (``deployment/artifacts/imu_mount_reference.json``), made
   orthogonal to "up"; rows (up, mediolateral, anterior) are the IMU's anatomical frame F and ``N.T @ F`` rotates it
   into the average Nature thigh (or pelvis) frame (``deployment/artifacts/nature_thigh_frames.npz``).
4. Gyro rad/s -> deg/s, rotated; 100 Hz -> 200 Hz by linear interpolation; velocity = causal 10 Hz Butterworth on the
   backward difference.

A walking window (``walk_s``), when given, only validates: the angle sign, the Nature conventions of the converted
walk (``scirob_replay.check_converted``) and the walk-solved mediolateral axis against the mount's (warns above
``MAX_WALK_VS_MOUNT_DEG``); it never sets the rotation.

Converted channels per leg (``LEG8``): hip angle deg, its causal derivative deg/s, thigh accel x, y, z m/s^2 and gyro
x, y, z deg/s in the Nature frame. Legs are stored unmirrored; mirroring the left leg is each model's own input
convention (``estimators``).
"""
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
import numpy.typing as npt

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'deployment'))
sys.path.insert(0, str(REPO / 'ml' / 'nature' / 'estimator'))
import scirob_replay as sr  # noqa: E402  (puts ml/nature and ml/common on the path)
import features as ft  # noqa: E402
import jme_data as jd  # noqa: E402
import live_inputs as li  # noqa: E402
import exo_log  # noqa: E402

RATE_HZ = 200
LEG8 = ['hip_angle_<leg>', 'hip_angle_<leg> (causal derivative)', *[f'thigh_imu_<leg>_{k}_{a}' for k in ('accel', 'gyro')
                                                                    for a in 'xyz']]
CHANNELS = LEG8 + [c.replace('<leg>', '<other>') for c in LEG8]          # the bilateral 16: own leg, then the other
PELVIS = jd.PELVIS                                                        # pelvis_imu_{accel,gyro}_{x,y,z}
MAX_WALK_VS_MOUNT_DEG = 10.0                                              # walk-solved vs mount mediolateral axis


@dataclass(frozen = True)
class NatureInputs:
    """One recording in the Nature frame at 200 Hz."""
    t_s: npt.NDArray[np.float64]                  # (N,) seconds, the recording's own clock
    x: npt.NDArray[np.float32]                    # (N, 2, 16) per leg (left, right): CHANNELS, unmirrored
    pelvis: npt.NDArray[np.float32] | None        # (N, 6) PELVIS, or None without a pelvis IMU
    filled: npt.NDArray[np.bool_]                 # (N,) interpolated over a recording gap
    calibration: dict                             # windows, standing angle (logged only), rotations, checks


def upsample(t_s: npt.NDArray, x: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
    """100 Hz -> 200 Hz by linear interpolation along axis 0: (n, ...) -> (2n - 1, ...)."""
    t2 = np.arange(2 * len(t_s) - 1) / RATE_HZ + t_s[0]
    flat = x.reshape(len(t_s), -1)
    out = np.column_stack([np.interp(t2, t_s, flat[:, j]) for j in range(flat.shape[1])])
    return t2, out.reshape((len(t2),) + x.shape[1:])


def check_angle_sign(walk_deg: npt.NDArray, label: str) -> None:
    """Fail if the walking hip angle (n, 2), relative to standing, looks flexion-positive: walking flexes the hip
    further from standing (~30 deg) than it extends (~10 deg), so in the contract's sign the minimum is the larger
    excursion. The IMU heading is signed from
    the encoder, so a wrong angle sign also turns the thigh IMU ~180 deg about vertical without tripping
    ``check_converted``. Legs that do not move (a dead motor) are skipped."""
    for leg, s in enumerate(exo_log.SIDES):
        lo, hi = np.percentile(walk_deg[:, leg], [1, 99])
        if hi - lo > 10 and -lo < hi:
            raise ValueError(f'{label} {s}: the walking hip angle swings further positive ({hi:+.0f} deg) than negative '
                             f'({lo:+.0f} deg): flexion-positive, but the models expect flexion-negative. Check '
                             'angle_sign in deployment/live_config.json for these actuators')


def get_walk_validation(t_s: npt.NDArray, angle_fw: npt.NDArray, acc: npt.NDArray, gyr: npt.NDArray,
                        legs: npt.NDArray, calibration: li.Calibration, frames: npt.NDArray, stand_s: list[float],
                        walk_s: list[float], label: str) -> tuple[dict, list[str]]:
    """Validation only (never sets the rotation): the angle sign on the walk, the converted walk's Nature conventions
    (raises), and the walk-solved mediolateral axis vs the mount's per thigh (warns above MAX_WALK_VS_MOUNT_DEG).
    t_s (n,) 100 Hz; angle_fw (n, 2), acc / gyr (n, 2, 3) firmware units; legs (N, 2, 8) converted."""
    contract = calibration.angle_sign * angle_fw                                              # (n, 2) flexion-negative
    check_angle_sign(contract[(t_s >= walk_s[0]) & (t_s < walk_s[1])] - np.asarray(calibration.standing_deg), label)
    t2 = np.arange(len(legs)) / RATE_HZ + t_s[0]
    quiet, walk = (t2 >= stand_s[0]) & (t2 < stand_s[1]), (t2 >= walk_s[0]) & (t2 < walk_s[1])
    acc2, gyr2 = li.upsample(acc), li.upsample(gyr)                                           # (N, 2, 3)
    angle2 = li.upsample(contract)                                                            # (N, 2)
    rotations = np.asarray(calibration.rotations)
    info, warnings = {'walk_vs_mount_ml_deg': {}, 'walk_gravity_to_nature_up_deg': {}}, []
    for i, s in enumerate(exo_log.SIDES):
        warnings += sr.check_converted(legs[walk, i], f'{label} {s}', None)                  # raises unless they agree
        walk_frame = sr.sg.solve_imu_frame(acc2[:, i], gyr2[:, i], ft.get_causal_velocity(np.deg2rad(angle2[:, i])),
                                           quiet, walk)                                       # (3, 3) rows in IMU axes
        mount_ml = (frames[i] @ rotations[i])[1]                                              # the calibration's ML axis
        ml_deg = float(np.rad2deg(np.arccos(np.clip(walk_frame[1] @ mount_ml, -1, 1))))
        g = legs[walk, i, 2:5].mean(0)
        info['walk_vs_mount_ml_deg'][s] = ml_deg
        info['walk_gravity_to_nature_up_deg'][s] = float(np.rad2deg(np.arccos(np.clip(g @ frames[i][0] / np.linalg.norm(g), -1, 1))))
        warnings += ([f'{label} {s}: walk-solved mediolateral axis {ml_deg:.1f} deg from the mount reference '
                      f'(> {MAX_WALK_VS_MOUNT_DEG:.0f}): IMU remounted?'] if ml_deg > MAX_WALK_VS_MOUNT_DEG else [])
    return info, warnings


def solve_mount_reference(records: npt.NDArray[np.void], stand_s: list[float], walk_s: list[float], label: str,
                          config: dict | None = None) -> li.Calibration:
    """The exo's IMU mount reference, once per hardware build (``deployment/export_mount_reference.py``), never per
    wearer: per thigh the walking gyro axis that tracks the hip encoder velocity (``signals.solve_imu_frame``), per
    pelvis ``jme_data.get_pelvis_frame``, each made orthogonal to standing "up" and rotated into the Nature frame."""
    config = config or li.read_config()
    t_s, f, _ = exo_log.get_uniform(records)
    sign = li.get_angle_sign(records.dtype.names, config)
    angle = li.upsample(sign * np.column_stack([f[f'{s}_motor_pos'] for s in exo_log.SIDES]))      # (N, 2) contract
    acc = li.upsample(np.stack([np.column_stack([f[f'{s}_imu_acc_{a}'] for a in 'xyz']) for s in exo_log.SIDES], axis = 1))
    gyr = li.upsample(np.stack([np.column_stack([f[f'{s}_imu_gyro_{a}'] for a in 'xyz']) for s in exo_log.SIDES], axis = 1))
    t2 = np.arange(len(angle)) / RATE_HZ + t_s[0]
    quiet, walk = (t2 >= stand_s[0]) & (t2 < stand_s[1]), (t2 >= walk_s[0]) & (t2 < walk_s[1])
    frames = li.build_nature_frames(REPO / config['nature_frames'])
    rotations = [frames[i].T @ sr.sg.solve_imu_frame(acc[:, i], gyr[:, i], ft.get_causal_velocity(np.deg2rad(angle[:, i])),
                                                     quiet, walk) for i in range(2)]
    notes, pelvis_rotation = [f'mount reference: walking solve of {label}, same exo (angle sign {sign:+.0f})'], None
    if exo_log.has_pelvis(records):
        legs = np.stack([sr.convert_leg(np.deg2rad(angle[:, i]), acc[:, i], gyr[:, i], rotations[i]) for i in range(2)], 1)
        pacc = li.upsample(np.column_stack([f[f'pelvis_acc_{a}'] for a in 'xyz']))           # (N, 3) m/s^2
        pgyr = np.rad2deg(li.upsample(np.column_stack([f[f'pelvis_gyro_{a}'] for a in 'xyz'])))   # (N, 3) deg/s
        walk_frame, corr = jd.get_pelvis_frame(pacc[walk], pgyr[walk], legs[walk, :, 7], legs[walk, :, 1])
        up = pacc[quiet].mean(0) / np.linalg.norm(pacc[quiet].mean(0))
        ml = walk_frame[1] - (walk_frame[1] @ up) * up
        ml = ml / np.linalg.norm(ml)
        pelvis_rotation = (li.build_nature_pelvis_frame(REPO / config['nature_frames']).T
                           @ np.vstack([up, ml, np.cross(up, ml)])).tolist()
        notes.append(f'pelvis mediolateral corr {corr:.2f}')
    return li.Calibration(np.stack(rotations).tolist(), [0.0, 0.0], notes, f'mount-{label}', pelvis_rotation)


def get_raw(records: npt.NDArray[np.void]) -> dict[str, npt.NDArray]:
    """The 100 Hz uniform grid in firmware units, as the firmware sends it to the Jetson: t_s (n,), angle_fw (n, 2)
    deg firmware sign, speed (n, 2) ERPM, acc (n, 2, 3) m/s^2, gyr (n, 2, 3) rad/s, pelvis (n, 6) or None, filled (n,)."""
    t_s, f, filled = exo_log.get_uniform(records)
    side = lambda key: np.column_stack([f[f'{s}_{key}'] for s in exo_log.SIDES]).astype(np.float64)   # noqa: E731
    return {'t_s': t_s, 'f': f, 'filled': filled, 'angle_fw': side('motor_pos'), 'speed': side('motor_speed'),
            'acc': np.stack([side(f'imu_acc_{a}') for a in 'xyz'], axis = 2),                      # (n, 2, 3)
            'gyr': np.stack([side(f'imu_gyro_{a}') for a in 'xyz'], axis = 2),                     # (n, 2, 3) rad/s
            'pelvis': (np.column_stack([f[f'pelvis_{k}_{a}'] for k in ('acc', 'gyro') for a in 'xyz']).astype(np.float64)
                       if exo_log.has_pelvis(records) else None)}


def build_calibration(records: npt.NDArray[np.void], stand_s: list[float], label: str, config: dict,
                      angle_sign: float | None = None) -> li.Calibration:
    """The live runtime's stand-only calibration (``live_inputs.build_standing_calibration``) on a recording's still
    bout, with the same mount reference, Nature frames, angle sign, standing-angle range and hip-angle zero."""
    raw = get_raw(records)
    stand = (raw['t_s'] >= stand_s[0]) & (raw['t_s'] < stand_s[1])
    return li.build_standing_calibration(
        raw['angle_fw'], raw['acc'], stand, li.load_calibration(REPO / config['mount_reference']),
        li.build_nature_frames(REPO / config['nature_frames']), label,
        None if raw['pelvis'] is None else raw['pelvis'][:, :3], li.build_nature_pelvis_frame(REPO / config['nature_frames']),
        angle_sign = li.get_angle_sign(records.dtype.names, config, angle_sign),
        standing_range_deg = tuple(config['standing_angle_range_deg']), zero_angle = config['zero_hip_angle'],
        standing_target_deg = np.asarray(config['nature_standing_deg'], np.float64))


def calibrate(records: npt.NDArray[np.void], stand_s: list[float], label: str, n_dropped: int = 0,
              zero_angle: bool | None = None, walk_s: list[float] | None = None, config: dict | None = None,
              angle_sign: float | None = None) -> NatureInputs:
    """One recording -> NatureInputs (see module docstring) through the live runtime's calibration and conversion.
    ``stand_s`` / ``walk_s``: (start, end) s, the walk for validation only; ``config``: ``live_config.json`` (default
    the repo's); ``angle_sign`` overrides ``live_inputs.get_angle_sign`` for one recording; ``zero_angle`` overrides the
    config's ``zero_hip_angle`` (subtract each leg's standing hip angle)."""
    config = config or li.read_config()
    config = config if zero_angle is None else {**config, 'zero_hip_angle': zero_angle}
    raw = get_raw(records)
    t_s, filled, angle_fw, acc, gyr, pelvis_raw = (raw[k] for k in ('t_s', 'filled', 'angle_fw', 'acc', 'gyr', 'pelvis'))
    calibration = build_calibration(records, stand_s, label, config, angle_sign)
    sign = calibration.angle_sign
    frames = li.build_nature_frames(REPO / config['nature_frames'])                         # (2, 3, 3)
    mount = li.load_calibration(REPO / config['mount_reference'])
    standing_deg = np.asarray(calibration.standing_deg)                                       # (2,) contract sign
    zeroed = bool(np.any(li.get_angle_zero(calibration)))
    legs = li.convert_legs(angle_fw, acc, gyr, calibration)                                   # (N, 2, 8)
    t2 = np.arange(len(legs)) / RATE_HZ + t_s[0]
    filled2 = np.interp(t2, t_s, filled.astype(float)) > 0
    x = li.to_bilateral(legs)[:, :, :len(CHANNELS)]                                           # (N, 2, 16) own, other
    if not np.isfinite(x).all():
        raise FloatingPointError(f'{label}: non-finite converted inputs')
    warnings = list(calibration.warnings)
    info = {}
    if walk_s is not None:
        info, walk_warnings = get_walk_validation(t_s, angle_fw, acc, gyr, legs, calibration, frames, list(stand_s),
                                                  list(walk_s), label)
        warnings += walk_warnings
    pelvis = None if pelvis_raw is None else li.convert_pelvis(pelvis_raw, calibration)       # (N, 6) or None
    if pelvis_raw is not None and pelvis is None:
        warnings.append(f'{label}: pelvis IMU logged but not calibrated (not reporting, or the mount has none)')
    calibration_info = {'method': 'stand-only, mediolateral axis from the mount reference (live_inputs)',
                        'stand_s': list(stand_s), 'walk_s': None if walk_s is None else list(walk_s),
                        'angle_sign': sign, 'standing_angle_deg': standing_deg.tolist(), 'angle_zeroed': zeroed, 'angle_zero_deg': calibration.angle_zero_deg,
                        'gravity_norm': calibration.gravity_norm, 'mount_reference': mount.created,
                        'thigh_rotations': {s: r for s, r in zip(exo_log.SIDES, calibration.rotations)},
                        'pelvis_rotation': calibration.pelvis_rotation, **info, 'warnings': warnings,
                        'dropped_unframed_records': n_dropped, 'filled_fraction_100hz': float(filled.mean())}
    print(f'{label}: {len(x):,} samples at {RATE_HZ} Hz, {t2[0]:.2f}-{t2[-1]:.2f} s; angle sign {sign:+.0f}; hip angle '
          f'{"zeroed at" if zeroed else "as recorded, not zeroed at"} the standing {np.round(standing_deg, 2)} deg; '
          f'up on {stand_s} s, heading from the mount; walk validation {walk_s or "none"}; pelvis '
          f'{"calibrated" if pelvis is not None else "not used"}; {filled.mean():.1%} of 100 Hz samples filled; '
          f'{warnings or "no warnings"}')
    return NatureInputs(t2, x.astype(np.float32), None if pelvis is None else pelvis.astype(np.float32), filled2,
                        json.loads(json.dumps(calibration_info)))

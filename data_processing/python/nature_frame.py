"""Lab-exo sensors -> the Nature frame, the input space of every model of ours (all D08 JMEs, Sci-Rob-trained and
fine-tuned ones included, and both awareness encoders were trained on Nature-frame inputs). The Lab Model is the one
candidate that does NOT go through here: it reads the raw sensor frames (``estimators.get_lab_rows``).

Per wearer and session (the calibration agreed for deployment, E41 / D08):
1. **Hip angle**: deg, made flexion-negative as the contract (the 51-float firmware logs it flexion-positive:
   ``get_angle_sign``, checked on the walk by ``check_angle_sign``). Otherwise as recorded by default: the still bout
   does not shift it (its mean is logged as ``standing_angle_deg``). With ``zero_angle`` (``--zero-angle``) that mean
   is subtracted per leg, as D09/D10 did (Sci-Rob reads ~0 deg standing).
2. **Gravity "up"** per thigh IMU: the mean accelerometer reading over the same still bout.
3. **Rotation about gravity** per thigh: standing cannot fix it, so it comes from walking: the gyro axis that tracks
   the hip encoder velocity is the mediolateral axis (``signals.solve_imu_frame``), made orthogonal to "up".
   Rows (up, mediolateral, anterior) form the recorded IMU's anatomical frame; ``nature.T @ frame`` rotates the
   recorded IMU into the average Nature thigh frame (``scirob_replay.get_nature_frames``).
4. **Pelvis IMU** (51-float logs only, for the pelvis JME): "up" from the same still bout; the mediolateral axis from
   walking as ``jme_data.get_pelvis_frame`` defines it on both datasets (the pelvis gyro direction that reproduces
   the thigh's sagittal rate minus the hip's); into the average Nature pelvis frame.
5. 100 Hz -> 200 Hz by linear interpolation (the models' rate; the lab's main.py upsamples the same way).

Converted channels per leg (``LEG8``): hip angle deg, its causal derivative deg/s (10 Hz Butterworth, as trained),
thigh accel x, y, z m/s^2 and gyro x, y, z deg/s in the Nature frame. Legs are stored unmirrored; mirroring the left
leg is each model's own input convention (``estimators``).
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
import exo_log  # noqa: E402

RATE_HZ = 200
LEG8 = ['hip_angle_<leg>', 'hip_angle_<leg> (causal derivative)', *[f'thigh_imu_<leg>_{k}_{a}' for k in ('accel', 'gyro')
                                                                    for a in 'xyz']]
CHANNELS = LEG8 + [c.replace('<leg>', '<other>') for c in LEG8]          # the bilateral 16: own leg, then the other
PELVIS = jd.PELVIS                                                        # pelvis_imu_{accel,gyro}_{x,y,z}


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


def get_angle_sign(records: npt.NDArray[np.void]) -> float:
    """Factor that makes the motor position flexion-negative (the contract). The firmware flipped it between layouts:
    the 39-float firmware logs flexion-negative (walking -52..+9 deg, HIP011/HIP012), the 51-float firmware
    flexion-positive (-4..+55 deg on our HIP014 .bin, -17..+64 deg on Jae's HIP010/HIP011 CSVs). The lab's
    ``_remap_buffer`` negation matches the 51-float firmware."""
    return -1.0 if 'pelvis_acc_x' in records.dtype.names else 1.0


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
                             'get_angle_sign for this firmware')


def get_pelvis_rotation(pacc: npt.NDArray, pgyr: npt.NDArray, legs: npt.NDArray, quiet: npt.NDArray,
                        walk: npt.NDArray) -> tuple[npt.NDArray[np.float64], float]:
    """Recorded pelvis IMU -> Nature pelvis frame (3, 3), and how well walking determined the mediolateral axis.
    pacc m/s^2, pgyr deg/s (N, 3); legs (N, 2, 8) converted."""
    walk_frame, corr = jd.get_pelvis_frame(pacc[walk], pgyr[walk], legs[walk, :, 7], legs[walk, :, 1])
    up = pacc[quiet].mean(0)
    up = up / np.linalg.norm(up)                                              # step 4: up from standing
    ml = walk_frame[1] - (walk_frame[1] @ up) * up
    ml = ml / np.linalg.norm(ml)
    nature_frame, _ = jd.get_nature_pelvis_frame()
    return nature_frame.T @ np.vstack([up, ml, np.cross(up, ml)]), corr


def calibrate(records: npt.NDArray[np.void], stand_s: list[float], walk_s: list[float], label: str,
              n_dropped: int = 0, zero_angle: bool = False) -> NatureInputs:
    """One recording -> NatureInputs (see module docstring). ``stand_s`` / ``walk_s``: (start, end) s; ``zero_angle``
    subtracts each leg's standing hip angle."""
    t_s, f, filled = exo_log.get_uniform(records)
    stand = (t_s >= stand_s[0]) & (t_s < stand_s[1])
    sign = get_angle_sign(records)
    motor = sign * np.column_stack([f[f'{s}_motor_pos'] for s in exo_log.SIDES])                # (n, 2) flexion-negative
    standing_deg = motor[stand].mean(axis = 0)                          # (2,) the sign check, the log, and --zero-angle
    check_angle_sign(motor[(t_s >= walk_s[0]) & (t_s < walk_s[1])] - standing_deg, label)
    angle = np.deg2rad(motor - standing_deg if zero_angle else motor)                            # step 1
    acc = np.stack([np.column_stack([f[f'{s}_imu_acc_{a}'] for a in 'xyz']) for s in exo_log.SIDES], axis = 1)   # (n, 2, 3)
    gyr = np.stack([np.column_stack([f[f'{s}_imu_gyro_{a}'] for a in 'xyz']) for s in exo_log.SIDES], axis = 1)  # rad/s
    t2, angle = upsample(t_s, angle)                                                             # (N, 2)  step 5
    _, acc = upsample(t_s, acc)                                                                  # (N, 2, 3)
    _, gyr = upsample(t_s, gyr)
    filled2 = np.interp(t2, t_s, filled.astype(float)) > 0
    quiet = (t2 >= stand_s[0]) & (t2 < stand_s[1])
    walk = (t2 >= walk_s[0]) & (t2 < walk_s[1])
    nature = sr.get_nature_frames()
    legs, rotations, warnings, walk_tilt = [], {}, [], {}
    for i, s in enumerate(exo_log.SIDES):
        frame = sr.sg.solve_imu_frame(acc[:, i], gyr[:, i], ft.get_causal_velocity(angle[:, i]), quiet, walk)  # steps 2-3
        rotations[s] = nature[s].T @ frame
        walk_x = sr.convert_leg(angle[walk, i], acc[walk, i], gyr[walk, i], rotations[s])
        warnings += sr.check_converted(walk_x, f'{label} {s}', None)        # raises unless gyro/encoder/gravity agree
        g = walk_x[:, 2:5].mean(0)                                          # Nature's up came from walking, ours from
        walk_tilt[s] = float(np.rad2deg(np.arccos(np.clip(g @ nature[s][0] / np.linalg.norm(g), -1, 1))))  # standing
        legs.append(sr.convert_leg(angle[:, i], acc[:, i], gyr[:, i], rotations[s]))            # (N, 8)
    x = np.stack([np.concatenate([legs[0], legs[1]], axis = 1),                                 # left: own, then other
                  np.concatenate([legs[1], legs[0]], axis = 1)], axis = 1)                      # (N, 2, 16)
    if not np.isfinite(x).all():
        raise FloatingPointError(f'{label}: non-finite converted inputs')
    calibration = {'stand_s': list(stand_s), 'walk_s': list(walk_s), 'standing_angle_deg': standing_deg.tolist(), 'angle_zeroed': zero_angle,
                   'thigh_rotations': {s: r.tolist() for s, r in rotations.items()},
                   'walk_gravity_to_nature_up_deg': walk_tilt, 'warnings': warnings,
                   'dropped_unframed_records': n_dropped, 'filled_fraction_100hz': float(filled.mean())}
    pelvis = None
    if exo_log.has_pelvis(records):
        _, pacc = upsample(t_s, np.column_stack([f[f'pelvis_acc_{a}'] for a in 'xyz']))       # (N, 3) m/s^2
        _, pgyr = upsample(t_s, np.rad2deg(np.column_stack([f[f'pelvis_gyro_{a}'] for a in 'xyz'])))  # deg/s
        rotation, corr = get_pelvis_rotation(pacc, pgyr, np.stack(legs, axis = 1), quiet, walk)
        if corr < jd.MIN_PELVIS_CORR:
            warnings.append(f'{label} pelvis: mediolateral axis poorly determined (corr {corr:.2f} < {jd.MIN_PELVIS_CORR})')
        pelvis = np.column_stack([pacc @ rotation.T, pgyr @ rotation.T]).astype(np.float32)   # (N, 6)
        calibration.update(pelvis_rotation = rotation.tolist(), pelvis_ml_corr = corr)
    print(f'{label}: {len(x):,} samples at {RATE_HZ} Hz, {t2[0]:.2f}-{t2[-1]:.2f} s; hip angle as recorded (standing '
          f'{np.round(standing_deg, 2)} deg, {"subtracted" if zero_angle else "not subtracted"}); up on {stand_s} s; heading on {walk_s} s; walking gravity vs Nature up '
          f'{ {k: round(v, 1) for k, v in walk_tilt.items()} } deg; pelvis {"calibrated" if pelvis is not None else "not logged"}; '
          f'{filled.mean():.1%} of 100 Hz samples filled; {warnings or "no warnings"}')
    return NatureInputs(t2, x.astype(np.float32), pelvis, filled2, json.loads(json.dumps(calibration)))

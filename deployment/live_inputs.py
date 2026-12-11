"""The lab exo's live CAN stream -> the Nature-frame inputs of our JMEs and the awareness layer (deployment plan step 12).

The same functions run offline: ``data_processing/python/nature_frame.calibrate`` calls ``build_standing_calibration``
and ``convert_legs`` (the vectorized twin of ``LiveConverter.push``), so an SD log replayed offline and the live stream
go through one calibration and one conversion; ``check_live_inputs.py`` (laptop) fails unless they agree to 1e-9.

Calibration only maps the sensors into the frame the Nature-trained networks expect; nothing adapts to the gait:

1. Hip angle: deg, flexion-negative (the models' contract): ``angle_sign`` x firmware Position. The sign follows the
   actuators, not the log layout: +1 since HipExoController e4c4686 (2026-11-19), -1 on the older actuators (51-float
   logs). One source: ``get_angle_sign`` (``live_config.json`` ``angle_sign``). The standing angle must lie in
   ``standing_angle_range_deg`` (the encoder zero is the posture at motor power-on); with ``zero_hip_angle`` it is
   also subtracted per leg (``Calibration.angle_zero_deg``), so the angle reads 0 in the calibration stance.
2. Per IMU, "up" from gravity over a still bout (|g| within 15%, up within 20 deg of the mount reference).
3. The rotation about vertical (gravity cannot see it) from the IMU's fixed mount on the cuff
   (``artifacts/imu_mount_reference.json``), made orthogonal to up; rows (up, mediolateral, anterior) form the IMU's
   anatomical frame F, and ``R = N_leg.T @ F`` rotates it into the average Nature thigh frame
   (``artifacts/nature_thigh_frames.npz``). The pelvis the same way (when it reports).
4. Gyro rad/s -> deg/s; both IMU vectors rotated by R.
5. 100 Hz -> 200 Hz by linear interpolation: each new sample emits the midpoint to the previous one, then itself.
6. Velocity: causal 2nd-order 10 Hz Butterworth on the backward difference x 200, from zero state
   (``features.get_causal_velocity``).

Per leg (``LEG8``): hip angle deg, its causal derivative deg/s, thigh accel m/s^2 and gyro deg/s in the Nature frame.
Firmware units in: motor position deg, thigh accel m/s^2, gyro rad/s (exo_log.py, checked on D09). A runtime check
(``check_motion``) gates assistance until walking confirms the angle sign and the IMU heading.
"""
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import sys

import numpy as np
import numpy.typing as npt
from scipy.signal import butter, lfilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ml' / 'common'))
import features as ft  # noqa: E402
import signals as sg  # noqa: E402

RATE_HZ = 200
SIDES = ('l', 'r')                                       # left, right: the order of every (.., 2) leg axis
VELOCITY_CUTOFF_HZ = 10.0                                # features.get_causal_velocity's default
LEG8 = ['hip_angle_<leg>', 'hip_angle_<leg> (causal derivative)', *[f'thigh_imu_<leg>_{k}_{a}' for k in ('accel', 'gyro')
                                                                    for a in 'xyz']]
PELVIS6 = [f'pelvis_imu_{k}_{a}' for k in ('accel', 'gyro') for a in 'xyz']   # jme_data.PELVIS, Nature pelvis frame
CHANNELS = LEG8 + [c.replace('<leg>', '<other>') for c in LEG8] + PELVIS6  # own leg, the other, the pelvis (22)
STAND_S, WALK_S = 4.0, 30.0                              # exo_log.get_calibration_windows: <= 4 s still, 30 s walking
AWARENESS_WINDOW = 600                                   # encoder_model.WINDOW: 3 s at 200 Hz
LEG_TO_SIGNALS = [3, 4, 2, 6, 7, 5, 0, 1]                # LEG8 -> ae_data order (awareness_replay.LEG_TO_SIGNALS)
CONFIG = Path(__file__).resolve().parent / 'live_config.json'
SIGN_CHECKS = ('pending', 'ok', 'angle sign wrong', 'IMU mount flipped')   # check_motion results, trace codes 0..3
MOVING_DEG_S = 20.0                                      # a leg is moving when its velocity std exceeds this
STILL_RANGE_DEG = 10.0                                   # calibration: a hip angle range above this is not standing
MAX_TILT_DEG = 20.0                                      # standing up vs the mount's up
# what the hip angle and the thigh IMUs are referenced to (trace 'calib_kind'; ``resolve_calibration``)
CALIB_KINDS = ('NONE', 'Power-on zero (fixed thigh transform)', 'Standing (fixed thigh transform)',
               'Standing + per-person IMU transform')
# the last Calibrate (trace 'calib_result'); >= CALIB_REFUSED: nothing was saved; CALIB_IMU_*: the standing angle was
# saved, the per-person IMU part was not (the pelvis models stay blocked)
CALIB_RESULTS = ('no Calibrate yet', 'ok',
                 'IMU part failed: an IMU does not read gravity (|g| more than 15% off 9.81: moving, or not reporting)',
                 "IMU part failed: an IMU's up axis is more than 20 deg from the mount's (not upright, or remounted)",
                 'IMU part failed (see the Jetson log)',
                 'REFUSED: a hip moved more than 10 deg during the 5 s. Stand still and Calibrate again',
                 'REFUSED: no sensor data from the board (too few fresh samples in 10 s)',
                 'REFUSED: non-finite sensor samples',
                 'REFUSED: exo not identified (no 0x218 motor-ID status), so the angle sign is unknown')
CALIB_OK, CALIB_IMU_GRAVITY, CALIB_IMU_TILT, CALIB_IMU_OTHER, CALIB_REFUSED = 1, 2, 3, 4, 5
CALIB_MOVED, CALIB_NO_DATA, CALIB_NOT_FINITE, CALIB_NO_EXO = 5, 6, 7, 8
SIGN_CORR = 0.5                                          # |corr(sagittal gyro, encoder velocity)| needed to decide


@dataclass(frozen = True)
class Calibration:
    """One wearer's donning calibration: per leg (left, right) the IMU -> Nature-frame rotation."""
    rotations: list                                      # (2, 3, 3) as nested lists (JSON)
    standing_deg: list                                   # (2,) contract sign, logged only
    warnings: list
    created: str                                         # ISO time on the laptop that asked for it (Jetson clock unset)
    pelvis_rotation: list | None = None                  # (3, 3) pelvis IMU -> Nature pelvis frame; None: no pelvis IMU
    angle_sign: float | None = None                      # firmware Position -> flexion-negative; None: a mount reference
    gravity_norm: list | None = None                     # (2,) |mean standing accel| per thigh, m/s^2, logged only
    angle_zero_deg: list | None = None                   # (2,) contract sign, subtracted from the hip angle; [0, 0]: not
                                                         # zeroed; None: made before zeroing existed (recalibrate)
    imu_result: int = CALIB_OK                           # CALIB_RESULTS: CALIB_OK, or why ``rotations`` are not this
                                                         # wearer's (then they are the fixed transform's)


class CalibrationError(ValueError):
    """A calibration step that was refused; ``code`` indexes ``CALIB_RESULTS`` (what the GUI's banner shows)."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


def get_angle_zero(calibration: Calibration) -> npt.NDArray[np.float64]:
    """(2,) deg subtracted from the contract-sign hip angle."""
    return np.asarray(calibration.angle_zero_deg if calibration.angle_zero_deg is not None else [0.0, 0.0], np.float64)


def get_row_standing(calibration: Calibration) -> npt.NDArray[np.float64]:
    """(2,) the standing angle as it appears in converted rows (0 when zeroed): ``check_motion``'s reference."""
    return np.asarray(calibration.standing_deg, np.float64) - get_angle_zero(calibration)


def read_config(path: Path = CONFIG) -> dict:
    return json.loads(path.read_text())


MOTOR_ID_SETS = ('1,2', '0,1')                          # the two exos, by their (right, left) motor IDs
MOTOR_IDS_KNOWN, MOTOR_IDS_01 = 1 << 28, 1 << 29          # 0x218 status bits (HipExoController globals.h)


def get_motor_ids(status: float) -> str | None:
    """The exo the firmware detected, from 0x218's status word: '1,2', '0,1', or None (not resolved, no frame)."""
    word = int(status) if np.isfinite(status) else 0
    ids = None
    if word & MOTOR_IDS_KNOWN:
        ids = '0,1' if word & MOTOR_IDS_01 else '1,2'
    return ids


def get_angle_sign(names: tuple[str, ...] | None, config: dict, override: float | None = None,
                   motor_ids: str | None = '1,2') -> float:
    """The factor that makes the firmware Position flexion-negative. It follows the actuators:
    ``config['angle_sign'][motor_ids]`` for the live stream (``names`` None; ``motor_ids`` from ``get_motor_ids``) and
    current logs (all logged on the {1, 2} exo so far, hence the default); legacy layouts by their firmware: the
    51-float SD layout (pelvis IMU, no status word) was only logged on the pre-2026-11-19 actuators, flexion-positive
    (-1); the 39-float layout logged flexion-negative (+1). ``override`` for a recording that breaks the rule (52-float
    logs from the old actuators, if any; logs from the {0, 1} exo)."""
    legacy = names is not None and ('status' not in names)
    if not legacy and override is None and motor_ids not in MOTOR_ID_SETS:
        raise ValueError('exo not identified yet (no motor status frame resolved the motor IDs): angle_sign unknown')
    rule = (-1.0 if 'pelvis_acc_x' in names else 1.0) if legacy else float(config['angle_sign'].get(motor_ids, 0.0))
    sign = rule if override is None else float(override)
    if sign not in (-1.0, 1.0):
        raise ValueError(f'angle_sign must be -1 or +1, got {sign}')
    return sign


def build_nature_pelvis_frame(path: Path) -> npt.NDArray[np.float64]:
    """The average Nature pelvis frame (3, 3), rows (up, mediolateral, anterior) (``jme_data.get_nature_pelvis_frame``)."""
    frame = np.load(path)['pelvis'].astype(np.float64)
    if frame.shape != (3, 3) or not np.allclose(frame @ frame.T, np.eye(3), atol = 1e-9):
        raise ValueError(f'{path}: expected an orthonormal 3 x 3 pelvis frame, got shape {frame.shape}')
    return frame


def build_nature_frames(path: Path) -> npt.NDArray[np.float64]:
    """The average Nature thigh frames, (2, 3, 3) left, right; rows (up, mediolateral, anterior)."""
    data = np.load(path)
    frames = np.stack([data[s] for s in SIDES]).astype(np.float64)
    if frames.shape != (2, 3, 3) or not np.allclose(frames @ frames.transpose(0, 2, 1), np.eye(3), atol = 1e-9):
        raise ValueError(f'{path}: expected two orthonormal 3 x 3 frames, got shape {frames.shape}')
    return frames


def upsample(x: npt.NDArray) -> npt.NDArray:
    """100 Hz -> 200 Hz along axis 0 by linear interpolation: (n, ...) -> (2n - 1, ...), as ``nature_frame.upsample``."""
    out = np.empty((2 * len(x) - 1,) + x.shape[1:], dtype = np.float64)
    out[0::2] = x
    out[1::2] = 0.5 * (x[:-1] + x[1:])
    return out


def convert_leg(angle_deg: npt.NDArray, acc: npt.NDArray, gyr: npt.NDArray, rotation: npt.NDArray) -> npt.NDArray[np.float64]:
    """One leg, whole arrays: (n,) deg contract sign, (n, 3) m/s^2, (n, 3) rad/s -> (n, 8) LEG8 (scirob_replay.convert_leg)."""
    return np.column_stack([angle_deg, ft.get_causal_velocity(angle_deg), acc @ rotation.T, np.rad2deg(gyr) @ rotation.T])


def check_angle_sign(walk_deg: npt.NDArray) -> None:
    """Fail if the walking hip angle (n, 2) relative to standing swings further positive than negative: walking flexes
    the hip further than it extends, so in the contract's flexion-negative sign the minimum is the larger excursion
    (``nature_frame.check_angle_sign``). Legs that do not move are skipped."""
    for leg, s in enumerate(SIDES):
        lo, hi = np.percentile(walk_deg[:, leg], [1, 99])
        if hi - lo > 10 and -lo < hi:
            raise ValueError(f'{s}: the walking hip angle swings further positive ({hi:+.0f} deg) than negative '
                             f'({lo:+.0f} deg). The models expect flexion-negative: check angle_sign (live_config.json) for these actuators')


def check_converted(x: npt.NDArray, side: str) -> list[str]:
    """A converted walking bout (n, 8) must look like Nature's (``scirob_replay.check_converted``, nominal): the sagittal
    gyro moves against the encoder velocity and gravity is mostly on +y. Raises if not; warns on gravity magnitude."""
    g = x[:, 2:5].mean(axis = 0)                                                 # mean accel, Nature (x, y, z)
    r = sg.get_corr(x[:, 7], x[:, 1])
    problems = ([f'sagittal gyro vs encoder velocity r = {r:.2f}'] if r > -0.5 else []) + \
               ([f'gravity only {g[1]:.2f} m/s^2 on +y'] if g[1] < 0.6 * np.linalg.norm(g) else [])
    if problems:
        raise ValueError(f'{side}: converted signals do not match the Nature conventions: ' + '; '.join(problems))
    norm = float(np.linalg.norm(g))
    return [f'{side}: mean gravity {norm:.2f} m/s^2 (accelerometer scale?)'] if abs(norm - 9.81) > 0.05 * 9.81 else []


def get_standing_rotation(acc: npt.NDArray, mount_frame: npt.NDArray, nature_frame: npt.NDArray, label: str
                          ) -> tuple[npt.NDArray[np.float64], float, float]:
    """One IMU's standing accel (n, 3) -> its IMU -> Nature rotation (3, 3), its up axis's angle (deg) from the mount's,
    and |g| (m/s^2, logged only: no scale correction). Up from gravity; the mediolateral axis from ``mount_frame``
    (rows up, ML, anterior in IMU coordinates) made orthogonal to the new up, as ``signals.solve_imu_frame`` does with
    the walking gyro axis. Refuses |g| more than 15% off 9.81 or up more than ``MAX_TILT_DEG`` from the mount."""
    g = acc.mean(axis = 0)                                                                # (3,) gravity reaction
    norm = float(np.linalg.norm(g))
    if abs(norm - 9.81) > 0.15 * 9.81:
        raise CalibrationError(CALIB_IMU_GRAVITY, f'{label}: mean standing accel {norm:.2f} m/s^2: not still, or the IMU is not reporting')
    up = g / norm
    tilt = float(np.degrees(np.arccos(np.clip(up @ mount_frame[0], -1, 1))))
    if tilt > MAX_TILT_DEG:
        raise CalibrationError(CALIB_IMU_TILT, f"{label}: standing up axis is {tilt:.0f} deg from the mount's (> {MAX_TILT_DEG:.0f}): not "
                         'standing upright, or the IMU was remounted (redo the mount reference)')
    ml = mount_frame[1] - (mount_frame[1] @ up) * up
    ml = ml / np.linalg.norm(ml)
    return nature_frame.T @ np.vstack([up, ml, np.cross(up, ml)]), tilt, norm


def get_standing_angle(angle_deg: npt.NDArray, stand: npt.NDArray[np.bool_], angle_sign: float
                       ) -> npt.NDArray[np.float64]:
    """angle_deg (n, 2) firmware sign, stand (n,) mask -> (2,) the standing hip angle, contract sign, deg. Refuses
    fewer than 50 still samples, non-finite ones, and a hip that moved more than ``STILL_RANGE_DEG`` over them
    (Calibrate pressed while walking, 2026-12-09: a zero taken mid-stride is silently wrong by tens of degrees)."""
    if angle_deg.ndim != 2 or angle_deg.shape[1] != 2 or stand.shape != (len(angle_deg),):
        raise ValueError(f'shapes: angle {angle_deg.shape}, stand {stand.shape}')
    if stand.sum() < 50:
        raise CalibrationError(CALIB_NO_DATA, f'{stand.sum()} still samples, need 50')
    if not np.isfinite(angle_deg[stand]).all():
        raise CalibrationError(CALIB_NOT_FINITE, 'non-finite hip angle samples')
    moved = np.ptp(angle_deg[stand], axis = 0)                                          # (2,) deg
    if (moved > STILL_RANGE_DEG).any():
        raise CalibrationError(CALIB_MOVED, f'not standing still: the hip angles moved {np.round(moved, 1)} deg (more '
                               f'than {STILL_RANGE_DEG:g}) during calibration; stand still and calibrate again')
    return (angle_sign * angle_deg[stand]).mean(axis = 0)


def build_angle_calibration(angle_deg: npt.NDArray, stand: npt.NDArray[np.bool_], fixed: Calibration, created: str, *,
                            angle_sign: float, standing_target_deg: npt.NDArray, imu_result: int) -> Calibration:
    """The standing hip angle alone (``get_standing_angle``), on the fixed thigh transform ``fixed`` (D12): what is
    saved when the per-person IMU part of a Calibrate fails (``imu_result``: why). Standing then reads
    ``standing_target_deg``; no pelvis rotation, so the pelvis models stay blocked."""
    standing = get_standing_angle(angle_deg, stand, angle_sign)                         # (2,)
    zero = standing - np.asarray(standing_target_deg, np.float64)
    return Calibration(fixed.rotations, standing.tolist(), [f'standing angle only: {CALIB_RESULTS[imu_result]}'], created,
                       None, float(angle_sign), None, zero.tolist(), imu_result)


def build_power_on_calibration(fixed: Calibration, angle_sign: float, standing_target_deg: npt.NDArray) -> Calibration:
    """No Calibrate at all (D12): the fixed thigh transform, and the board's power-on encoder zero taken as upright
    standing, so it reads ``standing_target_deg``. Wrong by the wearer's posture at motor power-on."""
    target = np.asarray(standing_target_deg, np.float64)
    return Calibration(fixed.rotations, [0.0, 0.0], ['power-on zero: assumes the board was powered on standing upright'],
                       'power-on', None, float(angle_sign), None, (-target).tolist())


def resolve_calibration(standing: Calibration | None, fixed: Calibration, per_person: bool, angle_sign: float | None,
                        standing_target_deg: npt.NDArray) -> tuple[Calibration | None, int]:
    """The calibration the converter runs on and its ``CALIB_KINDS`` index, for the selected model. ``per_person``
    (the pelvis models): the Calibrate result as saved, None until one with its IMU part exists. Otherwise (D12) the
    fixed thigh rotations, with the hip angle from the Calibrate result, or from the power-on zero while there is none
    (None until the exo's ``angle_sign`` is known)."""
    out: tuple[Calibration | None, int] = (None, 0)
    if per_person:
        if standing is not None and standing.imu_result == CALIB_OK:
            out = (standing, 3)
    elif standing is not None:
        out = (replace(standing, rotations = fixed.rotations), 2)
    elif angle_sign is not None:
        out = (build_power_on_calibration(fixed, angle_sign, standing_target_deg), 1)
    return out


def build_standing_calibration(angle_deg: npt.NDArray, acc: npt.NDArray, stand: npt.NDArray[np.bool_],
                               mount: Calibration, nature_frames: npt.NDArray, created: str,
                               pelvis_acc: npt.NDArray | None = None, nature_pelvis: npt.NDArray | None = None, *,
                               angle_sign: float, standing_range_deg: tuple[float, float] | None = (-20.0, 5.0),
                               zero_angle: bool = False, standing_target_deg: npt.NDArray | None = None) -> Calibration:
    """The per-person calibration, live and offline: per IMU (both thighs, and the pelvis when it reports and the mount
    has one), "up" from gravity while standing still; the mediolateral axis (rotation about vertical, which gravity
    cannot see) from ``mount``: the IMUs are fixed to the cuffs and belt, so that axis follows the hardware, not the
    wearer. angle_deg (n, 2) firmware sign, acc (n, 2, 3) m/s^2, pelvis_acc (n, 3) m/s^2; stand (n,) mask. Refuses a
    hip that moved (``get_standing_angle``) and, unless ``standing_range_deg`` is None (the live runtime: the zero
    absorbs the posture at motor power-on), a standing hip angle (contract sign) outside it.
    ``zero_angle``: the standing angle minus ``standing_target_deg`` (default 0; D12: the Nature subjects' standing
    angle) becomes ``angle_zero_deg`` (subtracted by ``convert_legs`` / ``LiveConverter``), so standing reads the target."""
    n = len(angle_deg)
    if acc.shape != (n, 2, 3) or angle_deg.shape != (n, 2) or stand.shape != (n,):
        raise ValueError(f'shapes: angle {angle_deg.shape}, acc {acc.shape}, stand {stand.shape} ({stand.sum()} still)')
    standing = get_standing_angle(angle_deg, stand, angle_sign)                         # (2,) contract sign, deg
    if not np.isfinite(acc[stand]).all():
        raise CalibrationError(CALIB_NOT_FINITE, 'non-finite calibration samples')
    lo, hi = standing_range_deg or (-np.inf, np.inf)
    if not ((standing >= lo) & (standing <= hi)).all():
        raise ValueError(f'standing hip angle {np.round(standing, 1)} deg is outside [{lo:g}, {hi:g}] (flexion '
                         'negative): power the exo on while the wearer stands upright, or check angle_sign')
    mount_frames = nature_frames @ np.asarray(mount.rotations)                           # (2, 3, 3) IMU frame rows
    rotations, norms = [], []
    warnings = [f'stand-only; mediolateral axis from mount {mount.created}']
    for i, s in enumerate(SIDES):
        rotation, tilt, norm = get_standing_rotation(acc[stand, i], mount_frames[i], nature_frames[i], s)
        rotations.append(rotation)
        norms.append(norm)
        warnings.append(f'{s}: up {tilt:.1f} deg from the mount reference, |g| {norm:.2f} m/s^2')
    pelvis_rotation = None
    has_pelvis = pelvis_acc is not None and float(np.linalg.norm(pelvis_acc[stand].mean(axis = 0))) > 5.0
    if has_pelvis and mount.pelvis_rotation is not None and nature_pelvis is not None:
        rotation, tilt, norm = get_standing_rotation(pelvis_acc[stand], nature_pelvis @ np.asarray(mount.pelvis_rotation),
                                                     nature_pelvis, 'pelvis')
        pelvis_rotation = rotation.tolist()
        warnings.append(f'pelvis: up {tilt:.1f} deg from the mount reference, |g| {norm:.2f} m/s^2')
    else:
        warnings.append('no pelvis calibration (no pelvis IMU, or the mount has none): pelvis models stay at 0')
    target = np.zeros(2) if standing_target_deg is None else np.asarray(standing_target_deg, np.float64)
    zero = standing - target if zero_angle else np.zeros(2)
    warnings.append(f'hip angle zero {np.round(zero, 2)} deg' + (f' (standing reads {target} deg)' if zero_angle else ' (not zeroed)'))
    return Calibration(np.stack(rotations).tolist(), standing.tolist(), warnings, created, pelvis_rotation,
                       float(angle_sign), norms, zero.tolist())


def save_calibration(calibration: Calibration, path: Path) -> None:
    """Atomically, so a crash never leaves half a file."""
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(asdict(calibration), indent = 1))
    tmp.replace(path)


def load_calibration(path: Path) -> Calibration:
    calibration = Calibration(**json.loads(path.read_text()))
    if np.asarray(calibration.rotations).shape != (2, 3, 3):
        raise ValueError(f'{path}: rotations must be (2, 3, 3)')
    return calibration


def convert_legs(angle_deg: npt.NDArray, acc: npt.NDArray, gyr: npt.NDArray, calibration: Calibration
                 ) -> npt.NDArray[np.float64]:
    """Whole arrays, the vectorized twin of ``LiveConverter.push`` (same steps, same order, velocity filter from zero
    state): angle_deg (n, 2) firmware sign, acc (n, 2, 3) m/s^2, gyr (n, 2, 3) rad/s -> (2n - 1, 2, 8) LEG8 per leg."""
    n = len(angle_deg)
    if angle_deg.shape != (n, 2) or acc.shape != (n, 2, 3) or gyr.shape != (n, 2, 3):
        raise ValueError(f'shapes: angle {angle_deg.shape}, acc {acc.shape}, gyr {gyr.shape}; expected (n, 2), (n, 2, 3)')
    if calibration.angle_sign not in (-1.0, 1.0):
        raise ValueError(f'calibration {calibration.created} has no angle_sign')
    rotations = np.asarray(calibration.rotations, dtype = np.float64)                     # (2, 3, 3)
    angle = upsample(calibration.angle_sign * np.asarray(angle_deg, np.float64)) - get_angle_zero(calibration)  # (N, 2)
    acc2 = upsample(np.asarray(acc, np.float64))                                          # (N, 2, 3)
    gyr2 = np.rad2deg(upsample(np.asarray(gyr, np.float64)))                              # (N, 2, 3) deg/s
    step = np.zeros_like(angle)
    step[1:] = (angle[1:] - angle[:-1]) * RATE_HZ                                          # (N, 2) backward difference
    b, a = butter(2, VELOCITY_CUTOFF_HZ, fs = RATE_HZ)
    velocity = lfilter(b, a, step, axis = 0)                                               # (N, 2), zero initial state
    return np.concatenate([angle[..., None], velocity[..., None], np.einsum('lij,nlj->nli', rotations, acc2),
                           np.einsum('lij,nlj->nli', rotations, gyr2)], axis = 2)          # (N, 2, 8)


def convert_pelvis(pelvis: npt.NDArray, calibration: Calibration) -> npt.NDArray[np.float64] | None:
    """Pelvis (n, 6) accel m/s^2 then gyro rad/s -> (2n - 1, 6) PELVIS6, the twin of ``LiveConverter.push_pelvis``;
    None without a pelvis calibration."""
    out = None
    if calibration.pelvis_rotation is not None:
        rotation = np.asarray(calibration.pelvis_rotation, dtype = np.float64)            # (3, 3)
        up = upsample(np.asarray(pelvis, np.float64))                                      # (N, 6)
        out = np.column_stack([up[:, :3] @ rotation.T, np.rad2deg(up[:, 3:]) @ rotation.T])
    return out


def check_motion(rows: npt.NDArray, standing_deg: npt.NDArray) -> str:
    """The runtime sign monitor on one converted window (n, 2, >= 8), Nature frame. Per moving leg (velocity std above
    ``MOVING_DEG_S``) the sagittal gyro (channel 7) must move against the encoder velocity (channel 1): corr below
    -``SIGN_CORR`` is right, above +``SIGN_CORR`` wrong. Wrong is then attributed by the angle's excursion from
    ``standing_deg`` (2,): walking flexes further than it extends, so a positive-dominant excursion means the angle
    sign is wrong, else the IMU heading is. One of ``SIGN_CHECKS``; 'pending' until a moving leg decides."""
    x = np.asarray(rows, np.float64)
    results = []
    for leg in range(2):
        moving = float(np.std(x[:, leg, 1])) > MOVING_DEG_S
        r = sg.get_corr(x[:, leg, 7], x[:, leg, 1]) if moving else 0.0
        lo, hi = np.percentile(x[:, leg, 0] - standing_deg[leg], [1, 99])
        wrong = 'angle sign wrong' if -lo < hi else 'IMU mount flipped'
        results.append('ok' if r < -SIGN_CORR else (wrong if r > SIGN_CORR else 'pending'))
    failed = [r for r in results if r not in ('ok', 'pending')]
    return failed[0] if failed else ('ok' if 'ok' in results else 'pending')


class LiveConverter:
    """Streaming ``convert_leg`` for both legs: one 100 Hz sample in, the 200 Hz LEG8 rows out. Owns the previous
    sample and the velocity filter's state; ``reset`` when the stream restarts (the offline filter starts from zero)."""

    def __init__(self, calibration: Calibration) -> None:
        if calibration.angle_sign not in (-1.0, 1.0):
            raise ValueError(f'calibration {calibration.created} has no angle_sign (made before it existed): recalibrate')
        self.angle_sign = float(calibration.angle_sign)
        self.angle_zero = get_angle_zero(calibration)                                   # (2,) contract sign, deg
        self.rotations = np.asarray(calibration.rotations, dtype = np.float64)          # (2, 3, 3)
        self.pelvis_rotation = (None if calibration.pelvis_rotation is None
                                else np.asarray(calibration.pelvis_rotation, dtype = np.float64))   # (3, 3) or None
        self.b, self.a = butter(2, VELOCITY_CUTOFF_HZ, fs = RATE_HZ)
        self.reset()

    def reset(self) -> None:
        self.previous = None                                                            # last raw sample (angle, acc, gyr)
        self.previous_pelvis = None                                                     # last raw pelvis (6,)
        self.zi = np.zeros((2, max(len(self.a), len(self.b)) - 1))                      # (legs, filter order)
        self.last_angle = None                                                          # (2,) last 200 Hz angle, deg

    def push(self, angle_deg: npt.NDArray, acc: npt.NDArray, gyr: npt.NDArray) -> npt.NDArray[np.float64]:
        """(2,) firmware deg, (2, 3) m/s^2, (2, 3) rad/s -> (k, 2, 8) LEG8 per leg (left, right), k = 1 first, else 2."""
        sample = (self.angle_sign * np.asarray(angle_deg, np.float64) - self.angle_zero, np.asarray(acc, np.float64),
                  np.asarray(gyr, np.float64))
        if self.previous is None:
            raws = [sample]
        else:
            raws = [tuple(0.5 * (p + c) for p, c in zip(self.previous, sample)), sample]          # midpoint, then new
        self.previous = sample
        rows = np.empty((len(raws), 2, 8))
        for k, (angle, a, g) in enumerate(raws):
            step = np.zeros(2) if self.last_angle is None else (angle - self.last_angle) * RATE_HZ  # (2,) deg/s
            self.last_angle = angle
            for leg in range(2):
                velocity, self.zi[leg] = lfilter(self.b, self.a, step[leg:leg + 1], zi = self.zi[leg])
                rows[k, leg] = np.r_[angle[leg], velocity[0], self.rotations[leg] @ a[leg],
                                     self.rotations[leg] @ np.rad2deg(g[leg])]
        return rows

    def push_pelvis(self, pelvis: npt.NDArray) -> npt.NDArray[np.float64]:
        """Pelvis (6,) accel m/s^2 then gyro rad/s -> (k, 6) PELVIS6 in the Nature pelvis frame at 200 Hz, k as
        ``push`` (call both every sample). Zeros without a pelvis calibration: the pelvis models are gated off then."""
        sample = np.asarray(pelvis, np.float64)
        raws = [sample] if self.previous_pelvis is None else [0.5 * (self.previous_pelvis + sample), sample]
        self.previous_pelvis = sample
        rows = np.zeros((len(raws), 6))
        if self.pelvis_rotation is not None:
            for k, raw in enumerate(raws):
                rows[k] = np.r_[self.pelvis_rotation @ raw[:3], self.pelvis_rotation @ np.rad2deg(raw[3:])]
        return rows


def to_bilateral(legs: npt.NDArray, pelvis: npt.NDArray | None = None) -> npt.NDArray:
    """(N, 2, 8) per leg and (N, 6) pelvis -> (N, 2, 22) CHANNELS: each leg's own 8, the other leg's, then the pelvis
    (unmirrored here; ``run_jme`` mirrors the left leg). No pelvis: zeros."""
    pelvis = np.zeros((len(legs), 6)) if pelvis is None else pelvis
    return np.concatenate([legs, legs[:, ::-1], np.repeat(pelvis[:, None], 2, axis = 1)], axis = 2)


def get_frozen(legs: list[npt.NDArray], ends: npt.NDArray[np.int64]) -> npt.NDArray[np.bool_]:
    """(T,) per 3 s window ending at ``ends``: a frozen encoder, some leg's hip angle (channel 0) dead flat while its
    thigh gyro (channel 7) moves (std above ``MOVING_DEG_S``); such a window gets no u. A flat angle on a still thigh
    is standing and does get u. ``legs``: per leg (N, >= 8) LEG8 rows. HIP014's right encoder reads 0 throughout."""
    frozen = np.zeros(len(ends), bool)
    starts = np.asarray(ends) - (AWARENESS_WINDOW - 1)
    for leg in legs:
        angle = np.lib.stride_tricks.sliding_window_view(leg[:, 0], AWARENESS_WINDOW)[starts]   # (T, 600) view
        gyro = np.lib.stride_tricks.sliding_window_view(leg[:, 7], AWARENESS_WINDOW)[starts]
        frozen |= (np.ptp(angle, axis = 1) == 0) & (gyro.std(axis = 1) > MOVING_DEG_S)
    return frozen


def build_awareness_inputs(window: npt.NDArray) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """The last 3 s (600, 2, 16) -> the awareness layer's 16 signals (1, 16, 600) and 7 rhythm features (1, 7), as
    ``awareness_replay.get_inputs`` at one window end: per leg, left first, unmirrored, ae_data order; the features
    from ``features.get_spectral_features`` on each hip angle and ``get_step_regularity`` on the thighs' long axis.
    NaN features (missing samples, or a frozen encoder: a leg's angle dead flat while its thigh gyro moves) mean the
    window gets no u (``awareness.get_features`` refuses it); a flat angle on a still thigh is standing and gets u."""
    if window.shape != (AWARENESS_WINDOW, 2, len(CHANNELS)):
        raise ValueError(f'expected ({AWARENESS_WINDOW}, 2, {len(CHANNELS)}), got {window.shape}')
    legs = [window[:, i, :8].astype(np.float64) for i in range(2)]                        # (600, 8) own leg
    frozen = get_frozen(legs, np.array([AWARENESS_WINDOW - 1]))[0]                      # as awareness_replay
    signals = np.concatenate([legs[0][:, LEG_TO_SIGNALS], legs[1][:, LEG_TO_SIGNALS]], axis = 1)   # (600, 16)
    ends = np.array([AWARENESS_WINDOW - 1])
    spec = [ft.get_spectral_features(leg[:, 0], ends) for leg in legs]
    step = ft.get_step_regularity(legs[0][:, 3], legs[1][:, 3], spec[0]['stride_lag'], ends)   # long axis: Nature y
    step = np.where(np.isfinite(spec[0]['stride_regularity']), step, np.nan)
    features = np.column_stack([spec[0]['dominant_hz'], spec[1]['dominant_hz'], spec[0]['spectral_entropy'],
                                spec[1]['spectral_entropy'], spec[0]['stride_regularity'], spec[1]['stride_regularity'],
                                step])                                                     # (1, 7), awareness.RHYTHM order
    features = np.where(frozen, np.nan, features)
    return signals.T[None].astype(np.float32), features.astype(np.float32)               # (600, 16) -> (1, 16, 600)


class RingBuffer:
    """The last ``capacity`` 200 Hz rows (2, 16); ``latest(n)`` returns them oldest first, (n, 2, 16)."""

    def __init__(self, capacity: int) -> None:
        self.data = np.zeros((2 * capacity, 2, len(CHANNELS)), np.float32)                # doubled: contiguous reads
        self.capacity, self.head, self.count = capacity, 0, 0

    def push(self, rows: npt.NDArray) -> None:
        for row in rows:
            self.data[self.head] = self.data[self.head + self.capacity] = row
            self.head = (self.head + 1) % self.capacity
            self.count = min(self.count + 1, self.capacity)

    def latest(self, n: int) -> npt.NDArray[np.float32]:
        if n > self.count:
            raise ValueError(f'asked for {n} rows, {self.count} buffered')
        end = self.head + self.capacity
        return self.data[end - n:end]

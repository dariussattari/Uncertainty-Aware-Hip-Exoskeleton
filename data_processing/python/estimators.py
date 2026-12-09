"""The candidate joint-moment estimators (JMEs) on one recording, run as deployed: one window per 100 Hz tick, ending
at that tick, PyTorch fp32 on the CPU.

What goes into each model (``ESTIMATORS``):

| model (D08 name) | run folder | inputs per leg | IMU frame | needs pelvis |
|---|---|---|---|---|
| Nature → Sci-Rob: both legs, perturbed | ft_nature_bilateral_aug | 16: own hip + thigh, other hip + thigh | Nature (``nature_frame``) | no |
| Sci-Rob: both legs | scirob_bilateral | 16 | Nature | no |
| Sci-Rob: hip + thigh | scirob_hip_thigh | 8: own hip + thigh | Nature | no |
| Nature: both legs, perturbed | nature_bilateral_aug | 16 | Nature | no |
| Sci-Rob: hip + thigh + pelvis | scirob_hip_thigh_pelvis | 14: own hip + thigh + pelvis | Nature (thigh and pelvis) | yes |
| Lab Model | deployment/artifacts/lab_model | 14: hip angle, encoder velocity, thigh IMU, pelvis IMU | raw sensor frames (lab remap) | yes |

These are the D08 short list (★ in ``D08_val_ranking.png``) plus the Lab Model.

Our models (the D08 short list, 3 seeds each, ``ml/nature/estimator/runs/d08/<model>_s<seed>``): channels in the
Nature frame (``nature_frame.calibrate``), standardized by the run's own mean/std, 249-sample window (the TCN's
receptive field, 1.245 s), both legs through the same network with the left leg mirrored (accel z, gyro x, gyro y
negated: ``moment_model.get_left_sign``). Output: hip moment N m/kg, flexion-positive, estimating the moment 50 ms
before the window end (``HIP_DELAY``).

The Lab Model (HipExoGPUCode dev/lucien TCN, PyTorch weights of the deployed engine, D08) through main.py's pipeline:
the lab's axis remap (``can_rx._remap_buffer``: accel/gyro (-y, x, z), hip angle negated, velocity from the motor's
ERPM with 10 Hz low-pass), its fixed scaler, 2x upsampling, and 186 interleaved L/R rows. Output sign flipped to flexion-positive. The remap's
angle negation is right for the 51-float firmware (it logs the angle flexion-positive); here the angle is made
flexion-negative with ``live_inputs.get_angle_sign`` instead, which reproduces it there and holds on the newer actuators.

Without a pelvis IMU in the recording (39-float firmware), the pelvis models are left out.
"""
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import pickle
import sys

import numpy as np
import numpy.typing as npt
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'deployment'))
import moment_model as mm  # noqa: E402
from models.moment_tcn import get_receptive_field  # noqa: E402  (ml/common, put on the path by moment_model)
import nature_frame as nf  # noqa: E402

RUNS = REPO / 'ml' / 'nature' / 'estimator' / 'runs' / 'd08'
SEEDS = (0, 1, 2)
TICK = 2                                                  # 200 Hz samples per 100 Hz control tick
WINDOW = get_receptive_field()                            # our JMEs' window: 249 samples (1.245 s)
LAB_REPO = REPO.parent / 'HipExoGPUCode'
LAB_WEIGHTS = REPO / 'deployment' / 'artifacts' / 'lab_model' / 'current_best_TCN.pt'
LAB_SEQ = 186                                             # interleaved rows: 93 samples of each leg
LAB_SCALER_PELVIS = slice(8, 14)
ERPM_TO_RAD_S = (1 / 32) * (np.pi / 180)                  # can_rx.py
LAB_TO_FLEXION = -1.0                                     # the Lab Model outputs Sci-Rob's extension-positive moment


@dataclass(frozen = True)
class Estimator:
    name: str
    label: str
    color: str
    linestyle: str | tuple
    inputs: str
    needs_pelvis: bool
    lab: bool = False                                     # the Lab Model: raw frames, one run, no seeds


# names and family colours as in the D08 figures (plot_d08.py): Nature blue, Sci-Rob purple, Nature → Sci-Rob green,
# Lab Model crimson; within the Sci-Rob family, shade and line style tell the three apart
ESTIMATORS = (
    Estimator('ft_nature_bilateral_aug', 'Nature → Sci-Rob: both legs, perturbed', '#1baf7a', '-', '16, Nature frame', False),
    Estimator('scirob_bilateral', 'Sci-Rob: both legs', '#a98be3', '-', '16, Nature frame', False),
    Estimator('scirob_hip_thigh', 'Sci-Rob: hip + thigh', '#7a4fd0', '-', '8, Nature frame', False),
    Estimator('nature_bilateral_aug', 'Nature: both legs, perturbed', '#2a78d6', '-', '16, Nature frame', False),
    Estimator('scirob_hip_thigh_pelvis', 'Sci-Rob: hip + thigh + pelvis', '#7a4fd0', (0, (1, 1.5)), '14, Nature frame', True),
    Estimator('lab_model', 'Lab Model', '#c23b6b', '-', '14, raw frames', True, lab = True),
)
LABELS = {e.name: e.label for e in ESTIMATORS}


def get_available(pelvis_logged: bool) -> list[Estimator]:
    """Every candidate the recording can feed: the pelvis models only with a pelvis IMU."""
    return [e for e in ESTIMATORS if pelvis_logged or not e.needs_pelvis]


def get_ticks(n: int, window: int, span: npt.NDArray[np.bool_]) -> npt.NDArray[np.int64]:
    """200 Hz indices of the 100 Hz ticks (even samples) with a full ``window`` behind them, inside ``span`` (N,)."""
    ticks = np.arange(0, n, TICK)
    return ticks[(ticks >= window - 1) & span[ticks]]


# ----------------------------------------------------------------------------- our JMEs (Nature frame)

@torch.inference_mode()
def predict_run(x: npt.NDArray[np.float32], have: list[str], run: Path, span: npt.NDArray[np.bool_]
                ) -> npt.NDArray[np.float32]:
    """One run's best.pt, one window per tick in ``span``: x (N, 2, C) with channel names ``have`` -> (N, 2) N m/kg
    flexion-positive, NaN off the ticks."""
    model, meta = mm.load_run(run)
    missing = [c for c in meta['channels'] if c not in have]
    if missing:
        raise ValueError(f'{run.name}: channels {missing} are not in the inputs {have}')
    cols = [have.index(c) for c in meta['channels']]                                      # e.g. own leg only (8)
    window = model.model.receptive_field
    sign = torch.from_numpy(mm.get_left_sign(meta['channels']))                           # (C,)
    ends = get_ticks(len(x), window, span)
    idx = torch.from_numpy(ends)[:, None] - torch.arange(window - 1, -1, -1)               # (T, W) oldest first
    xt = torch.from_numpy(x)
    pred = np.full((len(x), 2), np.nan, np.float32)
    for leg in range(2):
        w = xt[idx, leg][..., cols] * (sign if leg == 0 else 1.0)                          # (T, W, C), left mirrored
        pred[ends, leg] = torch.cat([model(b.transpose(1, 2).contiguous())[:, 0]
                                     for b in w.split(1024)]).numpy()                      # (T, C, W) -> (T,)
    if not np.isfinite(pred[ends]).all():
        raise FloatingPointError(f'{run.name}: non-finite predictions')
    return pred


def predict_jme(inputs: nf.NatureInputs, estimator: Estimator, span: npt.NDArray[np.bool_]) -> npt.NDArray[np.float32]:
    """Every seed of one of our JMEs: (S, N, 2). The pelvis (same for both legs) is appended to the 16 leg channels."""
    x, have = inputs.x, list(nf.CHANNELS)
    if estimator.needs_pelvis:
        x = np.concatenate([x, np.broadcast_to(inputs.pelvis[:, None], (len(x), 2, 6))], axis = 2)   # (N, 2, 22)
        have += nf.PELVIS
    return np.stack([predict_run(x, have, RUNS / f'{estimator.name}_s{s}', span) for s in SEEDS])


# ----------------------------------------------------------------------------- the Lab Model (raw frames)

def load_lab_model() -> tuple[torch.nn.Module, npt.NDArray, npt.NDArray]:
    """The Lab Model's PyTorch weights in eval mode, and the deployed scaler's mean and scale (14,)."""
    spec = importlib.util.spec_from_file_location('lab_models', LAB_REPO / 'models.py')   # ours is also `models`
    lab_models = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lab_models)
    model = lab_models.TCNModel(14, 1, [186, 50, 50, 50, 50], 4, 0.2)                      # export_onnx.py's values
    model.load_state_dict(torch.load(LAB_WEIGHTS, map_location = 'cpu', weights_only = False)['model_state_dict'])
    with open(LAB_REPO / 'online_deployed' / 'model' / 'fixed_scaler.pkl', 'rb') as fh:
        scaler = pickle.load(fh)
    return model.eval(), scaler.mean_.astype(np.float64), scaler.scale_.astype(np.float64)


def get_lab_rows(f: dict[str, npt.NDArray], angle_sign: float) -> npt.NDArray[np.float64]:
    """SD fields (100 Hz) -> the Lab Model's 14 raw features per leg, as ``can_rx._remap_buffer``: (n, 2, 14).
    Hip angle times ``angle_sign`` (``live_inputs.get_angle_sign``; the lab's negation is the 51-float case) and
    velocity signed left +, right - (both come out flexion-negative on either actuator generation);
    pelvis accel then gyro x, y, z unchanged, the same for both legs."""
    pelvis = np.column_stack([f[f'pelvis_{k}_{a}'] for k in ('acc', 'gyro') for a in 'xyz'])  # (n, 6)
    rows = []
    for s, velo_sign in (('l', 1.0), ('r', -1.0)):
        acc = np.column_stack([-f[f'{s}_imu_acc_y'], f[f'{s}_imu_acc_x'], f[f'{s}_imu_acc_z']])
        gyr = np.column_stack([-f[f'{s}_imu_gyro_y'], f[f'{s}_imu_gyro_x'], f[f'{s}_imu_gyro_z']])
        rows.append(np.column_stack([np.deg2rad(angle_sign * f[f'{s}_motor_pos']),
                                     velo_sign * f[f'{s}_motor_speed'] * ERPM_TO_RAD_S, acc, gyr, pelvis]))
    return np.stack(rows, axis = 1)


@torch.inference_mode()
def run_lab_interleaved(model: torch.nn.Module, left: npt.NDArray, right: npt.NDArray, ticks: npt.NDArray) -> npt.NDArray:
    """Scaled 200 Hz rows (n, 14) per leg, interleaved L, R as main.py's window_mode 'interleaved': at sample k the
    left window ends on row 2k, the right on 2k + 1. -> (T, 2), Sci-Rob sign."""
    inter = np.empty((2 * len(left), 14), np.float32)
    inter[0::2], inter[1::2] = left, right                                                # (2n, 14)
    win = np.lib.stride_tricks.sliding_window_view(inter, LAB_SEQ, axis = 0)               # (2n - 185, 14, 186)
    out = np.empty((len(ticks), 2), np.float32)
    for leg in range(2):
        rows = 2 * ticks + leg - (LAB_SEQ - 1)
        out[:, leg] = torch.cat([model(torch.from_numpy(np.ascontiguousarray(win[c])))[:, 0]
                                 for c in np.array_split(rows, max(1, len(rows) // 4096))]).numpy()
    return out


def predict_lab(t_s: npt.NDArray, f: dict[str, npt.NDArray], estimator: Estimator, span: npt.NDArray[np.bool_],
                angle_sign: float) -> npt.NDArray[np.float32]:
    """The Lab Model through main.py's pipeline on the raw 100 Hz fields: (1, 2n - 1, 2) on the 200 Hz grid."""
    from scipy.signal import butter, lfilter, lfilter_zi
    model, mean, scale = load_lab_model()
    b, a = butter(2, 10.0, fs = 100)
    raw = get_lab_rows(f, angle_sign)                                                      # (n, 2, 14)
    v = raw[:, :, 1]
    raw[:, :, 1] = np.stack([lfilter(b, a, v[:, k], zi = lfilter_zi(b, a) * v[0, k])[0] for k in range(2)], 1)
    _, up = nf.upsample(t_s, (raw - mean) / scale)                                        # (N, 2, 14) at 200 Hz
    ticks = get_ticks(len(up), LAB_SEQ // 2 + 1, span)                                     # tick >= 93: 2 * tick >= 186 rows
    pred = np.full((len(up), 2), np.nan, np.float32)
    pred[ticks] = LAB_TO_FLEXION * run_lab_interleaved(model, up[:, 0].astype(np.float32), up[:, 1].astype(np.float32), ticks)
    if not np.isfinite(pred[ticks]).all():
        raise FloatingPointError(f'{estimator.name}: non-finite predictions')
    return pred[None]

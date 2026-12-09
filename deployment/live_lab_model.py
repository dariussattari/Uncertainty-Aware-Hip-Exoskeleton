"""The Lab Model (HipExoGPUCode TCN, ``current_best_TCN.pt``) on the live CAN stream, as its deployed pipeline feeds it.

Streaming version of ``data_processing/python/estimators.predict_lab`` (D09), which ``check_live_inputs.py`` compares
it against: per leg the raw 14 features of ``estimators.get_lab_rows`` (hip angle rad flexion-negative, motor speed ERPM -> rad/s
signed left +, right -, thigh accel / gyro as (-y, x, z), then the pelvis accel and gyro unchanged), the velocity column
low-passed causally at 10 Hz (2nd order, at 100 Hz, started at the first value), the fixed scaler, 100 -> 200 Hz linear,
and the two legs interleaved row by row (main.py's ``window_mode: interleaved``): at 200 Hz sample k the left window
ends on row 2k, the right on 2k + 1, 186 rows each. Output: extension-positive (Sci-Rob), negated here to flexion-
positive like our JMEs (``estimators.LAB_TO_FLEXION``).

It reads the pelvis IMU: without one (0x213-0x215 all zero) its output is meaningless, so ``pelvis_ok`` gates it.
On the device ``model`` is ``lab_engine.py``'s TensorRT engine (1.8 ms; PyTorch on the GPU ~8.8 ms); the lab's own
engine was built for TensorRT 10.7 and does not load under the runtime's 10.3.
"""
import importlib.util
from pathlib import Path

import numpy as np
import numpy.typing as npt
from scipy.signal import butter, lfilter, lfilter_zi
import torch

ERPM_TO_RAD_S = (1 / 32) * (np.pi / 180)                 # can_rx.py, estimators.ERPM_TO_RAD_S
LAB_SEQ = 186                                            # interleaved rows: 93 samples of each leg
N_FEATURES = 14
VELOCITY_SIGN = np.array([1.0, -1.0])                    # left, right (estimators.get_lab_rows)
LAB_TO_FLEXION = -1.0
MIN_PELVIS_G = 5.0                                       # m/s^2: a live pelvis accelerometer reads ~9.8


def load_lab_model(code: Path, weights: Path, device: str) -> torch.nn.Module:
    """The lab's TCNModel (its own models.py) with ``current_best_TCN.pt``, eval mode, on ``device``."""
    spec = importlib.util.spec_from_file_location('lab_models', code)
    lab_models = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lab_models)
    model = lab_models.TCNModel(N_FEATURES, 1, [186, 50, 50, 50, 50], 4, 0.2)               # export_onnx.py's values
    checkpoint = torch.load(weights, map_location = 'cpu', weights_only = False)
    model.load_state_dict(checkpoint.get('model_state_dict', checkpoint))
    return model.eval().to(device)


def build_lab_rows(angle_deg: npt.NDArray, speed_erpm: npt.NDArray, acc: npt.NDArray, gyr: npt.NDArray,
                   pelvis: npt.NDArray, angle_sign: float) -> npt.NDArray[np.float64]:
    """One 100 Hz sample -> (2, 14) raw rows, legs (left, right). angle (2,) deg, speed (2,) ERPM, acc / gyr (2, 3)
    m/s^2 / rad/s, pelvis (6,) accel then gyro, as the firmware sends them. The hip angle is made flexion-negative with
    ``angle_sign`` (``live_inputs.get_angle_sign``; the lab's unconditional negation is the 51-float case, -1). The
    ERPM sign flipped with the position on the 2026-11-19 actuators (VELOCITY_SIGN x speed tracks d(contract angle)/dt
    on both HIP014 and HIP389, corr +1.00), so VELOCITY_SIGN is unchanged."""
    rows = np.empty((2, N_FEATURES))
    rows[:, 0] = np.deg2rad(angle_sign * np.asarray(angle_deg, np.float64))
    rows[:, 1] = VELOCITY_SIGN * speed_erpm * ERPM_TO_RAD_S
    rows[:, 2:5] = np.column_stack([-acc[:, 1], acc[:, 0], acc[:, 2]])
    rows[:, 5:8] = np.column_stack([-gyr[:, 1], gyr[:, 0], gyr[:, 2]])
    rows[:, 8:] = pelvis
    return rows


def pelvis_ok(pelvis: npt.NDArray) -> bool:
    return bool(np.linalg.norm(pelvis[:3]) > MIN_PELVIS_G)


class LabStream:
    """Feeds the Lab Model one 100 Hz sample at a time; owns the velocity filter, the last scaled row and the
    interleaved row history. ``reset`` when the stream restarts."""

    def __init__(self, model: torch.nn.Module, mean: npt.NDArray, scale: npt.NDArray, device: str) -> None:
        if mean.shape != (N_FEATURES,) or scale.shape != (N_FEATURES,) or not (scale > 0).all():
            raise ValueError(f'scaler mean / scale must be ({N_FEATURES},) with positive scale')
        self.model, self.mean, self.scale, self.device = model, mean, scale, device
        self.b, self.a = butter(2, 10.0, fs = 100)
        self.reset()

    def reset(self) -> None:
        self.zi = None                                                              # (2, order), set by the first sample
        self.previous = None                                                        # (2, 14) last scaled row
        self.rows = np.zeros((4 * LAB_SEQ, N_FEATURES), np.float32)                 # interleaved, doubled ring
        self.head, self.count = 0, 0

    def push(self, raw: npt.NDArray) -> None:
        """(2, 14) raw rows of one 100 Hz sample."""
        raw = raw.copy()
        if self.zi is None:
            self.zi = lfilter_zi(self.b, self.a)[None] * raw[:, 1:2]               # (2, order): start at the first value
        for leg in range(2):
            raw[leg, 1:2], self.zi[leg] = lfilter(self.b, self.a, raw[leg, 1:2], zi = self.zi[leg])
        scaled = (raw - self.mean) / self.scale                                     # (2, 14)
        samples = [scaled] if self.previous is None else [0.5 * (self.previous + scaled), scaled]   # 200 Hz
        self.previous = scaled
        for sample in samples:
            for leg in range(2):                                                    # left row, then right row
                cap = 2 * LAB_SEQ
                self.rows[self.head] = self.rows[self.head + cap] = sample[leg]
                self.head = (self.head + 1) % cap
                self.count = min(self.count + 1, cap)

    def ready(self) -> bool:
        return self.count >= LAB_SEQ + 1

    @torch.inference_mode()
    def predict(self) -> npt.NDArray[np.float64]:
        """(2,) N m/kg flexion-positive at the newest sample: left window ends one row before the newest, right on it."""
        end = self.head + 2 * LAB_SEQ                                               # one past the newest row
        windows = np.stack([self.rows[end - LAB_SEQ - 1:end - 1], self.rows[end - LAB_SEQ:end]])   # (2, 186, 14)
        x = torch.from_numpy(windows.transpose(0, 2, 1).copy()).to(self.device)     # (2, 14, 186)
        y = LAB_TO_FLEXION * self.model(x)[:, 0].double().cpu().numpy()             # (2,)
        if not np.isfinite(y).all():
            raise FloatingPointError('Lab Model: non-finite moment')
        return y

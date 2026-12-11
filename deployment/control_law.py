"""The paper's hip control law (Molinaro, Scherpereel et al., Nature 2024, Methods "Real-time joint moment
estimation"), times the awareness layer's gain; pure functions, so the live runtime (firmware mode 2) and the offline
replay (``data_processing/python/deployed_replay.py``) run the same code.

Per 100 Hz tick and leg, in this order (each step applied once, here only):

1. bio = total x mass - measured actuator torque of the previous loop (N m): only when the JME's label is the TOTAL
   moment (``moment_label: total``) and the firmware sends measured torque; otherwise bio = JME x mass.
2. s = scale x gain x bio: the paper's 20% hip scale, and the awareness gain (``awareness.get_assistance``: 1 ID-safe,
   ramp OOD-safe, 0 OOD-dangerous). Gain before the filter, so ramp changes are smoothed.
3. delay by ``delay_ticks`` (the paper's 100 ms is the total delay; part of it is the network's 50 ms label lag).
4. one 2nd-order 10 Hz Butterworth (causal; ~25 ms).
5. clip to ``limits_nm`` (extension, flexion): asymmetric, as the firmware's own clamp is.
6. times the hard gate (fresh inputs, fresh decision, not OOD-dangerous, sign monitor ok, output on, firmware mode
   ok): after the clip, so a gate cuts at once.

Units: total N m/kg flexion-positive, torques N m flexion-positive (the firmware's torqueDesired convention; bench-
confirm, see ``live_config.json`` ``signs_verified``).

    .venv/bin/python deployment/control_law.py          # the self-check
"""
import numpy as np
import numpy.typing as npt
from scipy.signal import butter, lfilter

import awareness as aw

TICK_HZ = 100


def build_law(config: dict) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], int]:
    """``live_config.json`` -> the low-pass (b, a) at the tick rate and the delay in ticks."""
    b, a = butter(2, config['lowpass_hz'], fs = TICK_HZ)
    delay_ticks = int(config['delay_ticks'])
    if delay_ticks < 0:
        raise ValueError(f'delay_ticks must be >= 0, got {delay_ticks}')
    return b, a, delay_ticks


def build_state(b: npt.NDArray, a: npt.NDArray, delay_ticks: int) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Zero filter state (order, 2) and zero delay line (delay_ticks, 2): a fresh stream."""
    return np.zeros((max(len(a), len(b)) - 1, 2)), np.zeros((delay_ticks, 2))


def compute_command(total_nmkg: npt.NDArray, tau_meas_prev_nm: npt.NDArray, gain: npt.NDArray, hard_gate: npt.NDArray,
                    mass_kg: float, scale: float, delay_ticks: int, b: npt.NDArray, a: npt.NDArray,
                    zi: npt.NDArray, delay_state: npt.NDArray, limits_nm: tuple[float, float], subtract: bool
                    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64],
                               npt.NDArray[np.float64]]:
    """T ticks (T = 1 live) -> (command N m (T, 2), bio N m (T, 2), new zi, new delay_state). total (T, 2) N m/kg,
    tau_meas_prev (T, 2) N m, gain (T,) in [0, 1], hard_gate (T,) 0 / 1; zi (order, 2), delay_state (delay_ticks, 2);
    limits_nm (lowest extension < 0, highest flexion > 0) N m."""
    total = np.asarray(total_nmkg, np.float64)
    T = len(total)
    if total.shape != (T, 2) or np.shape(tau_meas_prev_nm) != (T, 2) or np.shape(gain) != (T,) or np.shape(hard_gate) != (T,):
        raise ValueError(f'shapes: total {total.shape}, tau {np.shape(tau_meas_prev_nm)}, gain {np.shape(gain)}, '
                         f'gate {np.shape(hard_gate)}; expected (T, 2), (T, 2), (T,), (T,)')
    lo, hi = limits_nm
    if not lo < 0.0 < hi:
        raise ValueError(f'limits_nm must be (extension < 0, flexion > 0) N m, got {limits_nm}')
    if np.shape(delay_state) != (delay_ticks, 2):
        raise ValueError(f'delay_state {np.shape(delay_state)} != ({delay_ticks}, 2)')
    if not (np.isfinite(total).all() and np.isfinite(gain).all() and (not subtract or np.isfinite(tau_meas_prev_nm).all())):
        raise FloatingPointError('non-finite JME, gain or measured torque into the control law')
    bio = total * mass_kg - (np.asarray(tau_meas_prev_nm, np.float64) if subtract else 0.0)   # (T, 2) N m
    scaled = scale * np.asarray(gain, np.float64)[:, None] * bio                               # (T, 2)
    line = np.concatenate([delay_state, scaled])                                                # (D + T, 2)
    delayed, new_delay = line[:T], line[T:]                                                     # (T, 2), (D, 2)
    filtered, new_zi = lfilter(b, a, delayed, axis = 0, zi = zi)                                # (T, 2)
    command = np.clip(filtered, lo, hi) * np.asarray(hard_gate, np.float64)[:, None]
    return command, bio, new_zi, new_delay


def check_control_law() -> None:
    """Streamed one tick at a time == batch; a step settles at scale x gain x mass x step after the delay; the gain
    ramp is monotone, 1 at u = 0 and 0 from the second cutoff."""
    rng = np.random.default_rng(0)
    config = {'lowpass_hz': 10.0, 'delay_ticks': 3}
    b, a, d = build_law(config)
    T = 400
    total, tau = rng.normal(0, 0.5, (T, 2)), rng.normal(0, 5, (T, 2))
    gain, gate = rng.uniform(0, 1, T), (rng.uniform(0, 1, T) > 0.2).astype(float)
    args = (70.0, 0.2, d, b, a)
    zi, ds = build_state(b, a, d)
    batch, bio, _, _ = compute_command(total, tau, gain, gate, *args, zi, ds, (-15.0, 15.0), True)
    streamed = []
    for k in range(T):
        out, _, zi, ds = compute_command(total[k:k + 1], tau[k:k + 1], gain[k:k + 1], gate[k:k + 1], *args, zi, ds, (-15.0, 15.0), True)
        streamed.append(out[0])
    np.testing.assert_allclose(np.array(streamed), batch, rtol = 0, atol = 1e-12)
    np.testing.assert_allclose(bio, 70.0 * total - tau, rtol = 0, atol = 1e-12)
    step = np.zeros((T, 2))
    step[10:] = 0.1                                                                             # N m/kg
    zi, ds = build_state(b, a, d)
    cmd, _, _, _ = compute_command(step, np.zeros((T, 2)), np.full(T, 0.5), np.ones(T), *args, zi, ds, (-15.0, 15.0), False)
    np.testing.assert_allclose(cmd[10 + d - 1], 0.0, atol = 1e-15)                             # nothing before the delay
    assert abs(cmd[10 + d]).max() > 0
    np.testing.assert_allclose(cmd[-1], 0.2 * 0.5 * 70.0 * 0.1, rtol = 1e-9)                    # unity DC gain
    zi, ds = build_state(b, a, d)
    for sign in (1.0, -1.0):                                                                    # asymmetric clip, each side
        zi, ds = build_state(b, a, d)
        clipped, _, _, _ = compute_command(sign * step * 100, np.zeros((T, 2)), np.ones(T), np.ones(T), *args, zi, ds,
                                           (-48.0, 27.0), False)
        np.testing.assert_allclose(clipped[-1], 27.0 if sign > 0 else -48.0)
        assert clipped.max() <= 27.0 and clipped.min() >= -48.0
    u = np.linspace(0, 1, 101)
    g = aw.get_assistance(u, (0.3, 0.7), 0.3)
    assert g[0] == 1.0 and (np.diff(g) <= 0).all() and (g[u >= 0.7] == 0).all(), g
    print(f'control_law: streamed == batch (1e-12), step settles at scale x gain x mass x step after {d} ticks, '
          'clip holds, gain ramp monotone: OK')


if __name__ == '__main__':
    check_control_law()

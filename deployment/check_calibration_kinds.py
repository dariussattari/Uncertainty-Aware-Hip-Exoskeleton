"""D12 runtime check: calibration kinds and Calibrate results through live_runtime.on_tick on HIP006 (CPU, ~1 min).

    .venv/bin/python -I deployment/check_calibration_kinds.py
"""
from pathlib import Path
import queue
import sys
import tempfile

import numpy as np
from scipy.signal import butter

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'data_processing' / 'python'))
sys.path.insert(0, str(REPO / 'deployment'))
import deployed_replay as dr  # noqa: E402
import exo_log  # noqa: E402
import live_inputs as li  # noqa: E402
import live_runtime as lr  # noqa: E402
import nature_frame as nf  # noqa: E402

config = dr.build_replay_config(li.CONFIG, 1, None)
names = [j['name'] for j in config['jmes']]
keep = ['scirob_hip_thigh', 'scirob_hip_thigh_pelvis']
config['jmes'] = [config['jmes'][names.index(k)] for k in keep]
records, _ = exo_log.read_log(REPO / 'data/offline_from_jae/HIP006.csv')
raw = nf.get_raw(records)
samples, _ = dr.get_samples(raw, 1)
sign = li.get_angle_sign(records.dtype.names, config)
runtime = dr.CpuAwareness(config['awareness_seed'])
jmes = [dr.load_jme_cpu(e) for e in config['jmes']]
b, a = butter(2, config['lowpass_hz'], fs = lr.TICK_HZ)
control = lr.Control(config, jmes, li.build_nature_frames(REPO / config['nature_frames']),
                     Path(tempfile.mkdtemp()) / 'cal.json', queue.Queue(maxsize = 1), None,
                     li.RingBuffer(max(li.AWARENESS_WINDOW + 1, max(j.window for j in jmes))), b, a, lr.NOT_CALIBRATED,
                     device = 'cpu', cutoffs = tuple(runtime.bundle.cutoffs), motor_ids = '1,2' if sign == 1 else '0,1',
                     fixed = li.load_calibration(REPO / config['fixed_thigh_transform']))
lr.reset_outputs(control)
clock = lr.SimClock()
shared = lr.Shared(jme = 0, now = clock)
tick = [0]


def run(t0: float, seconds: float) -> list[dict]:
    rows = []
    for k in range(int(t0 * 100), int((t0 + seconds) * 100)):
        tick[0] += 1
        clock.t_s = tick[0] / 100
        lr.on_tick(control, samples[k], shared, None)
        if not control.windows.empty():
            lr.step_awareness(runtime, control.windows.get_nowait(), shared)
        rows.append(lr.build_trace_row(tick[0], control, samples[k]))
    return rows


def press(header: int, value: float = 0.0) -> None:
    lr.handle_command(lr.bp.pack_command(header, [value]), parser, shared, len(jmes))


parser = lr.bp.CommandParser()
target = np.array(config['nature_standing_deg'])
press(lr.bp.SET_OUTPUT, 1.0)
rows = run(100, 12)                                                   # walking on the power-on zero
assert control.calib_kind == 1 and control.calib_result == 0, (control.calib_kind, control.calib_result)
np.testing.assert_allclose(li.get_angle_zero(control.calibration), -target)
gain = np.array([r['gain'] for r in rows])
print(f'power-on: state {lr.bp.STATES[control.state]}, sign monitor {control.sign_check}, gain > 0 on {np.mean(gain > 0):.0%} '
      f'of 12 s, |cmd| max {np.nanmax(np.abs([r["cmd_l"] for r in rows])):.3f} N m/kg')
assert control.sign_check == 'ok' and (gain > 0).any()

press(lr.bp.CALIBRATE)
run(112, 6.5)                                                         # Calibrate while walking: refused, power-on stays
assert control.calib_result == li.CALIB_MOVED and control.calib_kind == 1 and control.state == lr.ERROR, (
    control.calib_result, control.calib_kind, control.state)
print('walking Calibrate:', li.CALIB_RESULTS[control.calib_result])
after = np.array([[r['jme_raw_l'], r['jme_raw_r']] for r in run(118.5, 6)])        # (600, 2) after the refusal
lr.restart_stream(control)
fresh = np.array([[r['jme_raw_l'], r['jme_raw_r']] for r in run(118.5, 6)])        # the same span, a fresh stream
np.testing.assert_allclose(after[300:], fresh[300:], atol = 1e-5, err_msg = 'a refused Calibrate changed the JME')

press(lr.bp.CALIBRATE)
run(399, 6.5)                                                         # still bout 398-410 s
assert control.calib_result == li.CALIB_OK and control.calib_kind == 2, (control.calib_result, control.calib_kind)
standing = np.asarray(control.standing.standing_deg)
np.testing.assert_allclose(li.get_angle_zero(control.calibration), standing - target)
np.testing.assert_array_equal(control.calibration.rotations, control.fixed.rotations)
assert not np.allclose(control.standing.rotations, control.fixed.rotations)             # the per-person ones are saved
print(f'standing Calibrate: standing {np.round(standing, 2)} deg -> reads {target}; kind {li.CALIB_KINDS[control.calib_kind]}')

press(lr.bp.SELECT_JME, 1.0)                                          # pelvis model: the per-person rotations
run(100, 0.1)
assert control.calib_kind == 3
np.testing.assert_array_equal(control.calibration.rotations, control.standing.rotations)
press(lr.bp.RESET)
run(100, 0.1)                                                         # no Calibrate result: pelvis model has nothing
assert control.calib_kind == 0 and control.converter is None and control.state == lr.NOT_CALIBRATED
press(lr.bp.SET_OUTPUT, 1.0)
run(100, 0.1)
assert not shared.output_on, 'output on without a calibration'
press(lr.bp.SELECT_JME, 0.0)
run(100, 0.1)
assert control.calib_kind == 1 and control.state == lr.READY

bad = [lr.LiveSample(s.angle, s.speed, np.zeros((2, 3)), s.gyr, s.pelvis) for s in samples[39900:40600]]   # dead IMUs
samples[39900:40600] = bad
press(lr.bp.CALIBRATE)
run(399, 6.5)
assert control.calib_result == li.CALIB_IMU_GRAVITY and control.calib_kind == 2, (control.calib_result, control.calib_kind)
press(lr.bp.SELECT_JME, 1.0)
run(100, 0.1)
assert control.calib_kind == 0
print('IMU failure:', li.CALIB_RESULTS[control.calib_result], '-> non-pelvis Standing, pelvis blocked')

# awareness gain switch, mode 1: on -> every nonzero gain is get_assistance(u); off -> 0 or 1; a switch turns the output off
press(lr.bp.SELECT_JME, 0.0)
press(lr.bp.SET_OUTPUT, 1.0)
u_seen = np.array([r['u'] for r in run(100, 12) if np.isfinite(r['u'])])
lr.restart_stream(control)
control.cutoffs = (u_seen.min() - 1e-6, 2 * u_seen.max() - u_seen.min())      # this walk's u inside the ramp band
gains = {}
for apply in (True, False):
    press(lr.bp.SELECT_JME, 0.0)
    press(lr.bp.SET_OUTPUT, 1.0)
    press(lr.bp.SET_AWARENESS, float(apply))
    assert not shared.output_on, 'SET_AWARENESS left the output on'
    press(lr.bp.SET_OUTPUT, 1.0)
    rows = [r for r in run(100, 12) if r['gain'] > 0]
    assert rows and all(r['apply_u'] == float(apply) for r in rows), (apply, len(rows))
    ramp = lr.aw.get_assistance(np.array([r['u'] for r in rows]), control.cutoffs, config['jme_floor'])
    gains[apply] = np.array([r['gain'] for r in rows])
    np.testing.assert_allclose(gains[apply], ramp if apply else 1.0)
    lr.restart_stream(control)
assert (gains[True] < 1).any(), 'the ramp was never below 1: the check did not exercise it'
print(f'awareness gain, mode 1: applied -> gain = ramp(u), {gains[True].min():.2f}..{gains[True].max():.2f} '
      f'({np.mean(gains[True] < 1):.0%} of output ticks below 1); not applied -> 1')

# weight box: SET_MASS sets the mass the mode-2 law multiplies by and turns the output off; out of range is ignored
press(lr.bp.SET_OUTPUT, 1.0)
press(lr.bp.SET_MASS, 80.0)
assert not shared.output_on, 'SET_MASS left the output on'
row = run(100, 0.1)[-1]
assert control.config['body_mass_kg'] == 80.0 and row['mass_kg'] == 80.0, (control.config['body_mass_kg'], row['mass_kg'])
press(lr.bp.SET_MASS, 5.0)
assert run(100, 0.1)[-1]['mass_kg'] == 80.0, 'a mass outside MASS_RANGE_KG was applied'
print('weight: SET_MASS 80 kg applied, output off; 5 kg ignored')
print('check_kinds: OK')

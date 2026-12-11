"""On the Jetson: a recorded walk through the live runtime's own tick (``live_runtime.run_recorded``), with the real
engines and the awareness runtime stepped on every window; fails unless the trace (raw JME, u, gain, command) matches
the laptop's ``deployed_replay`` reference (``export_live_replay.py``) of the same tick in PyTorch, and reports the tick
time.

    ~/venvs/hipexo/bin/python deployment/check_live_replay.py data/replay/live/HIP389.npz

The recording's own stand-only calibration is used, so the engines and the device are under test, not the inputs.
"""
import json
from pathlib import Path
import queue
import sys

import numpy as np
from scipy.signal import butter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import awareness_runtime as ar  # noqa: E402
import live_inputs as li  # noqa: E402
import live_runtime as lr  # noqa: E402

REPO = lr.REPO
TOL_NM_KG = 2e-3                                         # TensorRT fp32 vs PyTorch (engines checked to 5e-5) plus filter
TOL_U = 0.02
MAX_GAIN_MISMATCH = 0.01                                 # ticks whose gain differs (u near a cutoff)


def main() -> None:
    data = np.load(Path(sys.argv[1]))
    config = lr.load_config(REPO / 'deployment' / 'live_config.json')
    if int(data['firmware_mode']) != config['firmware_mode']:
        raise ValueError(f'reference made in firmware mode {data["firmware_mode"]}, config is {config["firmware_mode"]}')
    names, fields = [str(n) for n in data['names']], [str(f) for f in data['fields']]
    entries = {j['name']: j for j in config['jmes']}
    runtime = ar.load_runtime(REPO, config['awareness_seed'])
    calibration = li.Calibration(**json.loads(str(data['calibration'])))
    samples = [lr.LiveSample(data['angle'][k], data['speed'][k], data['acc'][k], data['gyr'][k], data['pelvis'][k])
               for k in range(len(data['angle']))]
    b, a = butter(2, config['lowpass_hz'], fs = lr.TICK_HZ)
    bad = {}
    for m, name in enumerate(names):
        jme = lr.load_jme(name, REPO / entries[name]['run'], entries[name]['moment_label'])
        clock = lr.SimClock()
        shared = lr.Shared(jme = 0, output_on = True, now = clock)
        windows: queue.Queue = queue.Queue(maxsize = 1)
        control = lr.Control(config, [jme], li.build_nature_frames(REPO / config['nature_frames']), Path('/dev/null'),
                             windows, li.LiveConverter(calibration), li.RingBuffer(max(li.AWARENESS_WINDOW + 1, jme.window)),
                             b, a, lr.READY, calibration = calibration, cutoffs = tuple(runtime.bundle.cutoffs))
        lr.reset_outputs(control)
        runtime.reset()
        rows, times_ms = lr.run_recorded(control, shared, clock, runtime, samples, [None] * len(samples))
        got = np.array([[r[f] for f in fields] for r in rows])                       # (T, F)
        want = data['refs'][m]
        col = {f: i for i, f in enumerate(fields)}
        both = np.isfinite(got[:, col['jme_raw_l']]) & np.isfinite(want[:, col['jme_raw_l']])
        d_jme = np.abs(got[both][:, [col['jme_raw_l'], col['jme_raw_r']]] - want[both][:, [col['jme_raw_l'], col['jme_raw_r']]]).max()
        u_ok = np.isfinite(got[:, col['u']]) & np.isfinite(want[:, col['u']])
        d_u = np.abs(got[u_ok, col['u']] - want[u_ok, col['u']]).max(initial = 0.0)
        same_gain = got[:, col['gain']] == want[:, col['gain']]
        d_cmd = np.abs(got[same_gain][:, [col['cmd_l'], col['cmd_r']]] - want[same_gain][:, [col['cmd_l'], col['cmd_r']]]).max()
        t = np.array(times_ms)
        print(f'{name}: |jme_raw| {d_jme:.1e} N m/kg on {both.sum()} ticks, |u| {d_u:.3f} on {u_ok.sum()}, gain differs on '
              f'{np.mean(~same_gain):.2%} of ticks, |cmd| {d_cmd:.1e} where it agrees; tick median {np.median(t):.2f} ms, '
              f'p99 {np.percentile(t, 99):.2f}, max {t.max():.2f}', flush = True)
        if not (d_jme <= TOL_NM_KG and d_u <= TOL_U and np.mean(~same_gain) <= MAX_GAIN_MISMATCH and d_cmd <= TOL_NM_KG):
            bad[name] = (float(d_jme), float(d_u), float(np.mean(~same_gain)), float(d_cmd))
    if bad:
        raise AssertionError(f'live trace differs from the deployed_replay reference: {bad}')
    print('check_live_replay: every JME trace (raw JME, u, gain, command) matches the laptop reference')


if __name__ == '__main__':
    main()

"""On the Jetson: a recorded walk through the live runtime's own tick (``live_runtime.on_tick``), with the real engines,
the Lab Model on the GPU and the awareness runtime stepped on every window; fails unless every model's output and u
match the laptop's offline references (``export_live_replay.py``), and reports the tick time.

    ~/venvs/hipexo/bin/python deployment/check_live_replay.py data/replay/live/HIP014.npz

The recording's own calibration rotations are used (the offline ones), so only the streaming is under test.
"""
from pathlib import Path
import queue
import sys
import time

import numpy as np
from scipy.signal import butter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import awareness_runtime as ar  # noqa: E402
import live_inputs as li  # noqa: E402
import live_runtime as lr  # noqa: E402

REPO = lr.REPO
TOL_NM_KG = 2e-3                                         # TensorRT fp32 vs PyTorch (engines checked to 5e-5) plus filter
TOL_U = 0.02


def main() -> None:
    data = np.load(Path(sys.argv[1]))
    config = lr.load_config(REPO / 'deployment' / 'live_config.json')
    jmes, lab = [], None
    for entry in config['jmes']:
        jme, lab = lr.load_lab(entry, 'cuda') if entry.get('kind') == 'lab' else (lr.load_jme(entry['name'], REPO / entry['run']), lab)
        jmes.append(jme)
    runtime = ar.load_runtime(REPO, config['awareness_seed'])
    calibration = li.Calibration(data['rotations'].tolist(), [], [], 'offline')
    ticks, names = data['ticks'], [str(n) for n in data['names']]
    b, a = butter(2, config['lowpass_hz'], fs = lr.TICK_HZ)
    last = int(ticks[-1]) + 1
    worst = {}
    for m, name in enumerate(names):
        shared = lr.Shared(jme = [j.name for j in jmes].index(name), output_on = True)
        windows: queue.Queue = queue.Queue(maxsize = 1)
        control = lr.Control(config, jmes, np.eye(3)[None].repeat(2, 0), Path('/dev/null'), windows,
                             li.LiveConverter(calibration), li.RingBuffer(li.AWARENESS_WINDOW + 1), b, a, lr.READY, lab = lab)
        if lab is not None:
            lab.reset()
        raw, times, u = [], [], {}
        for k in range(last):
            sample = lr.LiveSample(data['angle'][k], data['speed'][k], data['acc'][k], data['gyr'][k], data['pelvis'][k])
            start = time.perf_counter()
            lr.on_tick(control, sample, shared)
            times.append(time.perf_counter() - start)
            raw.append(control.raw.copy())
            if m == 0 and not windows.empty():                                      # awareness once, synchronously
                item = windows.get_nowait()
                if item is None:
                    runtime.reset()
                else:
                    signals, features = li.build_awareness_inputs(item[0])
                    if np.isfinite(features).all():
                        u[item[1]] = runtime.step(signals, features, item[1]).u
        got = np.array(raw)[ticks]                                                  # (T, 2) filtered, from the stream
        want = data['refs'][m]                                                      # (T, 2) filtered from the walk start
        settle = 50                                                                 # the reference filter starts at 0 on
        diff = np.abs(got[settle:] - want[settle:]).max()                          # the walk; ours runs from the start
        worst[name] = diff
        times_ms = 1e3 * np.array(times[-len(ticks):])
        print(f'{name}: max |live - offline| {diff:.1e} N m/kg over {len(ticks) - settle} ticks; tick median '
              f'{np.median(times_ms):.2f} ms, p99 {np.percentile(times_ms, 99):.2f}, max {times_ms.max():.2f}', flush = True)
        if m == 0:
            offline_u = dict(zip(data['aw_ends'].tolist(), data['aw_u'].tolist()))
            ends = [e for e, v in offline_u.items() if np.isfinite(v) and e in u]
            du = max((abs(u[e] - offline_u[e]) for e in ends), default = 0.0)
            print(f'awareness: {len(ends)} windows with u offline and live, max |u live - offline| {du:.3f}')
            if du > TOL_U or (np.isfinite(data['aw_u']).any() and not ends):
                raise AssertionError(f'awareness u differs from awareness_replay: {len(ends)} windows, max {du:.3f} > {TOL_U}')
    bad = {k: v for k, v in worst.items() if not v <= TOL_NM_KG}
    if bad:
        raise AssertionError(f'live outputs differ from the offline references: {bad}')
    print('check_live_replay: all models and u match the offline references')


if __name__ == '__main__':
    main()

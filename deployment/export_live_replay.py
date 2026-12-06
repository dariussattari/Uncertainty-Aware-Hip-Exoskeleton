"""Laptop side of ``check_live_replay.py``: one lab-exo recording's 100 Hz inputs, its offline calibration, and the
offline reference outputs (every live model on our side's offline path, and the awareness layer's u) for the Jetson.

    .venv/bin/python deployment/export_live_replay.py [recording.bin]      # -> data/replay/live/<stem>.npz

References: ``estimators.predict_run`` (our JMEs, PyTorch, the config's runs) and ``estimators.predict_lab`` (the Lab
Model), both 10 Hz low-passed per tick as the runtime does, and ``awareness_replay``'s seed (the config's) on the
recording, all over the calibration walk.
"""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.signal import butter, lfilter

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'deployment'))
sys.path.insert(0, str(REPO / 'data_processing' / 'python'))
import live_inputs as li  # noqa: E402
import nature_frame as nf  # noqa: E402
import exo_log  # noqa: E402
import estimators as es  # noqa: E402
import awareness_replay as ar  # noqa: E402

DEFAULT = REPO / 'data' / 'exo_walk' / '2026-11-05_pelvis' / 'raw' / 'HIP014.bin'
OUT = REPO / 'data' / 'replay' / 'live'


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    config = json.loads((REPO / 'deployment' / 'live_config.json').read_text())
    records, n_dropped = exo_log.read_sd_log(path)
    t_s, f, _ = exo_log.get_uniform(records)
    side = lambda key: np.column_stack([f[f'{s}_{key}'] for s in li.SIDES])                  # noqa: E731  (n, 2)
    angle = side('motor_pos')
    angle_fw = -nf.get_angle_sign(records) * angle                # as the current (51-float) firmware sends it
    pelvis = exo_log.has_pelvis(records)
    windows = exo_log.get_calibration_windows(exo_log.get_bouts(t_s, angle))
    offline = nf.calibrate(records, list(windows['stand']), list(windows['walk']), path.stem, n_dropped)
    span = (offline.t_s >= windows['walk'][0]) & (offline.t_s < windows['walk'][1])         # (N,) 200 Hz
    ticks = np.flatnonzero(span[0::2])                                                      # 100 Hz ticks in the walk
    b, a = butter(2, config['lowpass_hz'], fs = 100)

    refs = {}
    for entry in [e for e in config['jmes'] if pelvis or e.get('kind') != 'lab']:      # the Lab Model needs the pelvis
        if entry.get('kind') == 'lab':
            pred = es.predict_lab(t_s, f, next(e for e in es.ESTIMATORS if e.lab), span)[0]   # (N, 2)
        else:
            run = REPO / entry['run']
            pred = es.predict_run(offline.x, list(nf.CHANNELS), run, span)                   # (N, 2)
        per_tick = pred[2 * ticks]                                                           # (T, 2)
        refs[entry['name']] = lfilter(b, a, per_tick, axis = 0)                              # filter starts at 0
    signals_ok = ar.predict_awareness(offline, span)
    seed = ar.SEEDS.index(config['awareness_seed'])
    OUT.mkdir(parents = True, exist_ok = True)
    out = OUT / f'{path.stem}.npz'
    np.savez(out, angle = angle_fw, speed = side('motor_speed'),
             acc = np.stack([np.column_stack([f[f'{s}_imu_acc_{a}'] for a in 'xyz']) for s in li.SIDES], axis = 1),
             gyr = np.stack([np.column_stack([f[f'{s}_imu_gyro_{a}'] for a in 'xyz']) for s in li.SIDES], axis = 1),
             pelvis = (np.column_stack([f[f'pelvis_{k}_{a}'] for k in ('acc', 'gyro') for a in 'xyz']) if pelvis
                       else np.zeros((len(t_s), 6))),
             rotations = np.stack([offline.calibration['thigh_rotations'][s] for s in li.SIDES]),
             ticks = ticks, names = np.array(list(refs)), refs = np.stack(list(refs.values())),     # (M, T, 2)
             aw_ends = signals_ok['ends'], aw_u = signals_ok['u'][seed])
    print(f'{out.relative_to(REPO)}: {len(t_s):,} samples, {len(ticks)} walking ticks, models {list(refs)}, '
          f'{np.isfinite(signals_ok["u"][seed]).sum()} awareness windows')


if __name__ == '__main__':
    main()

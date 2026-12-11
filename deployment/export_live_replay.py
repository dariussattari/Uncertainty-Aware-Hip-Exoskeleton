"""Laptop side of ``check_live_replay.py``: one lab-exo recording's 100 Hz inputs exactly as the firmware sends them
(raw motor Position, firmware sign), its stand-only calibration, and the reference trace of every configured JME from
``deployed_replay`` (the same ``live_runtime.on_tick``, PyTorch on the CPU) for the Jetson to reproduce with TensorRT.

    .venv/bin/python deployment/export_live_replay.py --path data/exo_walk/8DEC/HIP389.BIN --stand 203.1 205.7
    # -> data/replay/live/<stem>.npz

The Lab Model and the pelvis JMEs (without a pelvis IMU in the recording) are left out: the deployed replay runs our
JMEs on the Nature-frame inputs only.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'deployment'))
sys.path.insert(0, str(REPO / 'data_processing' / 'python'))
import deployed_replay as dr  # noqa: E402  (stubs the Jetson-only imports first)
import exo_log  # noqa: E402
import live_inputs as li  # noqa: E402
import nature_frame as nf  # noqa: E402

OUT = REPO / 'data' / 'replay' / 'live'
COMPARED = ('jme_raw_l', 'jme_raw_r', 'u', 'gain', 'cmd_l', 'cmd_r', 'decision_end')


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--path', type = Path, required = True)
    parser.add_argument('--stand', type = float, nargs = 2, metavar = ('A', 'B'), help = 'still bout (default: detected)')
    args = parser.parse_args()
    config = dr.build_replay_config(li.CONFIG, None, None)
    records, _ = exo_log.read_log(args.path)
    raw = nf.get_raw(records)
    stand = list(args.stand or exo_log.get_calibration_windows(exo_log.get_bouts(raw['t_s'], raw['angle_fw']))['stand'])
    calibration = nf.build_calibration(records, stand, args.path.stem, config)
    names = [j['name'] for j in config['jmes'] if j.get('kind') != 'lab' and (raw['pelvis'] is not None or j.get('group') != 'pelvis')]
    refs = np.stack([dr.replay(records, stand, args.path.stem, config, name)[list(COMPARED)].to_numpy() for name in names])
    samples, _ = dr.get_samples(raw, 1)
    OUT.mkdir(parents = True, exist_ok = True)
    out = OUT / f'{args.path.stem}.npz'
    np.savez(out, angle = raw['angle_fw'], speed = raw['speed'], acc = raw['acc'], gyr = raw['gyr'],
             pelvis = np.stack([s.pelvis for s in samples]), calibration = json.dumps(asdict(calibration)),
             names = np.array(names), fields = np.array(COMPARED), refs = refs,                # (M, T, len(COMPARED))
             firmware_mode = config['firmware_mode'])
    print(f'{out.relative_to(REPO)}: {len(raw["t_s"]):,} samples, models {names}, mode {config["firmware_mode"]}')


if __name__ == '__main__':
    main()

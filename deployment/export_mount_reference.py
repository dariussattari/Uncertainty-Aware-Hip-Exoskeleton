"""Save the exo's IMU mount reference for the stand-only calibration (``live_inputs.build_standing_calibration``).

Standing still shows each IMU's tilt but not its rotation about vertical; that follows the hardware (IMUs fixed to the
thigh cuffs and the belt), so it is taken once from a walking calibration of the same exo: the offline
``nature_frame.calibrate`` of one recording (thighs and, if logged, the pelvis). Redo it when an IMU is remounted.

    .venv/bin/python deployment/export_mount_reference.py [recording.bin]   # -> deployment/artifacts/imu_mount_reference.json
"""
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / 'deployment'), str(REPO / 'data_processing' / 'python')]
import exo_log  # noqa: E402
import live_inputs as li  # noqa: E402
import nature_frame as nf  # noqa: E402

DEFAULT = REPO / 'data' / 'exo_walk' / '2026-11-05_pelvis' / 'raw' / 'HIP014.bin'
OUT = REPO / 'deployment' / 'artifacts' / 'imu_mount_reference.json'


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    records, n_dropped = exo_log.read_sd_log(path)
    t_s, f, _ = exo_log.get_uniform(records)
    angle = np.column_stack([f[f'{s}_motor_pos'] for s in li.SIDES])                         # (n, 2)
    windows = exo_log.get_calibration_windows(exo_log.get_bouts(t_s, angle))
    offline = nf.calibrate(records, list(windows['stand']), list(windows['walk']), path.stem, n_dropped)
    cal = offline.calibration
    pelvis = cal.get('pelvis_rotation')
    notes = [f'mount reference: offline walking calibration of {path.stem}, same exo']
    notes += [f'pelvis mediolateral corr {cal["pelvis_ml_corr"]:.2f}'] if pelvis is not None else ['no pelvis IMU logged']
    mount = li.Calibration(np.stack([cal['thigh_rotations'][s] for s in li.SIDES]).tolist(), [0.0, 0.0], notes,
                           f'mount-{path.stem}', pelvis)
    li.save_calibration(mount, OUT)
    li.load_calibration(OUT)                                                       # fails unless (2, 3, 3) rotations
    print(f'{OUT.relative_to(REPO)}: {notes}')


if __name__ == '__main__':
    main()

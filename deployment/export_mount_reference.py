"""Save the exo's IMU mount reference for the stand-only calibration (``live_inputs.build_standing_calibration``).

Standing still shows each IMU's tilt but not its rotation about vertical; that follows the hardware (IMUs fixed to the
thigh cuffs and the belt), so it is taken once from a walking solve on the same exo
(``nature_frame.solve_mount_reference``, thighs and, if logged, the pelvis). This is a property of the hardware, not a
per-wearer calibration. Redo it when an IMU is remounted.

    .venv/bin/python deployment/export_mount_reference.py [recording.bin [out.json]]   # default out: deployment/artifacts/imu_mount_reference.json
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
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
    mount = nf.solve_mount_reference(records, list(windows['stand']), list(windows['walk']), path.stem)
    li.save_calibration(mount, out)
    li.load_calibration(out)                                                       # fails unless (2, 3, 3) rotations
    print(f'{out}: {mount.warnings} ({n_dropped} unframed records dropped)')


if __name__ == '__main__':
    main()

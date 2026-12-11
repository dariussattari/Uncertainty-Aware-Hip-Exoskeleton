"""Save the average Nature thigh- and pelvis-IMU frames for the device (``live_inputs.build_nature_frames``).

``scirob_replay.get_nature_frames`` needs the Nature training data, which the Jetson does not have. Run on the laptop:

    .venv/bin/python deployment/export_nature_frames.py      # -> deployment/artifacts/nature_thigh_frames.npz
"""
import subprocess
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'deployment'))
import scirob_replay as sr  # noqa: E402
import live_inputs as li  # noqa: E402
sys.path.insert(0, str(REPO / 'ml' / 'nature' / 'estimator'))
import jme_data as jd  # noqa: E402

OUT = REPO / 'deployment' / 'artifacts' / 'nature_thigh_frames.npz'


def main() -> None:
    frames = sr.get_nature_frames()
    sha = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd = REPO, capture_output = True, text = True).stdout.strip()
    pelvis, _ = jd.get_nature_pelvis_frame()                       # (3, 3) rows up, mediolateral, anterior
    np.savez(OUT, **{s: frames[s] for s in li.SIDES}, pelvis = pelvis, git_sha = sha)
    li.build_nature_frames(OUT)                                    # fails unless two orthonormal 3 x 3 frames
    print(f'{OUT.relative_to(REPO)}: frames {list(frames)}, git {sha}')


if __name__ == '__main__':
    main()

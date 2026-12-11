"""Save the Lab Model's deployed fixed scaler as plain arrays for the device (no scikit-learn there).

    .venv/bin/python deployment/export_lab_scaler.py     # -> deployment/artifacts/lab_model/fixed_scaler.npz
"""
from pathlib import Path
import pickle

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO.parent / 'HipExoGPUCode' / 'online_deployed' / 'model' / 'fixed_scaler.pkl'   # estimators.load_lab_model
OUT = REPO / 'deployment' / 'artifacts' / 'lab_model' / 'fixed_scaler.npz'


def main() -> None:
    with open(SOURCE, 'rb') as fh:
        scaler = pickle.load(fh)
    mean, scale = scaler.mean_.astype(np.float64), scaler.scale_.astype(np.float64)
    if mean.shape != (14,) or scale.shape != (14,) or not (scale > 0).all():
        raise ValueError(f'{SOURCE}: expected 14 features with positive scale, got {mean.shape}, {scale.shape}')
    np.savez(OUT, mean = mean, scale = scale, source = str(SOURCE.relative_to(REPO.parent)))
    print(f'{OUT.relative_to(REPO)}: mean {np.round(mean, 3)}, scale {np.round(scale, 3)}')


if __name__ == '__main__':
    main()

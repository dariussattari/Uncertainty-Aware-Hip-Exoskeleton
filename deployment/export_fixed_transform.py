"""Save the fixed thigh IMU -> Nature transform (D12) the live runtime uses for every model without a pelvis IMU.

Per leg, "up" = the mean gravity direction over the upright still bouts of every recording in ``data/model_output``
(equal weight per recording; ``analyze_d12_loo.get_upright_ups``), heading from the mount reference, as the per-person
calibration takes it. Redo it when an IMU is remounted on its cuff.

    .venv/bin/python -I deployment/export_fixed_transform.py      # -> deployment/artifacts/fixed_thigh_transform.json
"""
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'deployment'))
import analyze_d12_loo as d12  # noqa: E402
import live_inputs as li  # noqa: E402


def main() -> None:
    config = li.read_config()
    mount = li.load_calibration(REPO / config['mount_reference'])
    nature = li.build_nature_frames(REPO / config['nature_frames'])
    mount_frames = nature @ np.asarray(mount.rotations)                                   # (2, 3, 3)
    stems = sorted(d.name for d in (REPO / 'data' / 'model_output').iterdir()
                   if not d.name.endswith('_zeroed') and (d / f'{d.name}_outputs.npz').exists())
    pool = {s: d12.get_upright_ups(s, config, mount_frames) for s in stems}
    ups = np.stack(list(pool.values()))                                                   # (R, 2, 3), NaN: leg unused
    up = np.nanmean(ups, axis = 0)
    up = up / np.linalg.norm(up, axis = 1, keepdims = True)                               # (2, 3)
    used = [[s for s, u in pool.items() if np.isfinite(u[leg, 0])] for leg in range(2)]
    spread = [np.degrees(np.arccos(np.clip(ups[np.isfinite(ups[:, leg, 0]), leg] @ up[leg], -1, 1))) for leg in range(2)]
    rotations = d12.build_fixed_rotations(up, mount_frames, nature)                       # (2, 3, 3)
    np.testing.assert_allclose(rotations @ rotations.transpose(0, 2, 1), np.broadcast_to(np.eye(3), (2, 3, 3)), atol = 1e-9)
    warnings = [f'fixed thigh transform (D12): up pooled over upright still bouts; heading from mount {mount.created}',
                *(f'{s}: {len(used[i])} recordings ({" ".join(used[i])}); up within {spread[i].max():.1f} deg of the pool'
                  for i, s in enumerate(li.SIDES))]
    out = REPO / config['fixed_thigh_transform']
    li.save_calibration(li.Calibration(rotations.tolist(), [0.0, 0.0], warnings, f'fixed-d12-{len(stems)}-recordings'), out)
    print('\n'.join(warnings), f'\n-> {out}')


if __name__ == '__main__':
    main()

"""D11: is the deployed awareness layer robust to the IMU fit and hip-angle errors the lab exo brings, or does it need
a B1-style perturbed retrain?

    python deployment/analyze_d11.py

1. **Sensitivity** (``d11_sensitivity.csv``): the 1,024 labelled Nature validation windows of
   ``artifacts/awareness_check.npz`` (D07), each perturbed as the lab exo could see it, through the deployed layer
   (LSTM-VAE + TCN-VAE + E42 trees, 3 seeds), scored per window without the 0.5 s median. Perturbations: B1's thigh-IMU
   fit (``imu_fit``: rotation up to 15 deg about a random axis, lever arm +-0.10 m along / +-0.05 m across, per window
   and per thigh), the 100 -> 200 Hz linear upsampling of ``nature_frame.upsample``, and hip-angle offsets (random per
   window and leg, or one constant on both legs). The 7 rhythm features are held at their unperturbed values.
2. **Lab recordings** (``d11_lab_regimes.csv``): the regime shares ``plot_model_output.py --models awareness`` wrote
   for each lab-exo recording (``data/model_output/<stem>/<stem>_outputs.npz``, smoothed, as deployed), angle as
   recorded and zeroed.
3. **Nature standing angle**: the hip angle in still rest windows of the training people, the level ``--zero-angle``
   assumes is ~0.
"""
from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'ml' / 'nature' / 'estimator'))
import awareness as aw  # noqa: E402
from encoder_model import StandardizedEncoder, load_encoder  # noqa: E402
import imu_fit  # noqa: E402

RESULTS = REPO / 'deployment' / 'results'
SEEDS = (0, 1, 2)
PERTURB_SEED = 100                       # + awareness seed: one generator per (condition, seed)
RATE_HZ = 200.0
LEG_OFFSETS = (0, 8)                     # first channel of each leg in SIGNALS: accel xyz, gyro xyz, angle, velocity
ANGLE = 6                                # hip angle within a leg's 8 channels
TO_NATURE = [2, 0, 1]                    # SIGNALS axes (x, y, z) = Nature (y, z, x)  ->  Nature (x, y, z)
TO_SIGNALS = [1, 2, 0]                   # and back
LEVER_ALONG_M, LEVER_ACROSS_M = 0.10, 0.05
LABELS = {aw.ID: 0, aw.SAFE: 1, aw.DANGEROUS: 2}
STILL_DEG_S = 5.0                        # |hip velocity| below which a rest window counts as still


@dataclass(frozen = True)
class Condition:
    name: str
    max_rotation_deg: float = 0.0
    lever_scale: float = 0.0             # x B1's lever-arm bounds
    random_angle_deg: float = 0.0        # uniform +-, per window and leg
    fixed_angle_deg: float = 0.0         # one offset on both legs
    upsample_100hz: bool = False


CONDITIONS = (Condition('none'), Condition('rotation 5', 5), Condition('rotation 10', 10), Condition('rotation 15', 15),
              Condition('lever arm', lever_scale = 1), Condition('rotation 15 + lever (B1)', 15, 1),
              Condition('100 Hz upsampled', upsample_100hz = True),
              Condition('angle +-5 random', random_angle_deg = 5), Condition('angle +-10 random', random_angle_deg = 10),
              Condition('angle -15 fixed', fixed_angle_deg = -15), Condition('angle +15 fixed', fixed_angle_deg = 15),
              Condition('angle +30 fixed', fixed_angle_deg = 30),
              Condition('B1 + 100 Hz + angle +-5', 15, 1, 5, upsample_100hz = True))


def get_git_sha() -> str:
    """Short SHA of HEAD, '-dirty' when the tree has changes."""
    sha = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd = REPO, capture_output = True, text = True,
                         check = True, timeout = 10).stdout.strip()
    dirty = subprocess.run(['git', 'status', '--porcelain'], cwd = REPO, capture_output = True, text = True,
                           check = True, timeout = 10).stdout.strip()
    return sha + ('-dirty' if dirty else '')


def upsample_from_100hz(signals: torch.Tensor) -> torch.Tensor:
    """Keep every 2nd sample and fill the others by linear interpolation, as a 100 Hz log upsampled to 200 Hz.
    (B, C, T) -> (B, C, T)."""
    out = signals.clone()
    out[..., 1:-1:2] = 0.5 * (signals[..., 0:-2:2] + signals[..., 2::2])
    return out


def perturb(signals: torch.Tensor, cond: Condition, generator: torch.Generator) -> torch.Tensor:
    """One condition applied to every window. signals (B, 16, T) float64 in SIGNALS order -> (B, 16, T) float32."""
    if signals.ndim != 3 or signals.shape[1] != 16:
        raise ValueError(f'expected (B, 16, T) windows, got {tuple(signals.shape)}')
    n = len(signals)
    out = signals.clone()
    for leg in LEG_OFFSETS:
        if cond.max_rotation_deg or cond.lever_scale:
            accel = signals[:, leg:leg + 3].transpose(1, 2)[..., TO_NATURE]                  # (B, 3, T) -> (B, T, 3)
            gyro = signals[:, leg + 3:leg + 6].transpose(1, 2)[..., TO_NATURE]
            rotation, lever = imu_fit.sample_fits(n, cond.max_rotation_deg, LEVER_ALONG_M * cond.lever_scale,
                                                  LEVER_ACROSS_M * cond.lever_scale, generator, torch.device('cpu'))
            accel, gyro = imu_fit.perturb_imu(accel, gyro, rotation.double(), lever.double(), RATE_HZ)
            out[:, leg:leg + 3] = accel[..., TO_SIGNALS].transpose(1, 2)                     # (B, T, 3) -> (B, 3, T)
            out[:, leg + 3:leg + 6] = gyro[..., TO_SIGNALS].transpose(1, 2)
        random_offset = cond.random_angle_deg * (2 * torch.rand(n, 1, generator = generator, dtype = torch.float64) - 1)
        out[:, leg + ANGLE] = out[:, leg + ANGLE] + random_offset + cond.fixed_angle_deg                      # (B, T)
    out = upsample_from_100hz(out) if cond.upsample_100hz else out
    return out.float()


@torch.inference_mode()
def predict_regimes(bundle: aw.AwarenessBundle, detector: StandardizedEncoder, encoder: StandardizedEncoder,
                    signals: torch.Tensor, features: torch.Tensor) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """Per-window regime index (B,) in REGIMES order, unsmoothed, and the Mahalanobis novelty score (B,)."""
    mu, logvar = detector(signals)                                                          # (B, 32) each
    tcn_mu, _ = encoder(signals, features)                                                  # (B, 32)
    novelty = aw.score_novelty(bundle.novelty, mu.numpy(), logvar.numpy())                  # (B, 2)
    proba = aw.get_proba(bundle.trees, aw.get_features(tcn_mu.numpy(), novelty, features.numpy()))   # (B, 3)
    regime = np.searchsorted(np.asarray(bundle.cutoffs), aw.get_uncertainty(proba), side = 'right')
    return regime, novelty[:, 0]


def check_perturb(signals: torch.Tensor) -> None:
    """The axis remap round-trips and the empty condition is the identity; B1's rotation leaves |gyro| unchanged."""
    torch.testing.assert_close(perturb(signals, Condition('none'), torch.Generator()), signals.float())
    rotated = perturb(signals, Condition('rotation only', 15), torch.Generator().manual_seed(0))
    torch.testing.assert_close(rotated[:, 3:6].norm(dim = 1), signals[:, 3:6].float().norm(dim = 1), rtol = 1e-4, atol = 1e-3)


def run_sensitivity(sha: str) -> pd.DataFrame:
    """One row per (condition, seed): the share of windows whose regime moved, the share of ID-safe windows pushed off
    the JME at 1.0, dangerous windows left on the JME at 1.0 / switched off, and the ID-safe median novelty ratio."""
    check = np.load(REPO / 'deployment' / 'artifacts' / 'awareness_check.npz')
    signals = torch.from_numpy(check['signals']).double()                                  # (1024, 16, 600)
    features = torch.from_numpy(check['features'])                                         # (1024, 7)
    truth = np.array([LABELS[label] for label in check['labels']])
    check_perturb(signals[:16])
    rows = []
    for seed in SEEDS:
        bundle = aw.load_bundle(REPO / 'deployment' / 'artifacts' / f'awareness_s{seed}.npz')
        detector, _ = load_encoder(REPO / bundle.meta['detector_run'])
        encoder, _ = load_encoder(REPO / bundle.meta['encoder_run'])
        base, base_novelty = predict_regimes(bundle, detector, encoder, signals.float(), features)
        for cond in CONDITIONS:
            generator = torch.Generator().manual_seed(PERTURB_SEED + seed)
            regime, novelty = predict_regimes(bundle, detector, encoder, perturb(signals, cond, generator), features)
            rows.append({'condition': cond.name, 'seed': seed, 'regime_unchanged': np.mean(regime == base),
                         'id_off_jme_full': np.mean(regime[truth == 0] != 0),
                         'dangerous_on_jme_full': np.mean(regime[truth == 2] == 0),
                         'dangerous_off': np.mean(regime[truth == 2] == 2),
                         'id_novelty_ratio': np.median(novelty[truth == 0]) / np.median(base_novelty[truth == 0]),
                         'n_windows': len(truth), 'perturb_seed': PERTURB_SEED + seed, 'git_sha': sha,
                         'data_version': bundle.meta['data_version']})
        print(f'sensitivity: seed {seed} done')
    return pd.DataFrame(rows)


def get_lab_regimes(sha: str) -> pd.DataFrame:
    """One row per (lab recording, angle convention, seed): the share of awareness windows in each regime, and the
    share refused (no rhythm features)."""
    rows = []
    for path in sorted((REPO / 'data' / 'model_output').glob('*/*_outputs.npz')):
        out = np.load(path, allow_pickle = True)
        if 'awareness__regime' in out.files:
            regime = out['awareness__regime']                                              # (S, T), -1 = no u
            for seed, r in enumerate(regime):
                scored = r[r >= 0]
                shares = {name: np.mean(scored == k) if len(scored) else np.nan for k, name in enumerate(aw.REGIMES)}
                rows.append({'recording': path.parent.name.removesuffix('_zeroed'),
                             'angle': 'zeroed' if path.parent.name.endswith('_zeroed') else 'as recorded',
                             'source': str(out['source']), 'seed': seed, **shares, 'refused': np.mean(r < 0),
                             'n_windows': len(r), 'git_sha': sha})
    return pd.DataFrame(rows)


def get_nature_standing_angle() -> pd.Series:
    """Median hip angle (deg, flexion-negative) per training person in still rest windows (out of task, |hip velocity|
    < STILL_DEG_S at the window end). Rest includes sitting and other poses, so this bounds standing loosely."""
    ae = REPO / 'data' / 'processed_nature' / 'ae'
    channels = pd.read_json(ae / 'meta.json', typ = 'series')['channels']
    signals = np.load(ae / 'signals.npy', mmap_mode = 'r')                                 # (n_samples, 16)
    windows = pd.read_parquet(ae / 'windows.parquet', columns = ['start', 'in_task', 'split', 'subject'])
    rest = windows[~windows['in_task'] & (windows['split'] == 'train')]
    end_rows = signals[rest['start'].to_numpy() + aw.RATE_HZ - 1]                          # (n_rest, 16) 1 s window ends
    still = np.abs(end_rows[:, channels.index('enc_velo_l')]) < STILL_DEG_S
    angle = end_rows[still][:, [channels.index('enc_angle_l'), channels.index('enc_angle_r')]].mean(axis = 1)   # (n,)
    return pd.Series(angle, index = rest['subject'].to_numpy()[still]).groupby(level = 0, observed = True).median()


def summarize(df: pd.DataFrame, by: list[str], order: list[str] | None = None) -> pd.DataFrame:
    """Mean and SD over seeds of every numeric metric column."""
    metrics = [c for c in df.columns if c not in by + ['seed', 'n_windows', 'perturb_seed', 'git_sha', 'data_version',
                                                       'source']]
    table = df.groupby(by, sort = False)[metrics].agg(['mean', 'std'])
    return table.reindex(order) if order else table


def main() -> None:
    torch.manual_seed(0)                                     # perturbations draw from their own generators
    sha = get_git_sha()
    RESULTS.mkdir(parents = True, exist_ok = True)
    sensitivity = run_sensitivity(sha)
    sensitivity.to_csv(RESULTS / 'd11_sensitivity.csv', index = False)
    lab = get_lab_regimes(sha)
    lab.to_csv(RESULTS / 'd11_lab_regimes.csv', index = False)
    standing = get_nature_standing_angle()
    with pd.option_context('display.width', 200, 'display.max_columns', 20, 'display.precision', 3):
        print(summarize(sensitivity, ['condition'], [c.name for c in CONDITIONS]))
        print(summarize(lab, ['recording', 'angle']))
        print(f'Nature still rest hip angle per training person (deg): median {standing.median():.1f}, '
              f'range {standing.min():.1f} to {standing.max():.1f}')
    print(f'wrote {RESULTS / "d11_sensitivity.csv"}, {RESULTS / "d11_lab_regimes.csv"} (git {sha})')


if __name__ == '__main__':
    main()

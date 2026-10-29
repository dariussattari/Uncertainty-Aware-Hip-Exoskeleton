"""The two awareness encoders as the device sees them, in PyTorch only (no TensorRT): a run's best.pt with its training
standardization folded in, so raw units go in and the posterior mean and log variance come out. Shared by
encoder_engine.py (Jetson: the TCN-VAE as a TensorRT engine), awareness_runtime.py (the device loop) and
export_awareness_check.py (the reference on the Mac).

    LSTM-VAE (novelty, E31)  signals (B, 16, 600)                    -> mu, logvar (B, 32)    stays PyTorch (cuDNN, D05)
    TCN-VAE (regime, E33)    signals (B, 16, 600), features (B, 7)   -> mu, logvar (B, 32)    TensorRT engine (D05, D07)

Input contract (``ml/nature/awareness/ae_data.py``, the 3 s windows): 600 samples at 200 Hz, oldest first, the 16
``SIGNALS`` in Nature units (thigh accel m/s^2 and gyro deg/s in the Nature thigh frame, hip angle deg and its causal
derivative deg/s; left leg first, not mirrored). The TCN-VAE also takes the window's 7 ``FEATURES`` (``features.py``: the
rhythm features, the same 7 the regime classifier reads), held constant over the window as in training. The latent is
4 filters x 8 steps, flattened filter-major to 32 as ``train_vae.get_losses`` does.
"""
from pathlib import Path
import sys

import torch
from torch import nn

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'ml' / 'common'))
from models.seq_vae import LSTMVAE, TCNVAE  # noqa: E402

SIGNALS = ('thigh_accel_x_l', 'thigh_accel_y_l', 'thigh_accel_z_l', 'thigh_gyro_x_l', 'thigh_gyro_y_l', 'thigh_gyro_z_l',
           'enc_angle_l', 'enc_velo_l', 'thigh_accel_x_r', 'thigh_accel_y_r', 'thigh_accel_z_r', 'thigh_gyro_x_r',
           'thigh_gyro_y_r', 'thigh_gyro_z_r', 'enc_angle_r', 'enc_velo_r')
FEATURES = ('dominant_hz_l', 'dominant_hz_r', 'spectral_entropy_l', 'spectral_entropy_r', 'stride_regularity_l',
            'stride_regularity_r', 'step_regularity')
WINDOW = 600                                             # 3 s at 200 Hz
ARCHS = {'lstm': LSTMVAE, 'tcn': TCNVAE}


class StandardizedEncoder(nn.Module):
    """A VAE's encoder with its training standardization in front: raw signals (B, 16, W) [and features (B, 7)] ->
    posterior mean and log variance (B, 32) each."""

    def __init__(self, vae: nn.Module, mean: torch.Tensor, std: torch.Tensor) -> None:
        super().__init__()
        self.vae = vae
        n = len(SIGNALS)
        self.register_buffer('signal_mean', mean[:n].float().view(1, -1, 1))      # (1, 16, 1)
        self.register_buffer('signal_std', std[:n].float().view(1, -1, 1))
        self.register_buffer('feature_mean', mean[n:].float().view(1, -1))        # (1, F); F = 0 for the LSTM-VAE
        self.register_buffer('feature_std', std[n:].float().view(1, -1))

    @property
    def n_features(self) -> int:
        return self.feature_mean.shape[1]

    def forward(self, signals: torch.Tensor, features: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        x = (signals - self.signal_mean) / self.signal_std                          # (B, 16, W)
        if self.n_features:
            held = ((features - self.feature_mean) / self.feature_std)[:, :, None]   # (B, F) -> (B, F, 1)
            x = torch.cat([x, held.expand(-1, -1, x.shape[2])], dim = 1)           # (B, 16 + F, W)
        mu, logvar = self.vae.encode(x)                                            # (B, 4, 8) each
        return mu.flatten(1), logvar.flatten(1)                                    # (B, 32) each


def load_encoder(run: Path) -> tuple[StandardizedEncoder, dict]:
    """A VAE run's best.pt as an eval-mode StandardizedEncoder (fp32), and its training config."""
    ckpt = torch.load(run / 'best.pt', map_location = 'cpu', weights_only = True)
    config = ckpt['config']
    n_inputs = len(ckpt['mean'])
    expected = len(SIGNALS) + (len(FEATURES) if config['inputs'].endswith('_spectral') else 0)
    if config.get('arch') not in ARCHS or n_inputs != expected:
        raise ValueError(f"{run}: expected an LSTM or TCN VAE on {expected} inputs, got {config.get('arch')} on {n_inputs}")
    vae = ARCHS[config['arch']](n_inputs, WINDOW, learned_variance = config['decoder_variance'] == 'learned')
    vae.load_state_dict(ckpt['model'])
    return StandardizedEncoder(vae, ckpt['mean'], ckpt['std']).eval(), config

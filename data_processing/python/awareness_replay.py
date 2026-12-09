"""The deployed awareness layer (``deployment/awareness.py``, E39/E42, D07) on one recording, on the laptop.

Per seed (``deployment/artifacts/awareness_s<seed>.npz`` and the two encoder runs it names), one window every 50 ms,
as on the Jetson:

    16 signals, 3 s (600 samples at 200 Hz), Nature frame  -> LSTM-VAE (novelty)  -> Mahalanobis, posterior variance
                                    + 7 rhythm features    -> TCN-VAE (regime)    -> 32-d latent
    32 + 2 + 7 = 41 features -> boosted trees -> class probabilities -> 0.5 s causal median -> u -> regime

Inputs (``ml/nature/awareness/ae_data.py`` order, what the encoders were trained on): per leg, left first, unmirrored:
thigh accel and gyro in the Nature frame with axes ordered Nature (y, z, x) = (up, mediolateral, anterior), hip angle
deg, its causal derivative deg/s. The rhythm features (``features.get_spectral_features`` on each hip angle over the
window; ``get_step_regularity`` on the two thighs' long-axis accel) are those the Nature feature cache computed. The
pelvis IMU is never used. The only device difference: the TCN-VAE runs in PyTorch instead of its TensorRT engine
(D07: regimes match 100% at fp32).

u = 0 * p(ID-safe) + 0.5 * p(OOD-safe) + 1 * p(OOD-dangerous); below cutoff 1 the JME at 1.0, up to cutoff 2 the JME
ramped down, above it exo off. A window whose rhythm features are undefined (flat or missing signal) gets no u, as
``awareness.get_features`` refuses it on the device.
"""
from pathlib import Path
import sys

import numpy as np
import numpy.typing as npt
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'deployment'))
import awareness as aw  # noqa: E402
from encoder_model import FEATURES, SIGNALS, WINDOW, load_encoder  # noqa: E402
import nature_frame as nf  # noqa: E402  (puts ml/common on the path)
import features as ft  # noqa: E402
import live_inputs as li  # noqa: E402

SEEDS = (0, 1, 2)
STRIDE = 10                                               # samples between windows (50 ms)
SMOOTH = int(aw.FILTER_S * aw.RATE_HZ)                    # samples of history the causal median reaches back
LEG_TO_SIGNALS = [3, 4, 2, 6, 7, 5, 0, 1]                 # LEG8 (angle, vel, acc xyz, gyro xyz) -> ae_data order
assert len(SIGNALS) == 2 * len(LEG_TO_SIGNALS) and FEATURES == aw.RHYTHM


def get_inputs(x: npt.NDArray[np.float32], span: npt.NDArray[np.bool_]
               ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64], npt.NDArray[np.float32]]:
    """Converted inputs (N, 2, 16) -> the 16 signals (N, 16), window ends every 50 ms with a full 3 s behind them
    inside ``span`` widened 0.5 s back (the smoothing's history), and the 7 rhythm features at each end (T, 7)."""
    legs = [x[:, i, :8].astype(np.float64) for i in range(2)]                             # (N, 8) own leg, unmirrored
    signals = np.concatenate([legs[0][:, LEG_TO_SIGNALS], legs[1][:, LEG_TO_SIGNALS]], axis = 1).astype(np.float32)
    first = np.flatnonzero(span)[0] - SMOOTH
    ends = np.arange(WINDOW - 1, len(x), STRIDE)
    ends = ends[(ends >= first) & (ends <= np.flatnonzero(span)[-1])]
    spec = [ft.get_spectral_features(leg[:, 0], ends) for leg in legs]
    step = ft.get_step_regularity(legs[0][:, 3], legs[1][:, 3], spec[0]['stride_lag'], ends)   # long axis: Nature y
    step = np.where(np.isfinite(spec[0]['stride_regularity']), step, np.nan)
    features = np.column_stack([spec[0]['dominant_hz'], spec[1]['dominant_hz'], spec[0]['spectral_entropy'],
                                spec[1]['spectral_entropy'], spec[0]['stride_regularity'], spec[1]['stride_regularity'],
                                step]).astype(np.float32)                                  # (T, 7), aw.RHYTHM order
    features[li.get_frozen(legs, ends)] = np.nan                                           # frozen encoder: no u, as live
    return signals, ends, features


@torch.inference_mode()
def predict_awareness(inputs: nf.NatureInputs, span: npt.NDArray[np.bool_]) -> dict[str, npt.NDArray]:
    """Per seed: smoothed u (S, T) and regime index into ``aw.REGIMES`` (S, T; -1 = no u), cutoffs (S, 2), and the
    window ends (T,) as 200 Hz indices."""
    signals, ends, features = get_inputs(inputs.x, span)
    windows = np.lib.stride_tricks.sliding_window_view(signals, WINDOW, axis = 0)           # (N - 599, 16, 600) view
    ok = np.isfinite(features).all(axis = 1)
    u, regime, cutoffs = np.full((len(SEEDS), len(ends)), np.nan), np.full((len(SEEDS), len(ends)), -1), []
    for i, seed in enumerate(SEEDS):
        bundle = aw.load_bundle(REPO / 'deployment' / 'artifacts' / f'awareness_s{seed}.npz')
        detector, _ = load_encoder(REPO / bundle.meta['detector_run'])                    # LSTM-VAE
        encoder, _ = load_encoder(REPO / bundle.meta['encoder_run'])                      # TCN-VAE
        latents = []
        for batch in np.array_split(np.arange(len(ends)), max(1, len(ends) // 256)):
            w = torch.from_numpy(np.ascontiguousarray(windows[ends[batch] - (WINDOW - 1)]))  # (B, 16, 600)
            mu, logvar = detector(w)                                                        # (B, 32) each
            tcn_mu, _ = encoder(w, torch.from_numpy(np.nan_to_num(features[batch])))        # (B, 32)
            latents.append((mu.numpy(), logvar.numpy(), tcn_mu.numpy()))
        mu, logvar, tcn_mu = (np.concatenate(z) for z in zip(*latents))                    # (T, 32) each
        if ok.any():
            novelty = aw.score_novelty(bundle.novelty, mu[ok], logvar[ok])                   # (T_ok, 2)
            proba = aw.get_proba(bundle.trees, aw.get_features(tcn_mu[ok], novelty, features[ok]))   # (T_ok, 3)
            smoother = aw.CausalMedian()
            smoothed = np.stack([smoother.push(int(e), p) for e, p in zip(ends[ok], proba)]) # (T_ok, 3)
            u[i, ok] = aw.get_uncertainty(smoothed)
            regime[i, ok] = np.searchsorted(np.asarray(bundle.cutoffs), u[i, ok], side = 'right')
            print(f'  awareness seed {seed}: ' + ', '.join(f'{r} {np.mean(regime[i, ok] == k):.0%}'
                                                          for k, r in enumerate(aw.REGIMES)))
        cutoffs.append(bundle.cutoffs)
    if not ok.all():
        undefined = [name for name, bad in zip(aw.RHYTHM, np.isnan(features).all(axis = 0)) if bad]
        print(f'  {np.sum(~ok)} of {len(ends)} windows have no rhythm features (flat or missing signal'
              + (f'; never defined: {", ".join(undefined)}' if undefined else '') + '): no u there')
    return {'u': u, 'regime': regime, 'cutoffs': np.array(cutoffs), 'ends': ends}

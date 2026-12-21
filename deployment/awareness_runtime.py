"""The awareness layer on the Jetson, end to end for one seed: raw 3 s window -> both encoders -> awareness.py -> regime.

    import awareness_runtime as ar
    runtime = ar.load_runtime(REPO, seed = 0)                 # once: LSTM-VAE (PyTorch, GPU), TCN-VAE engine, bundle
    decision = runtime.step(signals, features, end_sample)    # every 50 ms: (1, 16, 600), (1, 7) raw units, int
    decision.regime, decision.u                               # 'ID-safe' (JME at 1.0) / 'OOD-safe' (JME ramped down) / 'OOD-dangerous' (off)

Per window: the LSTM-VAE encoder (PyTorch, cuDNN; D05) gives the novelty latent, the TCN-VAE engine
(``encoder_engine.py``) the regime latent, and ``awareness.py`` the novelty scores, class probabilities, the 0.5 s causal
median, *u* and the regime. Both encoders are queued on one CUDA stream between one pinned copy in and one pinned copy
out, and the CPU waits once: 3.4 against 10.2 ms when each step waited for the GPU (D04 update). Two streams, one per
encoder, were slower (4.4 ms): the Orin Nano's GPU is too small for the two to overlap, and the extra events cost. Inputs follow ``encoder_model``'s contract; the 7 features are both the TCN-VAE's held
features and the classifier's rhythm features (same names, same order). Building the windows and the features from the
live CAN stream is not here yet (deployment plan step 12). The runs come from the bundle's own metadata, so a bundle and
its encoders cannot be mixed across seeds.
"""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import numpy.typing as npt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import awareness as aw  # noqa: E402
from encoder_engine import EngineRunner, set_fp32  # noqa: E402
from encoder_model import FEATURES, SIGNALS, WINDOW, StandardizedEncoder, load_encoder  # noqa: E402

if FEATURES != aw.RHYTHM:
    raise ImportError('the TCN-VAE features and the classifier rhythm features must be the same 7, in the same order')


@dataclass(frozen = True)
class WindowOutputs:
    """Everything one window produces before smoothing."""
    lstm_mu: npt.NDArray[np.float32]                     # (1, 32) novelty latent
    lstm_logvar: npt.NDArray[np.float32]                 # (1, 32)
    tcn_mu: npt.NDArray[np.float32]                      # (1, 32) regime latent
    novelty: npt.NDArray[np.float64]                     # (1, 2) Mahalanobis, posterior variance
    proba: npt.NDArray[np.float64]                       # (3,) class probabilities, REGIMES order, unsmoothed


@dataclass(frozen = True)
class Decision:
    proba: npt.NDArray[np.float64]                       # (3,) after the 0.5 s causal median
    u: float                                             # 0 ID-safe ... 0.5 OOD-safe ... 1 OOD-dangerous
    regime: str                                          # one of aw.REGIMES
    window: WindowOutputs


class AwarenessRuntime:
    """One seed's models plus the stream's smoothing history; one per stream, ``reset`` when the stream restarts."""

    def __init__(self, detector: StandardizedEncoder, regime_encoder: EngineRunner, bundle: aw.AwarenessBundle) -> None:
        self.detector, self.regime_encoder, self.bundle = detector, regime_encoder, bundle
        self.smoother = aw.CausalMedian()
        # fixed pinned host and GPU buffers: one asynchronous copy each way per window
        self.host_in = (torch.empty((1, len(SIGNALS), WINDOW)).pin_memory(), torch.empty((1, len(FEATURES))).pin_memory())
        self.device_in = tuple(torch.empty_like(t, device = 'cuda') for t in self.host_in)
        self.host_out = torch.empty((3, aw.LATENT_DIM)).pin_memory()              # LSTM mu, LSTM logvar, TCN mu
        self.device_out = torch.empty_like(self.host_out, device = 'cuda')

    @torch.inference_mode()
    def encode(self, signals: npt.NDArray[np.float32], features: npt.NDArray[np.float32]) -> WindowOutputs:
        """One window, no smoothing. (1, 16, 600), (1, 7) raw units."""
        if signals.shape != (1, len(SIGNALS), WINDOW) or features.shape != (1, len(FEATURES)):
            raise ValueError(f'expected (1, {len(SIGNALS)}, {WINDOW}) and (1, {len(FEATURES)}), got {signals.shape}, {features.shape}')
        self.host_in[0].numpy()[:] = signals
        self.host_in[1].numpy()[:] = features
        x, f = (d.copy_(h, non_blocking = True) for d, h in zip(self.device_in, self.host_in))
        tcn_mu = self.regime_encoder.enqueue(x, f)[0]                               # (1, 32), queued
        lstm_mu, lstm_logvar = self.detector(x)                                     # (1, 32) each, queued
        torch.cat([lstm_mu, lstm_logvar, tcn_mu], out = self.device_out)            # 3 x (1, 32) -> (3, 32)
        self.host_out.copy_(self.device_out, non_blocking = True)
        torch.cuda.current_stream().synchronize()                                   # the one wait
        lstm_mu, lstm_logvar, tcn_mu = (r[None].copy() for r in self.host_out.numpy())  # (1, 32) each
        novelty = aw.score_novelty(self.bundle.novelty, lstm_mu, lstm_logvar)      # (1, 2)
        recent = aw.get_recent(signals) if self.bundle.trees.n_features > aw.N_FEATURES else None   # (1, 64): D16's bundles
        proba = aw.get_proba(self.bundle.trees, aw.get_features(tcn_mu, novelty, features, recent))[0]   # (3,)
        return WindowOutputs(lstm_mu, lstm_logvar, tcn_mu, novelty, proba)

    def step(self, signals: npt.NDArray[np.float32], features: npt.NDArray[np.float32], end_sample: int) -> Decision:
        """One window ending at ``end_sample`` (200 Hz sample index, increasing): smoothed probabilities, u, regime."""
        window = self.encode(signals, features)
        proba = self.smoother.push(end_sample, window.proba)
        u = float(aw.get_uncertainty(proba))
        return Decision(proba, u, str(aw.get_regime(np.array([u]), self.bundle.cutoffs)[0]), window)

    def reset(self) -> None:
        self.smoother = aw.CausalMedian()


def load_runtime(repo: Path, seed: int, engine: str = 'encoder.engine', stem: str = 'awareness') -> AwarenessRuntime:
    """The bundle ``deployment/artifacts/<stem>_s<seed>.npz`` (``awareness_recent``: D16's) with the encoder runs named in its metadata: the LSTM-VAE
    on the GPU in fp32, the TCN-VAE as ``<encoder run>/<engine>`` (built by encoder_engine.py). Turns TF32 off process-wide
    (``set_fp32``): the novelty scores were fitted on fp32 latents."""
    set_fp32()
    bundle = aw.load_bundle(repo / 'deployment' / 'artifacts' / f'{stem}_s{seed}.npz')
    detector, _ = load_encoder(repo / bundle.meta['detector_run'])
    engine_path = repo / bundle.meta['encoder_run'] / engine
    if not engine_path.exists():
        raise FileNotFoundError(f'{engine_path} is missing: python deployment/encoder_engine.py {bundle.meta["encoder_run"]}')
    return AwarenessRuntime(detector.cuda(), EngineRunner(engine_path), bundle)

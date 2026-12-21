"""The awareness layer on the device: novelty scores, the regime classifier and the uncertainty score u.

Extracted from ``notebooks/nature/model_exploration/onboard/13_classifier_training_participants.ipynb`` (E39) and its
helpers ``_novelty_scores.py`` and ``_regime_classifier.py``; ``export_awareness.py`` fits it and checks that it
reproduces the notebook's test scores. Per window (3 s at 200 Hz, one every 10 samples):

    LSTM-VAE (ID, 3 s raw, beta 1)     z, logvar (32,)  -> Mahalanobis, posterior variance        (2,)
    TCN-VAE (ID + OOD-safe, beta 128)  z (32,)                                                      (32,)
    rhythm features (features.py)                                                                   (7,)
    -> 41 features -> boosted trees -> class probabilities -> 0.5 s causal median -> u -> regime

    regime     ID-safe -> JME at 1.0,   OOD-safe -> JME ramped down,   OOD-dangerous -> exo off
    u          0 * p_ID + 0.5 * p_OOD-safe + 1 * p_dangerous; below cutoff 1 the JME at 1.0, from cutoff 2 exo off

LOF on the LSTM-VAE latent was dropped (E42, notebook 14): the classifier without it is as good and the device skips a
20-nearest-neighbour search over 15,000 stored latents.

Version-free: the fitted boosted trees are stored as plain arrays (``.npz``) and evaluated here with numpy and scipy
only, exactly as scikit-learn computes them (``HistGradientBoostingClassifier.predict_proba``), so the device needs no
scikit-learn and no matching versions.
"""
from collections import deque
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path

import numpy as np
import numpy.typing as npt
from scipy.linalg import cho_solve

ID, SAFE, DANGEROUS = 'ID-safe', 'OOD-safe', 'OOD-dangerous'
REGIMES = (ID, SAFE, DANGEROUS)                         # class order everywhere: JME 1.0, JME ramped down, exo off
UNCERTAINTY_POSITION = np.array([0.0, 0.5, 1.0])         # each regime's place on the u axis, REGIMES order
NOVELTY = ('Mahalanobis, latent', 'posterior variance')
RHYTHM = ('dominant_hz_l', 'dominant_hz_r', 'spectral_entropy_l', 'spectral_entropy_r', 'stride_regularity_l',
          'stride_regularity_r', 'step_regularity')
LATENT_DIM = 32
N_FEATURES = LATENT_DIM + len(NOVELTY) + len(RHYTHM)   # 41
RECENT_S = 0.5                                           # raw signal summarized for the recent-signal inputs (D15, D16)
N_RECENT = 4 * 16                                        # mean, std, min and max of each of the 16 signals
RATE_HZ = 200
FILTER_S = 0.5                                           # causal median over the windows ending in the last 0.5 s


@dataclass(frozen = True)
class NoveltyFit:
    """The LSTM-VAE novelty scores' fits, on the fit part (75%) of the run's exported ID-safe training windows."""
    maha_keep: npt.NDArray[np.bool_]                     # (32,) latent units that vary on the fit set
    maha_mean: npt.NDArray[np.float64]                   # (K,)
    maha_chol: npt.NDArray[np.float64]                   # (K, K) upper Cholesky factor of the covariance + 1e-6 ridge
    active: npt.NDArray[np.bool_]                        # (32,) units with median posterior variance < 0.9


@dataclass(frozen = True)
class Trees:
    """A fitted multiclass HistGradientBoostingClassifier as flat node arrays (all trees concatenated)."""
    feature: npt.NDArray[np.int64]                       # (nodes,) split feature
    threshold: npt.NDArray[np.float64]                   # (nodes,) go left when x <= threshold
    missing_left: npt.NDArray[np.bool_]                  # (nodes,) where a NaN goes
    left: npt.NDArray[np.int64]                          # (nodes,) global child indices
    right: npt.NDArray[np.int64]
    is_leaf: npt.NDArray[np.bool_]
    value: npt.NDArray[np.float64]                       # (nodes,) leaf values (raw score)
    roots: npt.NDArray[np.int64]                         # (iterations, classes) root node of each tree
    baseline: npt.NDArray[np.float64]                    # (classes,) raw score before any tree
    classes: tuple[str, ...]                             # the classifier's class order
    n_features: int = N_FEATURES                         # 41, or 105 with the recent-signal inputs (D16)


@dataclass(frozen = True)
class AwarenessBundle:
    """Everything the awareness layer needs for one seed (encoder seed = classifier seed)."""
    novelty: NoveltyFit
    trees: Trees
    cutoffs: tuple[float, float]                         # on u, chosen on the validation participants
    meta: dict                                           # seed, runs, git SHA, data version, library versions


def get_active_dims(logvar: npt.NDArray) -> npt.NDArray[np.bool_]:
    """Units whose median posterior variance is below 0.9; every unit when fewer than two pass. (N, D) -> (D,)."""
    active = np.median(np.exp(logvar), axis = 0) < 0.9
    return active if active.sum() >= 2 else np.ones(logvar.shape[1], bool)


def fit_novelty(z: npt.NDArray, logvar: npt.NDArray) -> NoveltyFit:
    """The Mahalanobis and posterior-variance fits on the fit windows' latent. (N, 32) x 2."""
    if z.shape != logvar.shape or z.shape[1] != LATENT_DIM:
        raise ValueError(f'expected z and logvar of shape (N, {LATENT_DIM}), got {z.shape} and {logvar.shape}')
    fit = z.astype(np.float64)
    keep = fit.std(axis = 0) > 1e-6
    cov = np.cov(fit[:, keep], rowvar = False) + 1e-6 * np.eye(int(keep.sum()))
    return NoveltyFit(maha_keep = keep, maha_mean = fit[:, keep].mean(axis = 0), maha_chol = np.linalg.cholesky(cov).T,
                      active = get_active_dims(logvar))


def score_novelty(fit: NoveltyFit, z: npt.NDArray, logvar: npt.NDArray) -> npt.NDArray[np.float64]:
    """Squared Mahalanobis distance and mean posterior variance of LSTM-VAE latents. (N, 32) x 2 -> (N, 2)."""
    if z.shape != logvar.shape or z.ndim != 2 or z.shape[1] != LATENT_DIM:
        raise ValueError(f'expected z and logvar of shape (N, {LATENT_DIM}), got {z.shape} and {logvar.shape}')
    diff = z.astype(np.float64)[:, fit.maha_keep] - fit.maha_mean                                 # (N, K)
    maha = np.einsum('nk,nk->n', diff, cho_solve((fit.maha_chol, False), diff.T).T)   # (N,)
    variance = np.exp(logvar[:, fit.active]).mean(axis = 1)                    # (N,) in the encoder's float32, as fitted
    return np.stack([maha, variance], axis = 1)


def get_recent(windows: npt.NDArray) -> npt.NDArray[np.float64]:
    """The recent-signal inputs (D15): mean, std, min and max of each signal over the last ``RECENT_S`` of each raw
    window, raw units. (N, 16, T) -> (N, 64), signals in order within each statistic."""
    if windows.ndim != 3 or 4 * windows.shape[1] != N_RECENT or windows.shape[2] < int(RECENT_S * RATE_HZ):
        raise ValueError(f'expected (N, {N_RECENT // 4}, T >= {int(RECENT_S * RATE_HZ)}) windows, got {windows.shape}')
    x = windows[:, :, -int(RECENT_S * RATE_HZ):].astype(np.float64)                # (N, 16, 100)
    return np.concatenate([x.mean(axis = 2), x.std(axis = 2), x.min(axis = 2), x.max(axis = 2)], axis = 1)


def get_features(tcn_z: npt.NDArray, novelty: npt.NDArray, rhythm: npt.NDArray, recent: npt.NDArray | None = None
                 ) -> npt.NDArray[np.float64]:
    """The classifier's input, in its training order. (N, 32), (N, 2), (N, 7) -> (N, 41); with ``get_recent``'s
    (N, 64) after them, (N, 105)."""
    if tcn_z.shape[1:] != (LATENT_DIM,) or novelty.shape[1:] != (len(NOVELTY),) or rhythm.shape[1:] != (len(RHYTHM),):
        raise ValueError(f'expected (N, 32), (N, 2), (N, 7); got {tcn_z.shape}, {novelty.shape}, {rhythm.shape}')
    if recent is not None and recent.shape[1:] != (N_RECENT,):
        raise ValueError(f'expected (N, {N_RECENT}) recent-signal inputs, got {recent.shape}')
    x = np.concatenate([tcn_z, novelty, rhythm] + ([] if recent is None else [recent]), axis = 1).astype(np.float64)
    if not np.isfinite(x).all():
        raise FloatingPointError('non-finite classifier features (rhythm features are NaN without a usable rhythm?)')
    return x


def get_proba(trees: Trees, x: npt.NDArray) -> npt.NDArray[np.float64]:
    """Class probabilities in REGIMES order, before smoothing: every tree walked at once, raw scores summed per
    iteration in sklearn's order, then the softmax. (N, 41 or 105) -> (N, 3)."""
    if x.ndim != 2 or x.shape[1] != trees.n_features:
        raise ValueError(f'expected (N, {trees.n_features}) features, got {x.shape}')
    n, (n_iter, n_class) = len(x), trees.roots.shape
    node = np.broadcast_to(trees.roots.ravel(), (n, n_iter * n_class)).copy()   # (N, T) current node per tree
    rows = np.arange(n)[:, None]
    for _ in range(64):                                                        # deeper than any tree (max 21 here)
        leaf = trees.is_leaf[node]
        if leaf.all():
            break
        value = x[rows, trees.feature[node]]                                   # (N, T)
        go_left = np.where(np.isnan(value), trees.missing_left[node], value <= trees.threshold[node])
        node = np.where(leaf, node, np.where(go_left, trees.left[node], trees.right[node]))
    leaves = trees.value[node].reshape(n, n_iter, n_class)                     # (N, iterations, classes)
    raw = np.broadcast_to(trees.baseline, (n, n_class)).copy()
    for i in range(n_iter):
        raw += leaves[:, i]
    exp = np.exp(raw - raw.max(axis = 1, keepdims = True))
    proba = exp / exp.sum(axis = 1, keepdims = True)                           # (N, classes), classifier order
    return proba[:, [trees.classes.index(r) for r in REGIMES]]


class CausalMedian:
    """Per-class median of the probabilities of the windows that ended in the last 0.5 s (this one included), as
    ``_novelty_scores.get_causal_median`` does over a whole recording. Owns the stream's history; one per recording,
    reset when the stream restarts."""

    def __init__(self, seconds: float = FILTER_S, rate_hz: int = RATE_HZ):
        self.span = int(round(seconds * rate_hz))                               # samples
        self.history: deque[tuple[int, npt.NDArray]] = deque()

    def push(self, end: int, proba: npt.NDArray) -> npt.NDArray[np.float64]:
        """Add one window (its last sample index, its (3,) probabilities); return the smoothed (3,) probabilities."""
        if self.history and end <= self.history[-1][0]:
            raise ValueError(f'window ends must increase: {end} after {self.history[-1][0]}')
        self.history.append((end, np.asarray(proba, dtype = np.float64)))
        for _ in range(len(self.history)):                                      # drop windows older than the span
            if self.history[0][0] <= end - self.span:
                self.history.popleft()
        return np.median(np.stack([p for _, p in self.history]), axis = 0)


def get_uncertainty(proba: npt.NDArray) -> npt.NDArray[np.float64]:
    """Expected position on ID-safe (0) -> OOD-safe (0.5) -> OOD-dangerous (1). (N, 3) or (3,) -> (N,) or ()."""
    return np.asarray(proba, dtype = np.float64) @ UNCERTAINTY_POSITION


def get_regime(u: npt.NDArray, cutoffs: tuple[float, float]) -> npt.NDArray:
    """Below the first cutoff the JME at 1.0, up to the second the JME ramped down, from it exo off."""
    return np.array(REGIMES)[np.searchsorted(np.asarray(cutoffs), u, side = 'right')]


def get_assistance(u: npt.NDArray, cutoffs: tuple[float, float], floor: float) -> npt.NDArray[np.float64]:
    """Share of the controller's torque given: 1 at JME 1.0; across the ramp band it falls linearly from 1 to
    ``floor`` as the score rises; 0 from the second cutoff (exo off).
    (Moved verbatim from ``notebooks/nature/model_exploration/onboard/_regime_classifier.py``: the live gain.)"""
    # ponytail: linear ramp in the score; fit the ramp to the estimator's error against the score once that is measured
    t1, t2 = cutoffs
    ramp = 1 - (1 - floor) * (u - t1) / max(t2 - t1, 1e-12)
    return np.where(u < t1, 1.0, np.where(u < t2, ramp, 0.0))


def save_bundle(bundle: AwarenessBundle, path: Path) -> None:
    """Plain arrays in one .npz (no pickles), written through a temporary file and an atomic rename."""
    novelty = {f'novelty.{k}': np.asarray(v) for k, v in asdict(bundle.novelty).items()}
    trees = {f'trees.{k}': np.asarray(v) for k, v in asdict(bundle.trees).items()}
    header = json.dumps({'cutoffs': list(bundle.cutoffs), 'meta': bundle.meta})
    tmp = path.with_name(f'{path.stem}.{os.getpid()}.tmp.npz')
    np.savez(tmp, header = np.array(header), **novelty, **trees)
    os.replace(tmp, path)


def load_bundle(path: Path) -> AwarenessBundle:
    """A bundle written by ``save_bundle``."""
    with np.load(path, allow_pickle = False) as data:
        arrays = {k: data[k] for k in data.files}
    header = json.loads(str(arrays.pop('header')))
    novelty = {k.split('.', 1)[1]: v for k, v in arrays.items() if k.startswith('novelty.')}
    trees = {k.split('.', 1)[1]: v for k, v in arrays.items() if k.startswith('trees.')}
    trees['classes'] = tuple(str(c) for c in trees['classes'])
    trees['n_features'] = int(trees.get('n_features', N_FEATURES))               # bundles from before D16 have 41
    return AwarenessBundle(novelty = NoveltyFit(**novelty), trees = Trees(**trees), cutoffs = tuple(header['cutoffs']),
                           meta = header['meta'])

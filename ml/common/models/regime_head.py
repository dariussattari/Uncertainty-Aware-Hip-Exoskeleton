"""Smooth, distance-aware heads for the regime classifier, and the supervised contrastive term that shapes a latent (E48).

  get_supcon_loss   supervised contrastive loss (Khosla et al. 2020) on L2-normalized embeddings: windows of one regime
                    are pulled together and the others pushed away, whatever task they come from.
  SNGPHead          a spectral-normalized residual MLP with a random-feature Gaussian-process output layer (SNGP, Liu
                    et al. 2020). Spectral normalization keeps distances between inputs from collapsing in the hidden
                    layer; the output layer is an RBF-kernel machine on that layer (random Fourier features, Rahimi and
                    Recht 2007), which is also the scalable form of an RBF-kernel classifier at this sample size. After
                    training, a Laplace approximation gives each class a posterior covariance, and the logits are
                    divided by sqrt(1 + pi/8 variance) (mean-field), so the probabilities flatten towards 1/3 each away
                    from the training windows.
  GaussianRegimes   one Gaussian per regime with a shared covariance (linear discriminant analysis) on a latent: the
                    probabilities are a softmax of -1/2 squared Mahalanobis distances, and the distances themselves
                    serve the open-set fallback.

Far from every training window an SNGP head gives about (1/3, 1/3, 1/3), i.e. u = 0.5, the ramp band, not exo off. Sending
unfamiliar windows to exo off is the fallback's job (``ml/nature/awareness/regime_heads.py``).
Nothing trains on import.
"""
import math

import numpy as np
import numpy.typing as npt
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

__all__ = ['get_supcon_loss', 'SNGPHead', 'GaussianRegimes', 'fit_gaussian_regimes']


def get_supcon_loss(embedding: torch.Tensor, labels: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """Supervised contrastive loss, averaged over the anchors that have a positive in the batch. (B, D), (B,) -> ().

    L_i = -1/|P(i)| sum_{p in P(i)} log( exp(z_i . z_p / T) / sum_{a != i} exp(z_i . z_a / T) ),  z = e / |e|,
    P(i) the other windows of i's label. A batch without any positive pair gives 0 (with a gradient path).
    """
    z = F.normalize(embedding.flatten(1).float(), dim = 1)
    sim = z @ z.T / temperature                                                # (B, B)
    eye = torch.eye(len(z), dtype = torch.bool, device = z.device)
    log_prob = sim - torch.logsumexp(sim.masked_fill(eye, -torch.inf), dim = 1, keepdim = True)
    positive = (labels[:, None] == labels[None, :]) & ~eye
    n_pos = positive.sum(dim = 1)
    per_anchor = -(log_prob.masked_fill(~positive, 0.0)).sum(dim = 1) / n_pos.clamp(min = 1)
    has = n_pos > 0
    return per_anchor[has].mean() if has.any() else sim.sum() * 0.0


class SNGPHead(nn.Module):
    """(B, F) standardized features -> spectral-normalized residual MLP -> random Fourier features -> (B, K) logits."""

    def __init__(self, n_features: int, n_classes: int = 3, width: int = 256, blocks: int = 3, n_random: int = 512,
                 lengthscale: float = 1.0, residual_scale: float = 0.9, ridge: float = 1.0, seed: int = 0):
        super().__init__()
        if width < n_features:
            raise ValueError(f'width {width} < {n_features} features: the input map could not keep distances')
        self.n_features, self.residual_scale, self.ridge = n_features, residual_scale, ridge
        self.input = spectral_norm(nn.Linear(n_features, width))
        self.blocks = nn.ModuleList([spectral_norm(nn.Linear(width, width)) for _ in range(blocks)])
        g = torch.Generator().manual_seed(seed)
        # fixed random features of the RBF kernel exp(-|h - h'|^2 / (2 lengthscale^2)), h in units of sqrt(n_features):
        # the spectral norms tie |h - h'| to the distance between the standardized inputs, about sqrt(2 n_features)
        # for two unrelated windows, whatever the width
        self.register_buffer('rff_weight', torch.randn(n_random, width, generator = g) / lengthscale)
        self.register_buffer('rff_bias', 2 * math.pi * torch.rand(n_random, generator = g))
        self.output = nn.Linear(n_random, n_classes, bias = False)             # no bias: the GP's prior mean is 0 for every class
        self.register_buffer('covariance', torch.zeros(0))                     # (K, R, R) after fit_covariance

    def get_hidden(self, x: torch.Tensor) -> torch.Tensor:
        """(B, F) -> (B, width). Each residual branch has Lipschitz constant <= residual_scale < 1, so a block changes
        the distance between two inputs by a factor within [1 - residual_scale, 1 + residual_scale]."""
        h = self.input(x)
        for block in self.blocks:
            h = h + self.residual_scale * F.relu(block(h))
        return h

    def get_random_features(self, x: torch.Tensor) -> torch.Tensor:
        """(B, F) -> (B, R): sqrt(2 / R) cos(W h / sqrt(n_features) + b)."""
        h = self.get_hidden(x) / math.sqrt(self.n_features)
        return math.sqrt(2.0 / len(self.rff_bias)) * torch.cos(h @ self.rff_weight.T + self.rff_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Logits at the posterior mean (the training objective). (B, F) -> (B, K)."""
        return self.output(self.get_random_features(x))

    def get_prior_penalty(self, n_train: int) -> torch.Tensor:
        """The output weights' Gaussian prior N(0, I / ridge) as a per-window penalty, ridge |beta|^2 / (2 n_train): with
        the mean cross-entropy it makes the trained weights the posterior mode that ``fit_covariance`` expands around."""
        return 0.5 * self.ridge * self.output.weight.square().sum() / n_train

    @torch.no_grad()
    def fit_covariance(self, batches) -> None:
        """Laplace posterior covariance of each class's output weights, from one pass over the training features
        (an iterable of (B, F) tensors): Sigma_k^-1 = ridge I + sum_i p_ik (1 - p_ik) phi_i phi_i^T."""
        self.eval()
        n_random, n_classes = self.output.in_features, self.output.out_features
        precision = self.ridge * torch.eye(n_random, dtype = torch.float64).repeat(n_classes, 1, 1)   # (K, R, R)
        for x in batches:
            phi = self.get_random_features(x)
            p = torch.softmax(self.output(phi), dim = 1).double()               # (B, K)
            phi = phi.double()
            for k in range(n_classes):
                precision[k] += (phi * (p[:, k] * (1 - p[:, k]))[:, None]).T @ phi
        self.covariance = torch.linalg.inv(precision).float()

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Mean-field class probabilities: softmax(logit_k / sqrt(1 + pi/8 phi^T Sigma_k phi)). (B, F) -> (B, K)."""
        if self.covariance.numel() == 0:
            raise RuntimeError('call fit_covariance on the training features first')
        self.eval()
        phi = self.get_random_features(x)
        variance = torch.einsum('br,krs,bs->bk', phi, self.covariance, phi)     # (B, K)
        return torch.softmax(self.output(phi) / torch.sqrt(1 + math.pi / 8 * variance), dim = 1)


class GaussianRegimes:
    """One Gaussian per class with a shared covariance, as plain arrays (numpy only at prediction)."""

    def __init__(self, classes: tuple[str, ...], mean: npt.NDArray[np.float64], whiten: npt.NDArray[np.float64]):
        self.classes = classes
        self.mean = mean                                                         # (K, D)
        self.whiten = whiten                                                     # (D, D): x @ whiten has identity covariance

    def get_distances(self, x: npt.NDArray) -> npt.NDArray[np.float64]:
        """Squared Mahalanobis distance to each class mean. (N, D) -> (N, K), ``classes`` order."""
        white = x.astype(np.float64) @ self.whiten                               # (N, D)
        centres = self.mean @ self.whiten                                        # (K, D)
        return np.stack([np.square(white - c).sum(axis = 1) for c in centres], axis = 1)

    def predict_proba(self, x: npt.NDArray) -> npt.NDArray[np.float64]:
        """Equal priors: softmax of -1/2 squared distances. (N, D) -> (N, K)."""
        logit = -0.5 * self.get_distances(x)
        logit -= logit.max(axis = 1, keepdims = True)
        p = np.exp(logit)
        return p / p.sum(axis = 1, keepdims = True)


def fit_gaussian_regimes(x: npt.NDArray, y: npt.NDArray, classes: tuple[str, ...], ridge: float = 1e-6) -> GaussianRegimes:
    """Class means and the covariance pooled within classes, each class weighted equally (as a balanced classifier).
    (N, D), (N,) -> GaussianRegimes."""
    x = x.astype(np.float64)
    missing = [c for c in classes if not (y == c).any()]
    if missing:
        raise ValueError(f'no windows of {missing}')
    mean = np.stack([x[y == c].mean(axis = 0) for c in classes])
    cov = np.mean([np.cov(x[y == c], rowvar = False) for c in classes], axis = 0)
    cov = np.atleast_2d(cov) + ridge * np.eye(x.shape[1])
    values, vectors = np.linalg.eigh(cov)
    return GaussianRegimes(tuple(classes), mean, vectors / np.sqrt(values))

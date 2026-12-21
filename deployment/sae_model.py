"""A TopK sparse autoencoder for the LSTM-VAE encoder's hidden state (D13), in PyTorch only.

    x (B, D)  ->  f = TopK(W_enc (x - b_pre) + b_enc)  (B, F), k non-zero, non-negative  ->  x_hat = W_dec f + b_pre

The k largest pre-activations are kept and rectified (Gao et al. 2024, "Scaling and evaluating sparse autoencoders"), so
the sparsity is set directly instead of through an L1 weight. The decoder columns are held at unit norm, so a feature's
activation is its size in the hidden state's own units. Features that have not fired for ``DEAD_AFTER`` steps get an
auxiliary loss: the ``k_aux`` largest of them reconstruct what the live features left over, which brings them back.
Nothing trains on import.
"""
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

DEAD_AFTER = 2_000                 # steps without firing before a feature counts as dead
AUX_WEIGHT = 1 / 32                # weight of the dead features' auxiliary loss (Gao et al. 2024)


@dataclass(frozen = True)
class SaeConfig:
    n_inputs: int = 64
    n_features: int = 256
    k: int = 8
    seed: int = 0
    epochs: int = 20
    batch: int = 4_096
    lr: float = 1e-3


class TopKSAE(nn.Module):
    """(B, D) -> k-sparse features (B, F) -> reconstruction (B, D)."""

    def __init__(self, n_inputs: int, n_features: int, k: int):
        super().__init__()
        if not 0 < k <= n_features:
            raise ValueError(f'k must be in 1..{n_features}, got {k}')
        self.k = k
        decoder = F.normalize(torch.randn(n_inputs, n_features), dim = 0)       # (D, F) unit columns
        self.w_dec = nn.Parameter(decoder)
        self.w_enc = nn.Parameter(decoder.T.clone())                            # (F, D): starts as the decoder's transpose
        self.b_enc = nn.Parameter(torch.zeros(n_features))
        self.b_pre = nn.Parameter(torch.zeros(n_inputs))

    def get_preactivations(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.b_pre) @ self.w_enc.T + self.b_enc                     # (B, F)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """The k largest pre-activations of each row, rectified; zero elsewhere. (B, D) -> (B, F)."""
        pre = self.get_preactivations(x)
        top = pre.topk(self.k, dim = 1)
        return torch.zeros_like(pre).scatter_(1, top.indices, F.relu(top.values))

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        return f @ self.w_dec.T + self.b_pre                                    # (B, F) -> (B, D)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.encode(x)
        return self.decode(f), f

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        self.w_dec.copy_(F.normalize(self.w_dec, dim = 0))


def train_sae(x: torch.Tensor, config: SaeConfig, device: torch.device) -> tuple[TopKSAE, dict[str, float]]:
    """Fit a TopK SAE on activations ``x`` (N, D), already on ``device``. Returns the model in eval mode and its last
    epoch's fraction of variance unexplained and share of dead features, both on the training activations."""
    if x.ndim != 2 or x.shape[1] != config.n_inputs:
        raise ValueError(f'expected activations of shape (N, {config.n_inputs}), got {tuple(x.shape)}')
    torch.manual_seed(config.seed)
    sae = TopKSAE(config.n_inputs, config.n_features, config.k).to(device)
    with torch.no_grad():
        sae.b_pre.copy_(x.mean(dim = 0))
    variance = float(x.var(dim = 0).sum())                                       # total variance, the loss's unit
    optimizer = torch.optim.Adam(sae.parameters(), lr = config.lr)
    generator = torch.Generator(device = 'cpu').manual_seed(config.seed)
    since_fired = torch.zeros(config.n_features, device = device)
    k_aux = min(config.n_features, max(2 * config.k, config.n_inputs // 2))
    fvu = dead_share = float('nan')
    for _ in range(config.epochs):
        order = torch.randperm(len(x), generator = generator).to(device)
        squared_error, n_seen = 0.0, 0
        for i in range(0, len(x), config.batch):
            batch = x[order[i:i + config.batch]]
            pre = sae.get_preactivations(batch)
            top = pre.topk(config.k, dim = 1)
            f = torch.zeros_like(pre).scatter_(1, top.indices, F.relu(top.values))
            residual = batch - sae.decode(f)
            loss = residual.pow(2).sum(dim = 1).mean() / variance
            dead = since_fired > DEAD_AFTER
            if dead.any():                                                       # dead features explain the residual
                aux = pre.masked_fill(~dead, -torch.inf).topk(min(k_aux, int(dead.sum())), dim = 1)
                f_aux = torch.zeros_like(pre).scatter_(1, aux.indices, F.relu(aux.values))
                aux_error = residual.detach() - f_aux @ sae.w_dec.T
                loss = loss + AUX_WEIGHT * aux_error.pow(2).sum(dim = 1).mean() / variance
            optimizer.zero_grad(set_to_none = True)
            loss.backward()
            optimizer.step()
            sae.normalize_decoder()
            fired = (f > 0).any(dim = 0)
            since_fired = torch.where(fired, torch.zeros_like(since_fired), since_fired + 1)
            squared_error += float(residual.detach().pow(2).sum())
            n_seen += len(batch)
        fvu = squared_error / n_seen / variance
        dead_share = float((since_fired > DEAD_AFTER).float().mean())
        if not torch.isfinite(torch.tensor(fvu)):
            raise FloatingPointError(f'SAE training diverged ({config})')
    return sae.eval(), {'fvu_fit': fvu, 'dead_share_fit': dead_share}


def save_sae(sae: TopKSAE, config: SaeConfig, path: Path) -> None:
    torch.save({'config': asdict(config), 'model': sae.state_dict()}, path)


def load_sae(path: Path) -> tuple[TopKSAE, SaeConfig]:
    state = torch.load(path, map_location = 'cpu', weights_only = True)
    config = SaeConfig(**state['config'])
    sae = TopKSAE(config.n_inputs, config.n_features, config.k)
    sae.load_state_dict(state['model'])
    return sae.eval(), config

"""Neural architecture and feature whitening utilities for ContentVAE."""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def whiten_features(features: np.ndarray, n_known: int, alpha: float = 10.0) -> np.ndarray:
    """ZCA/ridge-whiten item features using only known training items.

    Fitting mean and covariance strictly on ``features[:n_known]`` prevents
    data leakage from held-out cold-start items while transforming all items
    into the same whitened space.
    """
    f_tr = features[:n_known]
    mean = f_tr.mean(axis=0, keepdims=True)
    f_c = features - mean
    f_tr_c = f_c[:n_known]
    cov = f_tr_c.T @ f_tr_c + alpha * np.eye(f_tr_c.shape[1], dtype=np.float32)
    eigvals, eigvecs = np.linalg.eigh(cov)
    inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(np.maximum(eigvals, 1e-8))) @ eigvecs.T
    return (f_c @ inv_sqrt).astype(np.float32)


class ResidualContentTower(nn.Module):
    """Residual MLP projecting item content features into the latent space."""

    def __init__(self, feat_dim: int, latent_dim: int, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, latent_dim),
        )
        self.res = (
            nn.Linear(feat_dim, latent_dim, bias=False)
            if feat_dim != latent_dim
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.res(x)


class ContentVAENet(nn.Module):
    """Dual-stream content-aware Mult-VAE with cosine-scaled decoder and masked ID residual."""

    def __init__(
        self,
        n_known: int,
        feat_dim: int,
        latent: int = 200,
        hidden: int = 400,
        content_hidden: int = 256,
        input_dropout: float = 0.5,
        content_dropout: float = 0.2,
        init_scale: float = 12.0,
    ):
        super().__init__()
        self.n_known = n_known
        self.input_drop = nn.Dropout(input_dropout)
        self.enc_cf = nn.Linear(n_known, hidden)
        self.enc_content = nn.Linear(feat_dim, hidden)
        self.mu = nn.Linear(hidden, latent)
        self.logvar = nn.Linear(hidden, latent)

        # Zero-initialized collaborative residuals so training starts content-driven
        self.Q = nn.Parameter(torch.zeros(n_known, latent))
        self.bi = nn.Parameter(torch.zeros(n_known))

        self.content_tower = ResidualContentTower(
            feat_dim, latent, content_hidden, dropout=content_dropout
        )
        self.content_bias = nn.Linear(feat_dim, 1)
        self.log_scale = nn.Parameter(torch.tensor(math.log(init_scale)))

    def encode(self, x: torch.Tensor, f_known: torch.Tensor | None = None):
        x_norm = F.normalize(x, p=2, dim=-1)
        x_drop = self.input_drop(x_norm)
        h = self.enc_cf(x_drop)
        if f_known is not None:
            u_feat = F.normalize(x_drop @ f_known, p=2, dim=-1)
            h = h + self.enc_content(u_feat)
        h = torch.tanh(h)
        return self.mu(h), self.logvar(h)

    def item_params(self, features: torch.Tensor, mask: torch.Tensor):
        content_emb = self.content_tower(features)
        id_emb = torch.zeros_like(content_emb)
        known = slice(0, self.n_known)
        id_emb[known] = self.Q * mask[known].unsqueeze(-1)
        fused = content_emb + id_emb

        content_bias = self.content_bias(features).squeeze(-1)
        id_bias = torch.zeros_like(content_bias)
        id_bias[known] = self.bi * mask[known]
        bias = content_bias + id_bias
        return fused, bias

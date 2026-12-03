"""Cornac-compatible ContentVAE recommender.

PyTorch is imported lazily inside ``fit()`` (following Cornac's convention for its
PyTorch models), so importing this module does not require torch. Scoring after
training uses NumPy only.
"""

import math
import numpy as np

from cornac.exception import ScoreException
from cornac.models.recommender import Recommender

COLD_ALIGNS = ("warm_bridge", "content")


class ContentVAE(Recommender):
    """ContentVAE: Whitened residual content-aware variational autoencoder.

    Combines:
    - ZCA/ridge feature whitening fitted strictly on training items (zero cold-item leakage)
    - Dual-stream collaborative + content Mult-VAE with cosine-scaled decoder and KL annealing
    - Adaptive zero-diagonal collaborative-content linear bridge calibrated across warm and cold items

    Parameters
    ----------
    item_dropout : float
        Probability of dropping the collaborative ID residual during training.
        Use ``1.0`` for content-only (cold-start) mode.
    use_bridge : bool
        If True, combines the whitened Mult-VAE with an adaptive zero-diagonal
        collaborative-content linear bridge calibrated across warm and cold items.
    collab_lamb : float or None
        L2 regularization for the collaborative Gram matrix. If None, adapts
        automatically to ``1.5 * mean_item_degree`` (minimum 10.0).
        After ``fit``, ``set_collab_lamb`` rebuilds only this bridge.
    vae_weight : float
        Mixture weight on the standardized Mult-VAE score. Read again at
        ``score`` time, so ``set_score_weights`` can change it without refitting.
    content_weight : float
        Weight on the standardized content-ridge branch for warm items.
        Changing it rebuilds the warm-bridge calibration statistics.
    cold_align : {"warm_bridge", "content"}
        How unseen items are placed on the hybrid score scale.
        ``warm_bridge`` shifts their content score onto the warm-bridge mean
        and standard deviation. ``content`` uses the content-only mixture
        ``vae_weight * s_vae + (1 - vae_weight) * s_content`` for those items.
    max_collab_items : int
        Skip the dense item-item inverse when the training catalog is larger
        than this and score warm items with the content ridge instead.
        Interactions themselves stay sparse at any catalog size.

    References
    ----------
    * Ramagundam, S., & Karne, N. (2026). ContentVAE: Whitened Residual
      Content-Aware Variational Autoencoder for Warm-Start and Cold-Start
      Top-N Recommendation. Preprint.
      https://github.com/shashishekhar37/contentvae
    """

    def __init__(
        self,
        name="ContentVAE",
        latent_dim=200,
        hidden_dim=400,
        content_hidden=256,
        item_dropout=0.3,
        input_dropout=0.5,
        content_dropout=0.2,
        beta=0.2,
        n_epochs=50,
        batch_size=256,
        learning_rate=1e-3,
        weight_decay=1e-4,
        whiten_alpha=10.0,
        use_bridge=True,
        collab_lamb=None,
        vae_weight=0.30,
        content_weight=0.25,
        cold_align="warm_bridge",
        max_collab_items=20000,
        seed=None,
        verbose=False,
        device="cpu",
    ):
        super().__init__(name=name, trainable=True, verbose=verbose)
        if cold_align not in COLD_ALIGNS:
            raise ValueError(f"cold_align must be one of {COLD_ALIGNS}, got {cold_align!r}")
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.content_hidden = content_hidden
        self.item_dropout = item_dropout
        self.input_dropout = input_dropout
        self.content_dropout = content_dropout
        self.beta = beta
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.whiten_alpha = whiten_alpha
        self.use_bridge = use_bridge
        self.collab_lamb = collab_lamb
        self.vae_weight = vae_weight
        self.content_weight = content_weight
        self.cold_align = cold_align
        self.max_collab_items = int(max_collab_items)
        self.seed = seed
        self.device = device
        self.resolved_lamb = None

    def fit(self, train_set, val_set=None):
        import torch
        import torch.nn.functional as F

        from .network import ContentVAENet, whiten_features

        super().fit(train_set, val_set)
        if self.seed is not None:
            np.random.seed(self.seed)
            torch.manual_seed(self.seed)

        if train_set.item_feature is None:
            raise ValueError("ContentVAE requires an `item_feature` modality.")
        feats_raw = np.asarray(train_set.item_feature.features, dtype=np.float32)
        n_items = train_set.num_items
        if feats_raw.shape[0] < n_items:
            raise ValueError(
                f"item_feature has {feats_raw.shape[0]} rows, fewer than {n_items} training items."
            )
        # Align strictly to total_items for Cornac's Recommender.rank() compatibility
        feats_raw = feats_raw[: self.total_items]
        feats_w = whiten_features(feats_raw, n_items, alpha=self.whiten_alpha)

        self._F = torch.as_tensor(feats_w, device=self.device)
        self._F_known = self._F[:n_items]
        self._X = _binary_csr(train_set.csr_matrix)
        n_users = self._X.shape[0]

        self.net = ContentVAENet(
            n_known=n_items,
            feat_dim=feats_w.shape[1],
            latent=self.latent_dim,
            hidden=self.hidden_dim,
            content_hidden=self.content_hidden,
            input_dropout=self.input_dropout,
            content_dropout=self.content_dropout,
        ).to(self.device)

        opt = torch.optim.AdamW(
            self.net.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        total_steps = max(1, self.n_epochs * math.ceil(n_users / self.batch_size))
        anneal_steps = max(1, total_steps // 2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, self.n_epochs), eta_min=1e-5
        )

        step = 0
        for epoch in range(self.n_epochs):
            self.net.train()
            perm = torch.randperm(n_users)
            total = 0.0
            nb = 0
            for start in range(0, n_users, self.batch_size):
                step += 1
                anneal = min(1.0, step / anneal_steps) * self.beta
                idx = perm[start : start + self.batch_size]
                x = self._dense_users(idx.numpy())

                mu, logvar = self.net.encode(x, self._F_known)
                std = torch.exp(0.5 * logvar)
                z = mu + std * torch.randn_like(std)

                if self.item_dropout >= 1.0:
                    mask = torch.zeros(n_items, device=self.device)
                elif self.item_dropout <= 0.0:
                    mask = torch.ones(n_items, device=self.device)
                else:
                    mask = (
                        torch.rand(n_items, device=self.device) > self.item_dropout
                    ).float()

                e, b = self.net.item_params(self._F_known, mask)
                scale = self.net.log_scale.exp().clamp(max=50.0)
                scores = (
                    scale
                    * (F.normalize(z, p=2, dim=-1) @ F.normalize(e, p=2, dim=-1).T)
                    + b
                )
                log_probs = F.log_softmax(scores, dim=-1)
                recon = -(x * log_probs).sum(dim=-1).mean()
                kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1).mean()
                loss = recon + anneal * kl

                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item()
                nb += 1
            scheduler.step()
            if self.verbose and epoch % 10 == 0:
                print(f"epoch {epoch + 1} loss {total / max(nb, 1):.4f}")

        # Precompute evaluation representations in NumPy for fast scoring
        self.net.eval()
        with torch.no_grad():
            eval_mask = torch.zeros(self._F.shape[0], device=self.device)
            if self.item_dropout < 1.0:
                eval_mask[:n_items] = 1.0
            e_all, b_all = self.net.item_params(self._F, eval_mask)
            scale = float(self.net.log_scale.exp().clamp(max=50.0).item())
            self._E = F.normalize(e_all, p=2, dim=-1)
            self._B = b_all
            self._E_np = self._E.cpu().numpy()
            self._B_np = self._B.cpu().numpy()

            z_chunks = []
            for start in range(0, n_users, 512):
                batch = self._dense_users(slice(start, start + 512))
                m, _ = self.net.encode(batch, self._F_known)
                z_chunks.append((F.normalize(m, p=2, dim=-1) * scale).cpu().numpy())
            self._Z_np = np.concatenate(z_chunks, axis=0)

        self._Fw_tr = feats_w[:n_items]
        self._Fw_all = feats_w
        if self.use_bridge:
            # (users, feature dim). Sparse on the user-item side.
            self._U_fw = np.asarray(self._X @ self._Fw_tr, dtype=np.float32)
            self._K_warm_diag = np.sum(self._Fw_tr * self._Fw_tr, axis=1)
            self._build_cf_bridge()
            self._refresh_bridge_stats()
        else:
            self._B_cf = None
        return self

    def set_collab_lamb(self, collab_lamb):
        """Rebuild the item-item bridge at a new λ without retraining the VAE.

        ``collab_lamb=None`` restores the degree-scaled rule. Content-only
        models (``item_dropout >= 1``) have no collaborative bridge.
        """
        self._check_bridge_ready()
        self.collab_lamb = collab_lamb
        self._build_cf_bridge()
        self._refresh_bridge_stats()
        return self

    def set_score_weights(self, vae_weight=None, content_weight=None):
        """Update mixture weights used at score time.

        ``vae_weight`` is applied when scoring. ``content_weight`` also
        rescales the warm-bridge calibration computed in ``fit``.
        """
        self._check_bridge_ready()
        if vae_weight is not None:
            self.vae_weight = float(vae_weight)
        if content_weight is not None:
            self.content_weight = float(content_weight)
            if self.use_bridge:
                self._refresh_bridge_stats()
        return self

    def set_cold_align(self, cold_align):
        """Switch the unseen-item score alignment without refitting."""
        if cold_align not in COLD_ALIGNS:
            raise ValueError(f"cold_align must be one of {COLD_ALIGNS}, got {cold_align!r}")
        self.cold_align = cold_align
        return self

    def _check_bridge_ready(self):
        if not hasattr(self, "_X"):
            raise RuntimeError("Call fit() before updating the collaborative bridge or mixture weights.")

    def _dense_users(self, user_index):
        import torch

        block = self._X[user_index]
        dense = np.asarray(block.toarray(), dtype=np.float32)
        return torch.as_tensor(dense, device=self.device)

    def _build_cf_bridge(self):
        """Closed-form zero-diagonal item-item weights from a sparse Gram matrix."""
        self._B_cf = None
        self.resolved_lamb = None
        if (not self.use_bridge) or self.item_dropout >= 1.0:
            return
        n_items = self._X.shape[1]
        if n_items > self.max_collab_items:
            return
        gram = np.asarray((self._X.T @ self._X).toarray(), dtype=np.float64)
        degrees = np.diag(gram).copy()
        lamb = (
            float(self.collab_lamb)
            if self.collab_lamb is not None
            else max(10.0, 1.5 * float(np.mean(degrees)))
        )
        self.resolved_lamb = lamb
        gram[np.diag_indices_from(gram)] += lamb
        precision = np.linalg.inv(gram)
        weights = -precision / np.diag(precision)[None, :]
        np.fill_diagonal(weights, 0.0)
        self._B_cf = weights.astype(np.float32)

    def _refresh_bridge_stats(self):
        if not self.use_bridge:
            return
        n_users = self._X.shape[0]
        n_items = self.num_items
        s_n = min(n_users, 512)
        x_sample = np.asarray(self._X[:s_n].toarray(), dtype=np.float32)
        fw_tr = self._Fw_tr
        vae_s = self._Z_np[:s_n] @ self._E_np[:n_items].T + self._B_np[:n_items]
        self._vae_std = float(np.std(vae_s) + 1e-8)
        cr_s = self._U_fw[:s_n] @ fw_tr.T - x_sample * self._K_warm_diag[None, :]
        self._cr_std = float(np.std(cr_s) + 1e-8)

        if self._B_cf is None:
            return
        cf_s = x_sample @ self._B_cf
        self._cf_std = float(np.std(cf_s) + 1e-8)
        warm_bridge = cf_s / self._cf_std + self.content_weight * (cr_s / self._cr_std)
        self._warm_bridge_mean = float(np.mean(warm_bridge))
        self._warm_bridge_std = float(np.std(warm_bridge) + 1e-8)
        if self._Fw_all.shape[0] > n_items:
            cold_s = self._U_fw[:s_n] @ self._Fw_all[n_items:].T
            self._cold_mean = float(np.mean(cold_s))
            self._cold_std = float(np.std(cold_s) + 1e-8)
        else:
            self._cold_mean = 0.0
            self._cold_std = 1.0

    def _user_interactions(self, user_idx):
        row = self._X.getrow(int(user_idx))
        return np.asarray(row.toarray(), dtype=np.float32).ravel()

    def _blend(self, s_vae, x_u, s_cr):
        """Mix VAE, collaborative, and content scores for one user."""
        n_known = self.num_items
        s_out = self.vae_weight * (s_vae / self._vae_std)
        if self._B_cf is None:
            s_out = s_out + (1.0 - self.vae_weight) * (s_cr / self._cr_std)
            return s_out

        s_cf = x_u @ self._B_cf
        s_out[:n_known] = s_out[:n_known] + s_cf / self._cf_std + self.content_weight * (
            s_cr[:n_known] / self._cr_std
        )
        if s_out.shape[0] > n_known:
            s_out[n_known:] = s_out[n_known:] + self._cold_term(s_cr[n_known:])
        return s_out

    def _cold_term(self, s_cr_cold):
        if self.cold_align == "content":
            return (1.0 - self.vae_weight) * (s_cr_cold / self._cr_std)
        return (s_cr_cold - self._cold_mean) / self._cold_std * self._warm_bridge_std + self._warm_bridge_mean

    def _content_profile(self, user_idx, x_u):
        s_cr = self._Fw_all @ self._U_fw[user_idx]
        # x_u is 0/1, so the warm-item self-interaction penalty is K_ii on observed items.
        observed = np.flatnonzero(x_u)
        if observed.size:
            s_cr[observed] = s_cr[observed] - self._K_warm_diag[observed]
        return s_cr

    def score(self, user_idx, item_idx=None):
        if self.is_unknown_user(user_idx):
            raise ScoreException(f"Can't make score prediction for (user_id={user_idx})")
        if item_idx is not None and (item_idx < 0 or item_idx >= self._E_np.shape[0]):
            raise ScoreException(f"Can't make score prediction for (item_id={item_idx})")

        z = self._Z_np[user_idx]
        if not self.use_bridge:
            if item_idx is None:
                return self._E_np @ z + self._B_np
            return float(self._E_np[item_idx] @ z + self._B_np[item_idx])

        if item_idx is None:
            s_vae = self._E_np @ z + self._B_np
            x_u = self._user_interactions(user_idx)
            s_cr = self._content_profile(user_idx, x_u)
            return self._blend(s_vae, x_u, s_cr)

        s_vae_i = float(self._E_np[item_idx] @ z + self._B_np[item_idx])
        x_u = self._user_interactions(user_idx)
        s_cr_i = float(self._Fw_all[item_idx] @ self._U_fw[user_idx])
        if item_idx < self.num_items and x_u[item_idx] != 0.0:
            s_cr_i -= float(x_u[item_idx] * self._K_warm_diag[item_idx])
        val = self.vae_weight * (s_vae_i / self._vae_std)
        if self._B_cf is None:
            val += (1.0 - self.vae_weight) * (s_cr_i / self._cr_std)
        elif item_idx < self.num_items:
            s_cf_i = float(x_u @ self._B_cf[:, item_idx])
            val += s_cf_i / self._cf_std + self.content_weight * (s_cr_i / self._cr_std)
        else:
            val += float(self._cold_term(np.asarray(s_cr_i, dtype=np.float32)))
        return float(val)


def _binary_csr(matrix):
    """0/1 CSR copy of a Cornac interaction matrix, without densifying it."""
    from scipy import sparse

    matrix = sparse.csr_matrix(matrix).astype(np.float32)
    matrix = matrix.copy()
    matrix.data = np.where(matrix.data > 0.0, np.float32(1.0), np.float32(0.0))
    matrix.eliminate_zeros()
    return matrix

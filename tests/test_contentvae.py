"""Unit tests for the ContentVAE package."""

import tempfile
import unittest

import cornac
from cornac.data import FeatureModality
from cornac.eval_methods import BaseMethod, RatioSplit
from cornac.exception import ScoreException
from cornac.metrics import NDCG, Recall
import numpy as np

from contentvae import ContentVAE
from contentvae.network import whiten_features


def _make_synthetic_dataset(n_users=40, n_items=30, feat_dim=16, seed=0):
    """Build a structured synthetic implicit-feedback dataset with content features."""
    rng = np.random.default_rng(seed)
    item_feats = rng.normal(size=(n_items, feat_dim)).astype(np.float32)
    item_feats /= np.linalg.norm(item_feats, axis=1, keepdims=True) + 1e-8
    user_prefs = rng.normal(size=(n_users, feat_dim)).astype(np.float32)
    logits = user_prefs @ item_feats.T

    triples = []
    for u in range(n_users):
        top_items = np.argsort(logits[u])[-6:]
        for i in top_items:
            triples.append((f"u{u}", f"i{i}", 1.0))

    item_ids = [f"i{i}" for i in range(n_items)]
    return triples, item_feats, item_ids


class TestContentVAE(unittest.TestCase):
    def setUp(self):
        self.triples, self.feats, self.item_ids = _make_synthetic_dataset()

    def test_whiten_features_no_cold_leakage(self):
        """Modifying unseen cold items must not affect whitened training item features."""
        n_known = 20
        w1 = whiten_features(self.feats.copy(), n_known=n_known, alpha=5.0)
        perturbed = self.feats.copy()
        perturbed[n_known:] *= 50.0
        perturbed[n_known:] += 10.0
        w2 = whiten_features(perturbed, n_known=n_known, alpha=5.0)
        np.testing.assert_allclose(w1[:n_known], w2[:n_known], atol=1e-6)

    def test_warm_start_experiment_and_score_parity(self):
        rs = RatioSplit(
            data=self.triples,
            test_size=0.2,
            seed=42,
            item_feature=FeatureModality(features=self.feats, ids=self.item_ids),
            verbose=False,
        )
        models = [
            ContentVAE(
                name="hybrid",
                latent_dim=16,
                hidden_dim=32,
                content_hidden=16,
                n_epochs=5,
                batch_size=16,
                item_dropout=0.3,
                seed=42,
            ),
            ContentVAE(
                name="content_only",
                latent_dim=16,
                hidden_dim=32,
                content_hidden=16,
                n_epochs=5,
                batch_size=16,
                item_dropout=1.0,
                vae_weight=0.5,
                seed=42,
            ),
            ContentVAE(
                name="no_bridge",
                latent_dim=16,
                hidden_dim=32,
                content_hidden=16,
                n_epochs=5,
                batch_size=16,
                use_bridge=False,
                seed=42,
            ),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            exp = cornac.Experiment(
                eval_method=rs,
                models=models,
                metrics=[NDCG(k=10), Recall(k=10)],
                verbose=False,
                save_dir=tmpdir,
            )
            exp.run()

        self.assertEqual(len(exp.result), 3)
        for model in models:
            all_scores = model.score(0)
            self.assertEqual(all_scores.shape[0], model.total_items)
            self.assertTrue(np.all(np.isfinite(all_scores)))
            for item_idx in [0, model.num_items // 2, model.total_items - 1]:
                single = model.score(0, item_idx)
                self.assertAlmostEqual(single, float(all_scores[item_idx]), places=5)

    def test_cold_start_unseen_item_scoring(self):
        cold_ids = {f"i{i}" for i in range(24, 30)}
        train_data = [(u, i, r) for u, i, r in self.triples if i not in cold_ids]
        train_users = {u for u, _, _ in train_data}
        test_data = [
            (u, i, r) for u, i, r in self.triples if i in cold_ids and u in train_users
        ]
        cold_eval = BaseMethod.from_splits(
            train_data=train_data,
            test_data=test_data,
            exclude_unknowns=False,
            item_feature=FeatureModality(features=self.feats, ids=self.item_ids),
            verbose=False,
        )
        for mode, dropout in [("hybrid", 0.3), ("content", 1.0)]:
            model = ContentVAE(
                name=mode,
                latent_dim=16,
                hidden_dim=32,
                content_hidden=16,
                n_epochs=5,
                batch_size=16,
                item_dropout=dropout,
                seed=42,
            )
            model.fit(cold_eval.train_set)
            self.assertGreater(model.total_items, model.num_items)

            vec = model.score(0)
            self.assertEqual(vec.shape[0], model.total_items)
            self.assertTrue(np.all(np.isfinite(vec)))

            cold_idx = model.num_items  # first unseen item
            self.assertAlmostEqual(model.score(0, cold_idx), float(vec[cold_idx]), places=5)

    def test_seed_determinism(self):
        rs = RatioSplit(
            data=self.triples,
            test_size=0.2,
            seed=42,
            item_feature=FeatureModality(features=self.feats, ids=self.item_ids),
            verbose=False,
        )
        m1 = ContentVAE(latent_dim=16, hidden_dim=32, content_hidden=16, n_epochs=5, seed=123)
        m2 = ContentVAE(latent_dim=16, hidden_dim=32, content_hidden=16, n_epochs=5, seed=123)
        m1.fit(rs.train_set)
        m2.fit(rs.train_set)
        np.testing.assert_allclose(m1.score(0), m2.score(0), atol=1e-6)

    def test_import_does_not_require_torch(self):
        """Importing and constructing ContentVAE must not load torch (Cornac lazy-import convention)."""
        import subprocess
        import sys

        code = (
            "import sys, contentvae; contentvae.ContentVAE(); "
            "assert 'torch' not in sys.modules, 'torch imported eagerly'"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_validation_and_exceptions(self):
        rs_no_feat = RatioSplit(data=self.triples, test_size=0.2, seed=42, verbose=False)
        model = ContentVAE(latent_dim=8, hidden_dim=16, n_epochs=2, seed=42)
        with self.assertRaises(ValueError):
            model.fit(rs_no_feat.train_set)

        rs = RatioSplit(
            data=self.triples,
            test_size=0.2,
            seed=42,
            item_feature=FeatureModality(features=self.feats, ids=self.item_ids),
            verbose=False,
        )
        model.fit(rs.train_set)
        with self.assertRaises(ScoreException):
            model.score(99999)
        with self.assertRaises(ScoreException):
            model.score(0, 99999)

    def _fit_small(self, **kwargs):
        rs = RatioSplit(
            data=self.triples,
            test_size=0.2,
            seed=42,
            item_feature=FeatureModality(features=self.feats, ids=self.item_ids),
            verbose=False,
        )
        params = dict(
            latent_dim=8,
            hidden_dim=16,
            content_hidden=8,
            n_epochs=3,
            batch_size=16,
            seed=42,
        )
        params.update(kwargs)
        model = ContentVAE(**params)
        model.fit(rs.train_set)
        return model

    def test_collab_lamb_rebuild_roundtrip(self):
        model = self._fit_small()
        baseline = model.score(0).copy()
        lamb = model.resolved_lamb
        self.assertIsNotNone(model._B_cf)
        model.set_collab_lamb(lamb * 20.0)
        self.assertFalse(np.allclose(baseline, model.score(0), atol=1e-5))
        model.set_collab_lamb(lamb)
        np.testing.assert_allclose(baseline, model.score(0), atol=1e-5)

    def test_score_weights_apply_without_refit(self):
        model = self._fit_small()
        baseline = model.score(0).copy()
        model.set_score_weights(vae_weight=0.0, content_weight=0.0)
        self.assertFalse(np.allclose(baseline, model.score(0), atol=1e-5))
        model.set_score_weights(vae_weight=0.30, content_weight=0.25)
        np.testing.assert_allclose(baseline, model.score(0), atol=1e-5)

    def test_large_catalog_skips_collaborative_inverse(self):
        model = self._fit_small(max_collab_items=1)
        self.assertIsNone(model._B_cf)
        scores = model.score(0)
        self.assertEqual(scores.shape[0], model.total_items)
        self.assertTrue(np.all(np.isfinite(scores)))
        self.assertAlmostEqual(model.score(0, 0), float(scores[0]), places=5)

    def test_cold_align_content_keeps_score_parity(self):
        cold_ids = {f"i{i}" for i in range(24, 30)}
        train_data = [(u, i, r) for u, i, r in self.triples if i not in cold_ids]
        train_users = {u for u, _, _ in train_data}
        test_data = [(u, i, r) for u, i, r in self.triples if i in cold_ids and u in train_users]
        cold_eval = BaseMethod.from_splits(
            train_data=train_data,
            test_data=test_data,
            exclude_unknowns=False,
            item_feature=FeatureModality(features=self.feats, ids=self.item_ids),
            verbose=False,
        )
        model = ContentVAE(
            latent_dim=8,
            hidden_dim=16,
            content_hidden=8,
            n_epochs=3,
            batch_size=16,
            seed=42,
            cold_align="content",
        )
        model.fit(cold_eval.train_set)
        self.assertGreater(model.total_items, model.num_items)
        aligned = model.score(0).copy()
        model.set_cold_align("warm_bridge")
        shifted = model.score(0)
        self.assertFalse(np.allclose(aligned[model.num_items :], shifted[model.num_items :], atol=1e-6))
        np.testing.assert_allclose(aligned[: model.num_items], shifted[: model.num_items], atol=1e-5)
        model.set_cold_align("content")
        cold_idx = model.num_items
        self.assertAlmostEqual(model.score(0, cold_idx), float(aligned[cold_idx]), places=5)


if __name__ == "__main__":
    unittest.main()

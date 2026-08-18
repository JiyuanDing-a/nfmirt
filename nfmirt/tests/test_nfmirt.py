"""Unit tests for the NFMIRT package."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from nfmirt import PosLinear, Net, NIRT, NFMIRT
from nfmirt.data import (
    QMatrixGenerator,
    build_data_loaders,
    item_mapping_from_frame,
    parse_knowledge_codes,
    simulate_data,
    split_response_data,
    transform,
)


class TestPosLinear(unittest.TestCase):
    """Tests for the PosLinear layer."""

    def test_forward_shape(self):
        layer = PosLinear(5, 1)
        x = torch.randn(3, 5)
        out = layer(x)
        self.assertEqual(out.shape, (3, 1))

    def test_weights_nonnegative(self):
        layer = PosLinear(3, 2)
        with torch.no_grad():
            layer.weight.copy_(
                torch.tensor([[-1.0, 0.5, 2.0], [0.3, -0.7, 1.0]])
            )
        x = torch.ones(1, 3)
        layer(x)
        effective_w = layer.effective_weight()
        self.assertTrue((effective_w >= 0).all())


class TestQMatrixGenerator(unittest.TestCase):
    """Tests for QMatrixGenerator."""

    def test_independent(self):
        gen = QMatrixGenerator(30, 3, "Ind")
        Q = gen.generate()
        self.assertEqual(Q.shape, (30, 3))
        self.assertEqual(Q.sum(), 30)

    def test_mixed(self):
        gen = QMatrixGenerator(30, 3, "Mix")
        Q = gen.generate()
        self.assertEqual(Q.shape, (30, 3))

    def test_between(self):
        gen = QMatrixGenerator(30, 3, "Bet")
        Q = gen.generate()
        self.assertEqual(Q.shape, (30, 3))

    def test_independent_supports_arbitrary_item_count(self):
        Q = QMatrixGenerator(20, 3, "Ind").generate()
        self.assertTrue((Q.sum(axis=0) > 0).all())
        self.assertTrue((Q.sum(axis=1) == 1).all())

    def test_unsupported_fixed_design_raises(self):
        with self.assertRaises(ValueError):
            QMatrixGenerator(20, 3, "Mix").generate()

    def test_to_dataframe(self):
        gen = QMatrixGenerator(30, 3, "Ind")
        df = gen.to_dataframe()
        self.assertEqual(len(df), 30)
        self.assertIn('item_id', df.columns)
        self.assertIn('knowledge_code', df.columns)


class TestSimulateData(unittest.TestCase):
    """Tests for the simulate_data function."""

    def test_output_shapes(self):
        data = simulate_data(
            n_students=100, n_items=30, n_dims=3,
            design="Ind", cor=0.0, skew=0.0,
            random_type="non", seed=42,
        )
        self.assertEqual(data['y'].shape, (100, 30))
        self.assertEqual(data['theta'].shape, (100, 3))
        self.assertEqual(len(data['diff']), 30)
        self.assertEqual(data['Qmatrix'].shape, (30, 3))
        self.assertEqual(len(data['train']), 100 * 30)

    def test_no_zero_variance(self):
        data = simulate_data(
            n_students=200, n_items=30, n_dims=3,
            design="Mix", cor=0.0, skew=0.0,
            random_type="non", seed=123,
        )
        item_vars = data['y'].var(axis=0)
        self.assertTrue((item_vars > 0).all(),
                        f"Zero-variance items: {np.where(item_vars == 0)[0]}")

    def test_random_types(self):
        for rtype in ["non", "r_theta", "r_P", "r_all"]:
            data = simulate_data(
                n_students=50, n_items=20, n_dims=3,
                design="Ind", cor=0.0, skew=0.0,
                random_type=rtype, seed=42,
            )
            self.assertIn('params', data)

    def test_skew_parameter_changes_ability_marginals(self):
        normal_data = simulate_data(100, 20, 3, design="Ind", skew=0, seed=42)
        skewed_data = simulate_data(100, 20, 3, design="Ind", skew=3, seed=42)
        self.assertFalse(np.allclose(normal_data["theta"], skewed_data["theta"]))


class TestTransform(unittest.TestCase):
    """Tests for the transform / DataLoader builder."""

    def test_basic(self):
        user = np.array([1, 2, 1])
        item = np.array([1, 1, 2])
        item2knowledge = {1: [1], 2: [2]}
        score = np.array([1.0, 0.0, 1.0])
        loader = transform(user, item, item2knowledge, score, batch_size=2, knowledge_n=2)
        batches = list(loader)
        self.assertTrue(len(batches) >= 1)

    def test_invalid_knowledge_code_raises(self):
        with self.assertRaises(ValueError):
            parse_knowledge_codes("[0, 2]", knowledge_n=2)

    def test_loader_builder_rejects_duplicate_pairs(self):
        responses = pd.DataFrame(
            {
                "user_id": [1, 1, 1],
                "item_id": [1, 1, 2],
                "score": [0, 1, 1],
            }
        )
        q_frame = pd.DataFrame(
            {"item_id": [1, 2], "knowledge_code": ["[1]", "[2]"]}
        )
        with self.assertRaises(ValueError):
            build_data_loaders(responses, q_frame, 2)

    def test_split_retains_students_and_items(self):
        responses = pd.DataFrame(
            {
                "user_id": np.repeat([1, 2, 3], 3),
                "item_id": np.tile([1, 2, 3], 3),
                "score": [0, 1, 0, 1, 0, 1, 0, 1, 1],
            }
        )
        train, validation = split_response_data(
            responses, validation_fraction=0.33, seed=42
        )
        self.assertEqual(set(train["user_id"]), {1, 2, 3})
        self.assertEqual(set(train["item_id"]), {1, 2, 3})
        self.assertGreater(len(validation), 0)


class TestNet(unittest.TestCase):
    """Tests for the monotonic neural response module."""

    def setUp(self):
        self.net = Net(knowledge_n=3, exer_n=30, student_n=100)

    def test_forward_shape(self):
        user_id = torch.tensor([0, 1])
        exer_id = torch.tensor([0, 1])
        kn_emb = torch.tensor([[1., 0., 0.], [0., 1., 0.]])
        out = self.net(user_id, exer_id, kn_emb)
        self.assertEqual(out.shape, (2,))

    def test_output_range(self):
        user_id = torch.randint(0, 100, (10,))
        exer_id = torch.randint(0, 30, (10,))
        kn_emb = torch.eye(3).repeat(4, 1)[:10]
        out = self.net(user_id, exer_id, kn_emb)
        self.assertTrue((out >= 0).all() and (out <= 1).all())

    def test_probability_api_matches_forward(self):
        user_id = torch.tensor([0, 1])
        item_id = torch.tensor([0, 1])
        q = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        self.assertTrue(
            torch.allclose(
                self.net(user_id, item_id, q),
                self.net.get_P(user_id, item_id, q),
            )
        )

    def test_reported_difficulty_is_effective_difficulty(self):
        item_id = torch.tensor([0, 1])
        self.assertTrue(
            torch.allclose(
                self.net.get_exer_status(item_id),
                self.net.effective_difficulty(item_id),
            )
        )


class TestNIRT(unittest.TestCase):
    """Tests for the NIRT (basic) model."""

    def setUp(self):
        data = simulate_data(
            n_students=100, n_items=20, n_dims=3,
            design="Ind", cor=0.0, random_type="non", seed=42,
        )
        self.item2knowledge = item_mapping_from_frame(data['Q'], 3)

        self.loader, self.validation_loader = build_data_loaders(
            data["train"], data["Q"], 3, batch_size=32, seed=42
        )
        self.nirt = NIRT(knowledge_n=3, exer_n=20, student_n=100)

    def test_init(self):
        self.assertIsNotNone(self.nirt.nirt_net)

    def test_train(self):
        with TemporaryDirectory() as temp_dir:
            best_epoch = self.nirt.train(
                self.loader,
                self.validation_loader,
                user_n=100,
                k=3,
                epoch=2,
                device="cpu",
                patience=5,
                model_dir=Path(temp_dir) / "model",
                result_dir=Path(temp_dir) / "result",
                verbose=False,
            )
            self.assertGreater(best_epoch, 0)
            self.assertTrue(self.nirt.checkpoint_path_.is_file())

    def test_get_alpha_shape(self):
        alpha = self.nirt.get_alpha(100)
        self.assertEqual(len(alpha), 100)
        first_key = list(alpha.keys())[0]
        self.assertIsInstance(alpha[first_key], list)

    def test_get_exer_shape(self):
        d = self.nirt.get_exer(20)
        self.assertEqual(len(d), 20)

    def test_model_namespaces_are_distinct(self):
        self.assertNotEqual(NIRT.model_name, NFMIRT.model_name)

    def test_get_nn_layer_params(self):
        params = self.nirt.get_nn_layer_params()
        expected_keys = [
            'prednet_full3_weight', 'prednet_full3_bias',
            'prednet_full33_weight', 'prednet_full33_bias',
            'prednet_full333_weight', 'prednet_full333_bias',
        ]
        for key in expected_keys:
            self.assertIn(key, params)


class TestNFMIRT(unittest.TestCase):
    """Tests for the NFMIRT (regularized) model."""

    def setUp(self):
        data = simulate_data(
            n_students=50, n_items=15, n_dims=3,
            design="Ind", cor=0.0, random_type="non", seed=42,
        )
        self.item2knowledge = item_mapping_from_frame(data['Q'], 3)

        self.loader, self.validation_loader = build_data_loaders(
            data["train"], data["Q"], 3, batch_size=32, seed=42
        )
        self.nfmirt = NFMIRT(knowledge_n=3, exer_n=15, student_n=50)

    def test_train(self):
        with TemporaryDirectory() as temp_dir:
            best_epoch = self.nfmirt.train(
                self.loader,
                self.validation_loader,
                user_n=50,
                k=3,
                epoch=2,
                device="cpu",
                patience=5,
                model_dir=Path(temp_dir) / "model",
                result_dir=Path(temp_dir) / "result",
                verbose=False,
            )
            self.assertGreater(best_epoch, 0)
            self.assertTrue(self.nfmirt.checkpoint_path_.is_file())

    def test_get_alpha(self):
        alpha = self.nfmirt.get_alpha(50)
        self.assertEqual(len(alpha), 50)

    def test_get_exer(self):
        d = self.nfmirt.get_exer(15)
        self.assertEqual(len(d), 15)


if __name__ == "__main__":
    unittest.main()

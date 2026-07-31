"""Unit tests for the NFMIRT package."""

import os
import sys
import unittest
import numpy as np
import torch
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from nfmirt import PosLinear, Net, NIRT, NFMIRT
from nfmirt.data import QMatrixGenerator, simulate_data, transform


class TestPosLinear(unittest.TestCase):
    """Tests for the PosLinear layer."""

    def test_forward_shape(self):
        layer = PosLinear(5, 1)
        x = torch.randn(3, 5)
        out = layer(x)
        self.assertEqual(out.shape, (3, 1))

    def test_weights_nonnegative(self):
        layer = PosLinear(3, 2)
        layer.weight.data = torch.tensor([[-1.0, 0.5, 2.0], [0.3, -0.7, 1.0]])
        x = torch.ones(1, 3)
        out = layer(x)
        effective_w = 2 * torch.relu(-layer.weight) + layer.weight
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


class TestNet(unittest.TestCase):
    """Tests for the Net (G-DINA) module."""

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


class TestNIRT(unittest.TestCase):
    """Tests for the NIRT (basic) model."""

    def setUp(self):
        data = simulate_data(
            n_students=100, n_items=20, n_dims=3,
            design="Ind", cor=0.0, random_type="non", seed=42,
        )
        self.data = data

        self.item2knowledge = {}
        for _, row in data['Q'].iterrows():
            self.item2knowledge[row['item_id']] = list(eval(row['knowledge_code']))

        self.loader = transform(
            data['train']['user_id'].values,
            data['train']['item_id'].values,
            self.item2knowledge,
            data['train']['score'].values,
            batch_size=32, knowledge_n=3,
        )
        self.nirt = NIRT(knowledge_n=3, exer_n=20, student_n=100)

    def test_init(self):
        self.assertIsNotNone(self.nirt.nirt_net)

    def test_train(self):
        best_epoch = self.nirt.train(
            self.loader, self.loader, user_n=100, k=3,
            epoch=2, device="cpu", patience=5,
            model_dir="tests/_test_model",
            result_dir="tests/_test_result",
            verbose=False,
        )
        self.assertGreater(best_epoch, 0)

    def test_get_alpha_shape(self):
        alpha = self.nirt.get_alpha(100)
        self.assertEqual(len(alpha), 100)
        first_key = list(alpha.keys())[0]
        self.assertIsInstance(alpha[first_key], list)

    def test_get_exer_shape(self):
        d = self.nirt.get_exer(20)
        self.assertEqual(len(d), 20)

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
        self.data = data

        self.item2knowledge = {}
        for _, row in data['Q'].iterrows():
            self.item2knowledge[row['item_id']] = list(eval(row['knowledge_code']))

        self.loader = transform(
            data['train']['user_id'].values,
            data['train']['item_id'].values,
            self.item2knowledge,
            data['train']['score'].values,
            batch_size=32, knowledge_n=3,
        )
        self.nfmirt = NFMIRT(knowledge_n=3, exer_n=15, student_n=50)

    def test_train(self):
        best_epoch = self.nfmirt.train(
            self.loader, self.loader, user_n=50, k=3,
            epoch=2, device="cpu", patience=5,
            model_dir="tests/_test_model",
            result_dir="tests/_test_result",
            verbose=False,
        )
        self.assertGreater(best_epoch, 0)

    def test_get_alpha(self):
        alpha = self.nfmirt.get_alpha(50)
        self.assertEqual(len(alpha), 50)

    def test_get_exer(self):
        d = self.nfmirt.get_exer(15)
        self.assertEqual(len(d), 15)


if __name__ == "__main__":
    unittest.main()

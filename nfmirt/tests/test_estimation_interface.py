"""Tests for the common estimator input and naming contract."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from nfmirt.estimation.data import load_estimation_data, to_long_responses, to_q_mapping
from nfmirt.estimation.registry import SUPPORTED_METHODS, canonical_method_name


class TestEstimatorRegistry(unittest.TestCase):
    """Verify the five manuscript method names and accepted aliases."""

    def test_supported_methods(self):
        self.assertEqual(
            SUPPORTED_METHODS,
            ("EM", "QMCEM", "JML", "VAE-MIRT", "NFMIRT"),
        )

    def test_method_aliases(self):
        self.assertEqual(canonical_method_name("vae_mirt"), "VAE-MIRT")
        self.assertEqual(canonical_method_name("jmle"), "JML")


class TestEstimatorData(unittest.TestCase):
    """Verify matrix validation and conversion to the NFMIRT long format."""

    def test_matrix_loading_and_conversion(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            response_path = root / "responses.csv"
            q_path = root / "q_matrix.csv"
            pd.DataFrame([[1, 0, 1], [0, 1, 1]]).to_csv(response_path, index=False)
            pd.DataFrame([[1, 0], [0, 1], [1, 1]]).to_csv(q_path, index=False)

            data = load_estimation_data(response_path, q_path)
            self.assertEqual((data.n_students, data.n_items, data.n_dimensions), (2, 3, 2))
            self.assertEqual(len(to_long_responses(data)), 6)
            self.assertEqual(to_q_mapping(data).loc[2, "knowledge_code"], "[1, 2]")

    def test_empty_q_row_is_rejected(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            response_path = root / "responses.csv"
            q_path = root / "q_matrix.csv"
            pd.DataFrame([[1, 0], [0, 1]]).to_csv(response_path, index=False)
            pd.DataFrame([[1, 0], [0, 0]]).to_csv(q_path, index=False)

            with self.assertRaises(ValueError):
                load_estimation_data(response_path, q_path)


if __name__ == "__main__":
    unittest.main()

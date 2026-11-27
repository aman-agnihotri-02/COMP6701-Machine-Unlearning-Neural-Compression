import gzip
import tempfile
import unittest
from pathlib import Path

import jax
import numpy as np

from src.config import load_config
from src.data import forget_indices, parse_idx, retain_indices, split_indices
from src.model import encode, init_params, load_params, reconstruct, save_params


class TestData(unittest.TestCase):
    def test_parse_idx_synthetic(self):
        arr = np.random.default_rng(0).integers(0, 256, size=(5, 28, 28), dtype=np.uint8)
        header = bytes([0, 0, 0x08, 3]) + b"".join(int(d).to_bytes(4, "big") for d in arr.shape)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.gz"
            with gzip.open(path, "wb") as f:
                f.write(header + arr.tobytes())
            np.testing.assert_array_equal(parse_idx(path), arr)

    def test_fixed_split(self):
        cfg = load_config()
        train_idx, val_idx = split_indices(cfg)
        self.assertEqual((len(train_idx), len(val_idx)), (50000, 10000))
        self.assertEqual(np.intersect1d(train_idx, val_idx).size, 0)
        self.assertEqual(len(np.union1d(train_idx, val_idx)), 60000)
        np.testing.assert_array_equal(split_indices(cfg)[0], train_idx)  # stable across calls

    def test_forget_retain_partition(self):
        for n_forget in (500, 2500, 5000, 10000):
            f1 = forget_indices(50000, n_forget, 1)
            r1 = retain_indices(50000, f1)
            self.assertEqual(len(f1), n_forget)
            self.assertEqual(np.intersect1d(f1, r1).size, 0)
            self.assertEqual(len(f1) + len(r1), 50000)
            np.testing.assert_array_equal(forget_indices(50000, n_forget, 1), f1)  # deterministic
            self.assertFalse(np.array_equal(forget_indices(50000, n_forget, 2), f1))  # seed matters


class TestModel(unittest.TestCase):
    def test_shapes_init_and_roundtrip(self):
        sizes = [784, 256, 32, 256, 784]
        params = init_params(jax.random.PRNGKey(0), sizes)
        for layer, fan_in in zip(params, sizes[:-1]):
            self.assertTrue((np.asarray(layer["b"]) == 0).all())
            self.assertAlmostEqual(float(np.std(np.asarray(layer["W"]))), np.sqrt(2.0 / fan_in), delta=0.1 * np.sqrt(2.0 / fan_in))
        x = jax.random.uniform(jax.random.PRNGKey(1), (7, 784))
        out = np.asarray(reconstruct(params, x))
        self.assertEqual(out.shape, (7, 784))
        self.assertTrue(((out > 0) & (out < 1)).all())
        self.assertEqual(encode(params, x).shape, (7, 32))
        with tempfile.TemporaryDirectory() as tmp:
            save_params(Path(tmp) / "p.npz", params)
            loaded = load_params(Path(tmp) / "p.npz")
        for a, b in zip(jax.tree_util.tree_leaves(params), jax.tree_util.tree_leaves(loaded)):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


if __name__ == "__main__":
    unittest.main()

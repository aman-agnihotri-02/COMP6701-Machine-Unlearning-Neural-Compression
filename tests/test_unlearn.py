import unittest

import jax
import jax.numpy as jnp
import numpy as np

from src.model import init_params, per_sample_mse
from src.unlearn import capped, cycled_batches, unlearn_loss

SIZES = [784, 256, 32, 256, 784]


def leaves(tree):
    return [np.asarray(x) for x in jax.tree_util.tree_leaves(tree)]


class TestCappedAscent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.params = init_params(jax.random.PRNGKey(0), SIZES)
        cls.x = jax.random.uniform(jax.random.PRNGKey(1), (16, 784))
        # batch of one, as in grad_of_capped, so tau can equal a loss exactly
        cls.losses = np.array([float(per_sample_mse(cls.params, cls.x[i:i + 1])[0]) for i in range(16)])

    def grad_of_capped(self, i, tau):
        return jax.grad(lambda p: capped(per_sample_mse(p, self.x[i:i + 1]), tau)[0])(self.params)

    def test_gradient_exactly_zero_at_or_above_tau(self):
        tau = float(np.median(self.losses))
        for i in range(len(self.x)):
            g = leaves(self.grad_of_capped(i, tau))
            if self.losses[i] >= tau:
                self.assertTrue(all((leaf == 0).all() for leaf in g), f"sample {i} not zero")
            else:
                self.assertTrue(any((leaf != 0).any() for leaf in g), f"sample {i} unexpectedly zero")

    def test_gradient_zero_at_exact_tie(self):
        # tau equal to the sample's own loss
        i = int(np.argmin(self.losses))
        g = leaves(self.grad_of_capped(i, jnp.float32(self.losses[i])))
        self.assertTrue(all((leaf == 0).all() for leaf in g))

    def test_below_tau_gradient_equals_loss_gradient(self):
        tau = float(self.losses.max()) + 1.0
        g_cap = leaves(self.grad_of_capped(0, tau))
        g_raw = leaves(jax.grad(lambda p: per_sample_mse(p, self.x[:1])[0])(self.params))
        for a, b in zip(g_cap, g_raw):
            np.testing.assert_array_equal(a, b)

    def test_forget_set_enters_only_through_capped_ascent(self):
        # with every forget sample at or above tau, only the retain term is left
        xr, xf = self.x[:8], self.x[8:]
        tau = float(jnp.min(per_sample_mse(self.params, xf)))
        g_unlearn = jax.grad(lambda p: unlearn_loss(p, xr, xf, tau, 1.0)[0])(self.params)
        g_retain = jax.grad(lambda p: jnp.mean(per_sample_mse(p, xr)))(self.params)
        for a, b in zip(leaves(g_unlearn), leaves(g_retain)):
            np.testing.assert_array_equal(a, b)

    def test_unlearn_gradient_decomposes(self):
        xr, xf, lam = self.x[:8], self.x[8:], 0.7
        tau = float(np.median(self.losses))
        g = jax.grad(lambda p: unlearn_loss(p, xr, xf, tau, lam)[0])(self.params)
        g_r = jax.grad(lambda p: jnp.mean(per_sample_mse(p, xr)))(self.params)
        g_f = jax.grad(lambda p: jnp.mean(capped(per_sample_mse(p, xf), tau)))(self.params)
        for a, b, c in zip(leaves(g), leaves(g_r), leaves(g_f)):
            np.testing.assert_allclose(a, b - lam * c, atol=1e-6)


class TestBatches(unittest.TestCase):
    def test_cycled_batches_cover_each_pass(self):
        idx = cycled_batches(np.random.default_rng(0), 500, 10, 128)
        self.assertEqual(idx.shape, (10, 128))
        self.assertTrue((idx >= 0).all() and (idx < 500).all())
        first_pass = idx.ravel()[:500]
        self.assertEqual(len(np.unique(first_pass)), 500)


if __name__ == "__main__":
    unittest.main()

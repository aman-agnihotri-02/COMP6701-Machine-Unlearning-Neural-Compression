import unittest

import jax.numpy as jnp
import numpy as np

from src.optim import adam_init, adam_update, clip_by_global_norm, global_norm

LR, B1, B2, EPS = 1e-3, 0.9, 0.999, 1e-8
A = np.array([0.5, 2.0, 10.0])  # f(x) = 0.5 * sum(A * x^2), grad = A * x


def quad_grad(x):
    return {"x": A * x["x"]}


class TestAdam(unittest.TestCase):
    def test_first_step_closed_form(self):
        # first step: m_hat = g, v_hat = g^2
        x0 = np.array([1.0, -3.0, 0.2])
        params = {"x": jnp.asarray(x0, jnp.float32)}
        new, _ = adam_update(quad_grad(params), adam_init(params), params, LR, B1, B2, EPS)
        g = A * x0
        np.testing.assert_allclose(np.asarray(new["x"]), x0 - LR * g / (np.abs(g) + EPS), rtol=0, atol=1e-7)

    def test_constant_gradient_closed_form(self):
        # constant gradient: x_T = x_0 - T * lr * g / (|g| + eps)
        g = np.array([0.3, -2.0, 5.0])
        params = {"x": jnp.zeros(3, jnp.float32)}
        state = adam_init(params)
        for _ in range(25):
            params, state = adam_update({"x": jnp.asarray(g, jnp.float32)}, state, params, LR, B1, B2, EPS)
        np.testing.assert_allclose(np.asarray(params["x"]), -25 * LR * g / (np.abs(g) + EPS), rtol=1e-5)

    def test_quadratic_matches_reference_recurrence(self):
        # 200 steps against the Adam recurrence in float64
        x = np.array([1.0, -3.0, 0.2])
        m, v = np.zeros(3), np.zeros(3)
        params = {"x": jnp.asarray(x, jnp.float32)}
        state = adam_init(params)
        for t in range(1, 201):
            g = A * x
            m = B1 * m + (1 - B1) * g
            v = B2 * v + (1 - B2) * g * g
            x = x - LR * (m / (1 - B1 ** t)) / (np.sqrt(v / (1 - B2 ** t)) + EPS)
            params, state = adam_update(quad_grad(params), state, params, LR, B1, B2, EPS)
        np.testing.assert_allclose(np.asarray(params["x"]), x, atol=1e-5)
        self.assertEqual(int(state["t"]), 200)

    def test_global_norm_clipping(self):
        grads = {"a": jnp.array([3.0, 0.0]), "b": jnp.array([[4.0]])}
        self.assertAlmostEqual(float(global_norm(grads)), 5.0, places=6)
        clipped = clip_by_global_norm(grads, 1.0)
        self.assertAlmostEqual(float(global_norm(clipped)), 1.0, places=6)
        np.testing.assert_allclose(np.asarray(clipped["a"]), [0.6, 0.0], rtol=1e-6)
        small = clip_by_global_norm(grads, 10.0)  # below the threshold: unchanged
        for k in grads:
            np.testing.assert_array_equal(np.asarray(small[k]), np.asarray(grads[k]))


if __name__ == "__main__":
    unittest.main()

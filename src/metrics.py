"""Reconstruction metrics and unlearned-vs-retrained distances."""
import jax
import jax.numpy as jnp
import numpy as np

from .model import decode, encode, flatten

CHUNK = 10000


@jax.jit
def _stats(params, x):
    z = encode(params, x)
    r = x - decode(params, z)
    return {
        "mse": jnp.mean(r ** 2, axis=1),
        "mae": jnp.mean(jnp.abs(r), axis=1),
        "z_norm": jnp.linalg.norm(z, axis=1),
        "z_var": jnp.var(z, axis=1),
    }


@jax.jit
def _sq_diff(p1, p2, x):
    return jnp.sum((decode(p1, encode(p1, x)) - decode(p2, encode(p2, x))) ** 2, axis=1)


def _chunked(fn, x):
    parts = [jax.device_get(fn(jnp.asarray(x[i: i + CHUNK]))) for i in range(0, len(x), CHUNK)]
    if isinstance(parts[0], dict):
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return np.concatenate(parts)


def sample_stats(params, x):
    """Per-sample MSE, mean absolute residual, latent L2 norm and latent variance (32 dims)."""
    return _chunked(lambda xb: _stats(params, xb), x)


def per_sample_mse(params, x):
    return sample_stats(params, x)["mse"]


def psnr(mse):
    """Per-image PSNR in dB for pixels in [0, 1]."""
    return 10.0 * np.log10(1.0 / np.maximum(mse, 1e-12))


def recon_summary(params, x):
    """Mean per-sample MSE and mean per-image PSNR over a set."""
    mse = per_sample_mse(params, x)
    return float(np.mean(mse)), float(np.mean(psnr(mse)))


def output_disagreement(p1, p2, x):
    """Mean over samples of ||f1(x) - f2(x)||^2 (squared L2 over the 784 pixels)."""
    return float(np.mean(_chunked(lambda xb: _sq_diff(p1, p2, xb), x)))


def param_distance(p1, p2):
    return float(jnp.linalg.norm(flatten(p1) - flatten(p2)))

"""MLP autoencoder 784-256-32-256-784: ReLU hidden layers (including the 32-d code), sigmoid output."""
import jax
import jax.numpy as jnp
import numpy as np

N_ENCODER_LAYERS = 2


def init_params(key, sizes):
    """He-normal weights (std = sqrt(2 / fan_in)) and zero biases."""
    keys = jax.random.split(key, len(sizes) - 1)
    params = []
    for k, fan_in, fan_out in zip(keys, sizes[:-1], sizes[1:]):
        w = jax.random.normal(k, (fan_in, fan_out), jnp.float32) * jnp.sqrt(2.0 / fan_in)
        params.append({"W": w, "b": jnp.zeros((fan_out,), jnp.float32)})
    return params


def encode(params, x):
    for layer in params[:N_ENCODER_LAYERS]:
        x = jax.nn.relu(x @ layer["W"] + layer["b"])
    return x


def decode(params, z):
    *hidden, out = params[N_ENCODER_LAYERS:]
    for layer in hidden:
        z = jax.nn.relu(z @ layer["W"] + layer["b"])
    return jax.nn.sigmoid(z @ out["W"] + out["b"])


def reconstruct(params, x):
    return decode(params, encode(params, x))


def per_sample_mse(params, x):
    """l(x; theta) = ||x - f(x)||^2 / 784 for each row of x."""
    return jnp.mean((x - reconstruct(params, x)) ** 2, axis=-1)


def flatten(params):
    return jnp.concatenate([jnp.ravel(leaf) for leaf in jax.tree_util.tree_leaves(params)])


def save_params(path, params):
    arrays = {f"{k}{i}": np.asarray(layer[k]) for i, layer in enumerate(params) for k in ("W", "b")}
    np.savez_compressed(path, **arrays)


def load_params(path):
    with np.load(path) as f:
        n = len(f.files) // 2
        return [{"W": jnp.asarray(f[f"W{i}"]), "b": jnp.asarray(f[f"b{i}"])} for i in range(n)]

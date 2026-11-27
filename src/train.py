"""Training of the original (D_full) and retrained (D_retain) autoencoders.

Seed s fixes the initialisation (PRNGKey(s)) and the batch order, so the original and
retrained models start from the same weights.
"""
import time

import jax
import jax.numpy as jnp
import numpy as np

from .model import init_params, per_sample_mse
from .optim import adam_init, adam_update


def epoch_batches(rng, n, batch_size):
    """One shuffled epoch as an (n // batch_size, batch_size) index array (remainder dropped)."""
    nb = n // batch_size
    return rng.permutation(n)[: nb * batch_size].reshape(nb, batch_size).astype(np.int32)


def make_epoch_fn(tc):
    def batch_loss(params, xb):
        return jnp.mean(per_sample_mse(params, xb))

    @jax.jit
    def run_epoch(params, opt_state, x, batch_idx):
        def step(carry, idx):
            params, opt_state = carry
            loss, grads = jax.value_and_grad(batch_loss)(params, x[idx])
            params, opt_state = adam_update(grads, opt_state, params, tc["lr"], tc["b1"], tc["b2"], tc["eps"])
            return (params, opt_state), loss

        (params, opt_state), losses = jax.lax.scan(step, (params, opt_state), batch_idx)
        return params, opt_state, jnp.mean(losses)

    return run_epoch


def train_autoencoder(x, seed, cfg, epochs=None, verbose=False):
    """Train from PRNGKey(seed) on the rows of x. info["time_s"] excludes JIT compilation."""
    tc = cfg["train"]
    epochs = tc["epochs"] if epochs is None else epochs
    bs = tc["batch_size"]
    params = init_params(jax.random.PRNGKey(seed), cfg["model"]["sizes"])
    opt_state = adam_init(params)
    rng = np.random.default_rng([seed, 1])
    x_dev = jnp.asarray(x)
    nb = x.shape[0] // bs

    t0 = time.perf_counter()
    run_epoch = make_epoch_fn(tc).lower(params, opt_state, x_dev, jnp.zeros((nb, bs), jnp.int32)).compile()
    compile_s = time.perf_counter() - t0

    losses = []
    t0 = time.perf_counter()
    for epoch in range(epochs):
        params, opt_state, loss = run_epoch(params, opt_state, x_dev, epoch_batches(rng, x.shape[0], bs))
        if verbose and (epoch + 1) % 10 == 0:
            print(f"  epoch {epoch + 1:3d}  train loss {float(loss):.5f}", flush=True)
        losses.append(loss)
    jax.block_until_ready(params)
    time_s = time.perf_counter() - t0
    return params, {"time_s": time_s, "compile_s": compile_s, "final_loss": float(losses[-1]), "epochs": epochs}

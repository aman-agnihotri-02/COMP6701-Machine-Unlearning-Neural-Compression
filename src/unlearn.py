"""Capped NegGrad+ (Kurmanji et al., 2023) for a reconstruction loss.

    L(theta) = mean_{B_r} l(x; theta) - lam * mean_{B_f} min(l(x; theta), tau)

minimised from the original parameters with a fresh Adam state and global-norm clipping.
"""
import time

import jax
import jax.numpy as jnp
import numpy as np

from .model import per_sample_mse
from .optim import adam_init, adam_update, clip_by_global_norm


def capped(losses, tau):
    """min(l, tau) with zero gradient for l >= tau (jnp.minimum passes half the gradient at a tie)."""
    return jnp.where(losses < tau, losses, jax.lax.stop_gradient(tau))


def unlearn_loss(params, x_retain, x_forget, tau, lam):
    retain = jnp.mean(per_sample_mse(params, x_retain))
    forget = per_sample_mse(params, x_forget)
    loss = retain - lam * jnp.mean(capped(forget, tau))
    return loss, (retain, jnp.mean(forget), jnp.mean(forget < tau))


def make_unlearn_fn(uc, tc):
    @jax.jit
    def run(params, x_retain, x_forget, retain_idx, forget_idx, tau, lam, lr):
        opt_state = adam_init(params)

        def step(carry, idx):
            params, opt_state = carry
            ri, fi = idx
            (_, aux), grads = jax.value_and_grad(unlearn_loss, has_aux=True)(
                params, x_retain[ri], x_forget[fi], tau, lam)
            grads = clip_by_global_norm(grads, uc["clip_norm"])
            params, opt_state = adam_update(grads, opt_state, params, lr, tc["b1"], tc["b2"], tc["eps"])
            return (params, opt_state), aux

        (params, _), aux = jax.lax.scan(step, (params, opt_state), (retain_idx, forget_idx))
        return params, aux

    return run


def cycled_batches(rng, n, steps, batch_size):
    """(steps, batch_size) indices into range(n), reshuffled after every full pass."""
    passes = -(-steps * batch_size // n)
    order = np.concatenate([rng.permutation(n) for _ in range(passes)])
    return order[: steps * batch_size].reshape(steps, batch_size).astype(np.int32)


def unlearn(params, x_retain, x_forget, tau, seed, cfg, steps=None, lam=None, lr=None):
    """Run capped NegGrad+ from `params`. info["time_s"] excludes JIT compilation."""
    uc, tc = cfg["unlearn"], cfg["train"]
    steps = uc["steps"] if steps is None else steps
    lam = uc["lam"] if lam is None else lam
    lr = uc["lr"] if lr is None else lr
    rng = np.random.default_rng([seed, 3])
    r_idx = cycled_batches(rng, x_retain.shape[0], steps, uc["retain_batch"])
    f_idx = cycled_batches(rng, x_forget.shape[0], steps, uc["forget_batch"])
    xr, xf = jnp.asarray(x_retain), jnp.asarray(x_forget)
    args = (params, xr, xf, r_idx, f_idx, jnp.float32(tau), jnp.float32(lam), jnp.float32(lr))

    t0 = time.perf_counter()
    run = make_unlearn_fn(uc, tc).lower(*args).compile()
    compile_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    new_params, (retain_mse, forget_mse, frac_below) = run(*args)
    jax.block_until_ready(new_params)
    time_s = time.perf_counter() - t0
    return new_params, {
        "time_s": time_s, "compile_s": compile_s, "steps": steps, "lam": lam, "lr": lr,
        "final_batch_retain_mse": float(retain_mse[-1]), "final_batch_forget_mse": float(forget_mse[-1]),
        "final_frac_below_tau": float(frac_below[-1]),
    }

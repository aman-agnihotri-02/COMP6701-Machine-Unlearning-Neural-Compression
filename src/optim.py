"""Adam and global-norm gradient clipping, written directly in JAX."""
import jax
import jax.numpy as jnp

tree_map = jax.tree_util.tree_map


def adam_init(params):
    zeros = tree_map(jnp.zeros_like, params)
    return {"m": zeros, "v": zeros, "t": jnp.zeros((), jnp.int32)}


def adam_update(grads, state, params, lr, b1=0.9, b2=0.999, eps=1e-8):
    """One Adam step (Kingma & Ba, 2015) with bias correction."""
    t = state["t"] + 1
    m = tree_map(lambda m, g: b1 * m + (1 - b1) * g, state["m"], grads)
    v = tree_map(lambda v, g: b2 * v + (1 - b2) * g * g, state["v"], grads)
    tf = t.astype(jnp.float32)
    c1, c2 = 1 - b1 ** tf, 1 - b2 ** tf
    new_params = tree_map(lambda p, m, v: p - lr * (m / c1) / (jnp.sqrt(v / c2) + eps), params, m, v)
    return new_params, {"m": m, "v": v, "t": t}


def global_norm(tree):
    return jnp.sqrt(sum(jnp.sum(leaf ** 2) for leaf in jax.tree_util.tree_leaves(tree)))


def clip_by_global_norm(grads, max_norm):
    scale = jnp.minimum(1.0, max_norm / jnp.maximum(global_norm(grads), 1e-12))
    return tree_map(lambda g: g * scale, grads)

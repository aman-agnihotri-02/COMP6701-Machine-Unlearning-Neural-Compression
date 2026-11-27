"""Follow-up analyses of the residual membership signal (Tables 9-11).

- single-feature attacks (10% forget set)
- forget-set MSE by difficulty quintile, binned on the seed-reference model to avoid
  regression to the mean in the ratios
- latent and output shift on identical retained / forgotten / unseen images

  python -m src.feature_analysis
"""
import csv

import numpy as np

from .attack import FEATURES, attack_sets, features, roc_auc
from .config import CKPT_DIR, RESULTS_DIR, load_config
from .data import MNISTSplits, forget_indices, retain_indices
from .metrics import per_sample_mse
from .model import encode, load_params, reconstruct
from .tables import LABEL, aggregate, fmt, md_table, write

NAMES = {"mse": "per-sample MSE", "mae": "mean |residual|", "z_norm": "latent L2 norm", "z_var": "latent variance"}


def main():
    cfg = load_config()
    d = MNISTSplits(cfg)
    n10 = int(round(0.10 * d.n_train))
    rows = []
    for seed in cfg["seeds"]:
        f_idx = forget_indices(d.n_train, n10, seed)
        r_idx = retain_indices(d.n_train, f_idx)
        sets = attack_sets(len(r_idx), len(d.x_val), n10, len(d.x_test), np.random.default_rng([seed, 4, n10]), cfg)
        ckpts = {"original": f"original_s{seed}", "retrained": f"retrained_f{n10}_s{seed}",
                 "reference": f"retrained_f{n10}_ref_s{seed}", "unlearned": f"unlearned_f{n10}_s{seed}"}
        for model, name in ckpts.items():
            p = load_params(CKPT_DIR / f"{name}.npz")
            f_mem, f_non = features(p, d.x_train[r_idx][sets["member"]]), features(p, d.x_val[sets["nonmember"]])
            f_fgt, f_tst = features(p, d.x_train[f_idx]), features(p, d.x_test[sets["test"]])
            y_tr = np.r_[np.ones(len(f_mem)), np.zeros(len(f_non))]
            y_ev = np.r_[np.ones(len(f_fgt)), np.zeros(len(f_tst))]
            for j, feat in enumerate(FEATURES):
                sign = 1.0 if roc_auc(np.r_[f_mem[:, j], f_non[:, j]], y_tr) >= 0.5 else -1.0
                rows.append({"seed": seed, "model": model, "feature": feat, "sign": sign,
                             "auc_forget_vs_test": roc_auc(sign * np.r_[f_fgt[:, j], f_tst[:, j]], y_ev),
                             "mean_forget": float(f_fgt[:, j].mean()), "mean_test": float(f_tst[:, j].mean())})
    with open(RESULTS_DIR / "feature_auc.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    agg = aggregate(rows, keys=("model", "feature"))
    models = ("original", "retrained", "reference", "unlearned")
    table = [[NAMES[feat]] + [fmt(agg[(m, feat)]["auc_forget_vs_test"], 1, 3) for m in models] for feat in FEATURES]
    write("table9_feature_auc", md_table(["Single-feature attack"] + [LABEL[m] for m in models], table))
    print(md_table(["Single-feature attack"] + [LABEL[m] for m in models], table))
    difficulty(cfg, d)
    latent_shift(cfg, d)


def latent_shift(cfg, d, n_sets=5000):
    n10 = int(round(0.10 * d.n_train))
    rows = []
    for seed in cfg["seeds"]:
        f_idx = forget_indices(d.n_train, n10, seed)
        r_idx = retain_indices(d.n_train, f_idx)
        rng = np.random.default_rng([seed, 9])
        sets = {"retained": d.x_train[rng.choice(r_idx, n_sets, replace=False)], "forgotten": d.x_train[f_idx],
                "unseen": d.x_test[rng.choice(len(d.x_test), n_sets, replace=False)]}
        orig = load_params(CKPT_DIR / f"original_s{seed}.npz")
        for model, name in (("unlearned", f"unlearned_f{n10}_s{seed}"), ("retrained", f"retrained_f{n10}_s{seed}")):
            p = load_params(CKPT_DIR / f"{name}.npz")
            for set_name, x in sets.items():
                z0, z1 = np.asarray(encode(orig, x)), np.asarray(encode(p, x))
                rel = np.linalg.norm(z1 - z0, axis=1).mean() / np.linalg.norm(z0, axis=1).mean()
                out = np.sum((np.asarray(reconstruct(p, x)) - np.asarray(reconstruct(orig, x))) ** 2, axis=1).mean()
                rows.append({"seed": seed, "model": model, "set": set_name, "rel_latent_shift": float(rel),
                             "output_shift": float(out)})
    with open(RESULTS_DIR / "latent_shift.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    agg = aggregate(rows, keys=("model", "set"))
    sets = ("retained", "forgotten", "unseen")
    table = [[LABEL[m]] + [fmt(agg[(m, st)]["rel_latent_shift"], 100, 1) for st in sets]
             + [fmt(agg[(m, st)]["output_shift"], 1, 3) for st in sets] for m in ("unlearned", "retrained")]
    header = ["Model (vs original)"] + [f"Latent shift, {st} (%)" for st in sets] + [f"Output shift ‖Δf‖², {st}" for st in sets]
    write("table11_latent_shift", md_table(header, table))
    print(md_table(header, table))


def difficulty(cfg, d, n_bins=5):
    rows = []
    for frac in cfg["forget_fracs"]:
        n = int(round(frac * d.n_train))
        for seed in cfg["seeds"]:
            f_idx = forget_indices(d.n_train, n, seed)
            x = d.x_train[f_idx]
            orig = load_params(CKPT_DIR / f"original_s{seed}.npz")
            mse = {m: per_sample_mse(load_params(CKPT_DIR / f"{name}.npz"), x) for m, name in
                   (("original", f"original_s{seed}"), ("retrained", f"retrained_f{n}_s{seed}"),
                    ("unlearned", f"unlearned_f{n}_s{seed}"), ("reference", f"retrained_f{n}_ref_s{seed}"))}
            tau = float(np.mean(per_sample_mse(orig, d.x_val)))
            edges = np.quantile(mse["reference"], np.linspace(0, 1, n_bins + 1))
            b = np.clip(np.searchsorted(edges, mse["reference"], side="right") - 1, 0, n_bins - 1)
            for q in range(n_bins):
                sel = b == q
                ret = float(np.mean(mse["retrained"][sel]))
                rows.append({"n_forget": n, "seed": seed, "quintile": q + 1, "mse_retrained": ret,
                             "orig_over_ret": float(np.mean(mse["original"][sel])) / ret,
                             "unl_over_ret": float(np.mean(mse["unlearned"][sel])) / ret,
                             "frac_orig_below_tau": float(np.mean(mse["original"][sel] < tau))})
    with open(RESULTS_DIR / "difficulty.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    agg = aggregate(rows, keys=("n_forget", "quintile"))
    table = [[f"{int(n)} ({n / 500:g}%)", f"Q{int(q)}", fmt(s["mse_retrained"], 1e3, 2), fmt(s["orig_over_ret"], 1, 3),
              fmt(s["unl_over_ret"], 1, 3), f"{s['frac_orig_below_tau'][0]:.2f}"] for (n, q), s in sorted(agg.items())]
    header = ["Forget set", "Difficulty quintile (seed ref. MSE; Q1 easiest)", "Retrained MSE (×10⁻³)", "Original / retrained MSE",
              "Unlearned / retrained MSE", "Frac. with original MSE < τ (receive ascent)"]
    write("table10_difficulty", md_table(header, table))
    print(md_table(header, table))


if __name__ == "__main__":
    main()

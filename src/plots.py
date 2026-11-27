"""All figures, from the saved results, indices and checkpoints.

  python -m src.plots
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import CKPT_DIR, FIGURES_DIR, RESULTS_DIR, load_config
from .data import MNISTSplits, forget_indices, retain_indices
from .metrics import per_sample_mse, sample_stats
from .model import load_params, reconstruct
from .tables import LABEL, aggregate, by_size, read_rows

# One colour per model, used in every figure.
COLOR = {"original": "#2a78d6", "retrained": "#eb6834", "unlearned": "#1baf7a", "reference": "#898781"}
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
FORGET_C, TEST_C = "#6250d6", "#898781"
LAM_RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]  # lambda = 0.25 ... 2
LR_MARKER = {3e-05: "o", 0.0001: "s", 0.0003: "^"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "grid.linestyle": "-", "axes.axisbelow": True, "lines.linewidth": 1.5,
    "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})


def save(fig, name):
    FIGURES_DIR.mkdir(exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(FIGURES_DIR / f"{name}.png")
    plt.close(fig)


def load_models(tag, seed):
    names = {"original": f"original_s{seed}", "retrained": f"retrained_{tag}_s{seed}",
             "unlearned": f"unlearned_{tag}_s{seed}"}
    return {k: load_params(CKPT_DIR / f"{v}.npz") for k, v in names.items()}


# Figure 1: reconstruction grid
def fig1_reconstructions(cfg, d, seed=1, k=6):
    n10 = int(round(0.10 * d.n_train))
    f_idx = forget_indices(d.n_train, n10, seed)
    r_idx = retain_indices(d.n_train, f_idx)
    models = load_models(f"f{n10}", seed)
    rng = np.random.default_rng([seed, 5])
    groups = {"Retained (in $D_{retain}$)": d.x_train[rng.choice(r_idx, k, replace=False)],
              "Forgotten (in $D_{forget}$)": d.x_train[rng.choice(f_idx, k, replace=False)],
              "Unseen (test set)": d.x_test[rng.choice(len(d.x_test), k, replace=False)]}
    rows = [("Input", None)] + [(LABEL[m], models[m]) for m in ("original", "retrained", "unlearned")]
    fig, axes = plt.subplots(len(rows), 3 * k, figsize=(7.0, 1.75), gridspec_kw={"wspace": 0.04, "hspace": 0.06})
    for g, (title, x) in enumerate(groups.items()):
        recons = [x] + [np.asarray(reconstruct(p, x)) for _, p in rows[1:]]
        for i, (img_set, (lab, p)) in enumerate(zip(recons, rows)):
            for j in range(k):
                ax = axes[i, g * k + j]
                ax.imshow(img_set[j].reshape(28, 28), cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
                ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if p is not None:
                    err = float(np.mean((img_set[j] - x[j]) ** 2))
                    ax.text(0.5, -0.02, f"{err * 1e3:.1f}", transform=ax.transAxes, ha="center", va="top",
                            fontsize=4.8, color=INK2)
                if g == 0 and j == 0:
                    ax.set_ylabel(lab, rotation=0, ha="right", va="center", fontsize=6.8, color=INK)
        axes[0, g * k + k // 2].set_title(title, fontsize=7.5, color=INK, x=0.0)
    save(fig, "fig1_reconstructions")


# Figure 2: forgetting curves
def paired(rows, ref_rows, key, model, n):
    """Per-seed `key` of `model` relative to the same seed's retrained model, in %."""
    ret = {int(r["seed"]): r[key] for r in ref_rows if r["model"] == "retrained" and int(r["n_forget"]) == n}
    return np.array([100 * (r[key] / ret[int(r["seed"])] - 1) for r in rows
                     if r["model"] == model and int(r["n_forget"]) == n])


def fig2_forgetting_curves(cfg, rows):
    sizes = by_size(rows)
    ns = list(sizes)
    xs = np.arange(len(ns))
    tol, mtol = cfg["success"]["auc_tol"], 100 * cfg["success"]["forget_mse_rel"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 1.95), gridspec_kw={"wspace": 0.22})
    a1.axhspan(-mtol, mtol, color="#f0efec", lw=0, zorder=0)
    r_auc = np.array([sizes[n]["retrained"]["auc_logistic"][0] for n in ns])
    a2.fill_between(xs, r_auc - tol, r_auc + tol, color="#f0efec", lw=0, zorder=0)
    scaled = read_rows("scaled.csv")
    series = [(m, rows) for m in ("original", "retrained", "reference", "unlearned")]
    for m, src in series + ([("scaled", scaled)] if scaled else []):
        model = "unlearned" if m == "scaled" else m
        color = COLOR[model]
        if m == "scaled":
            style = dict(ls=(0, (1.2, 1.2)), lw=1.2, marker="D", ms=2.8, mfc="white", mew=0.8)
            label = "Unlearned, steps ∝ |D_forget| (post-hoc)"
        else:
            style = dict(ls="-" if m != "reference" else (0, (2, 1.5)), lw=1.4 if m != "reference" else 1.0,
                         marker="o", ms=3.2, mec="white", mew=0.5)
            label = LABEL[m]
        rel = [paired(src, rows, "mse_forget", model, n) for n in ns]
        auc_by_n = by_size(src)
        auc = np.array([auc_by_n[n][model]["auc_logistic"][0] for n in ns])
        auc_sd = np.array([auc_by_n[n][model]["auc_logistic"][1] for n in ns])
        mean, sd = np.array([v.mean() for v in rel]), np.array([v.std(ddof=1) for v in rel])
        for ax, mu, sig in ((a1, mean, sd), (a2, auc, auc_sd)):
            if m != "scaled":
                ax.fill_between(xs, mu - sig, mu + sig, color=color, alpha=0.13, lw=0, zorder=1)
            ax.plot(xs, mu, color=color, label=label, zorder=3, **style)
    a1.set_ylabel("Forget MSE vs. retrained (%)")
    a2.set_ylabel("Forget-set MIA AUC")
    a1.text(len(ns) - 1, mtol, "±10% target", fontsize=5.6, color=INK2, ha="right", va="bottom")
    a2.text(len(ns) - 1, r_auc[-1] - tol, "retrained ±0.02", fontsize=5.6, color=INK2, ha="right", va="top")
    for ax in (a1, a2):
        ax.set_xticks(xs, [f"{n / 500:g}%" for n in ns])
        ax.set_xlabel("Forget-set size")
        ax.grid(axis="x", visible=False)
    a2.legend(loc="upper center", bbox_to_anchor=(-0.11, 1.2), ncol=5, handlelength=2.2, columnspacing=1.4)
    save(fig, "fig2_forgetting_curves")


# Figure 3: strength trade-off
def fig3_tradeoff(cfg, rows, sweep):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    n10 = int(round(0.10 * cfg["data"]["n_train"]))
    s = by_size(rows)[n10]
    agg = aggregate(sweep, keys=("lr", "steps", "lam"))
    o_ret, r_auc = s["original"]["mse_retain"][0] * 1e3, s["retrained"]["auc_logistic"][0]
    ref_auc, tol = s["reference"]["auc_logistic"][0], cfg["success"]["auc_tol"]
    lo, hi = min(r_auc - tol, ref_auc), max(r_auc + tol, ref_auc)
    fig, ax = plt.subplots(figsize=(3.4, 2.35))
    ymin = min(a["mse_retain"][0] for a in agg.values()) * 1e3 - 0.1
    ax.add_patch(Rectangle((lo, ymin), hi - lo, o_ret * 1.1 - ymin, color="#e9f6f0", lw=0, zorder=0))
    ax.text((lo + hi) / 2, o_ret * 1.1 - 0.03, "success region", fontsize=5.8, color=INK2, ha="center", va="top")
    ax.axhline(o_ret * 1.1, color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.text(0.995, o_ret * 1.1 + 0.02, "+10% retain MSE", transform=ax.get_yaxis_transform(), fontsize=5.8,
            color=INK2, ha="right", va="bottom")
    lams, lrs = sorted({k[2] for k in agg}), sorted({k[0] for k in agg})
    for lr in lrs:
        for li, lam in enumerate(lams):
            ks = sorted(k for k in agg if k[0] == lr and k[2] == lam)
            x = [agg[k]["auc_logistic"][0] for k in ks]
            y = [agg[k]["mse_retain"][0] * 1e3 for k in ks]
            ax.plot(x, y, color=LAM_RAMP[li], lw=0.6, alpha=0.6, zorder=2)
            ax.scatter(x, y, s=[7 + 9 * np.log2(k[1] / 50) for k in ks], marker=LR_MARKER[lr],
                       color=LAM_RAMP[li], edgecolor="white", linewidth=0.4, zorder=3)
    for m, mk, off in (("original", "P", (-4, 5)), ("retrained", "*", (-4, 5))):
        x, y = s[m]["auc_logistic"][0], s[m]["mse_retain"][0] * 1e3
        ax.scatter([x], [y], marker=mk, s=55, color=INK, edgecolor="white", linewidth=0.5, zorder=4)
        ax.annotate(LABEL[m].lower(), (x, y), xytext=off, textcoords="offset points", fontsize=6.2, color=INK,
                    ha="right")
    ax.set_xlabel("Forget-set MIA AUC (logistic attack)")
    ax.set_ylabel("Retain-set MSE (×10⁻³)")
    handles = [Line2D([], [], color=c, marker="o", ls="", ms=4, label=f"λ = {l:g}") for c, l in zip(LAM_RAMP, lams)]
    handles += [Line2D([], [], color=INK2, marker=LR_MARKER[lr], ls="", ms=3.5, mfc="none", label=f"lr = {lr:g}")
                for lr in lrs]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, fontsize=5.8,
              handletextpad=0.2, columnspacing=0.9)
    save(fig, "fig3_tradeoff_frontier")


# Figure 4: ROC curves
def fig4_roc(cfg, seed=1):
    n10 = int(round(0.10 * cfg["data"]["n_train"]))
    c = np.load(RESULTS_DIR / "curves" / f"main_f{n10}_s{seed}.npz")
    rows = {(r["model"]): r for r in read_rows("main.csv") if int(r["seed"]) == seed and int(r["n_forget"]) == n10}
    fig, ax = plt.subplots(figsize=(2.6, 2.5))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls=(0, (3, 2)))
    for m in ("original", "retrained", "reference", "unlearned"):
        ax.plot(c[f"{m}_fpr"], c[f"{m}_tpr"], color=COLOR[m], lw=1.3 if m != "reference" else 1.0,
                label=f"{LABEL[m]} (AUC {rows[m]['auc_logistic']:.3f})")
    ax.set_xlabel("False-positive rate (test images called members)")
    ax.set_ylabel("True-positive rate (forget images)")
    ax.set_aspect("equal")
    ax.legend(loc="upper left")
    ax.set_title(f"MIA ROC, forget {n10} vs test, seed {seed}", color=INK, pad=4)
    save(fig, "fig4_mia_roc")


# Figure 5: MSE and latent-norm histograms
def fig5_histograms(cfg, d, seed=1):
    n10 = int(round(0.10 * d.n_train))
    f_idx = forget_indices(d.n_train, n10, seed)
    test_sub = np.random.default_rng([seed, 6]).choice(len(d.x_test), n10, replace=False)
    models = load_models(f"f{n10}", seed)
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.0), sharey="row", gridspec_kw={"hspace": 0.55, "wspace": 0.08})
    stats = {m: (sample_stats(p, d.x_train[f_idx]), sample_stats(p, d.x_test[test_sub])) for m, p in models.items()}
    mse_bins = np.geomspace(2e-4, 6e-2, 70)
    zmax = max(np.percentile(np.r_[sf["z_norm"], st["z_norm"]], 99.5) for sf, st in stats.values())
    z_bins = np.linspace(0, zmax, 60)
    for j, m in enumerate(("original", "retrained", "unlearned")):
        sf, st = stats[m]
        for i, (key, bins) in enumerate((("mse", mse_bins), ("z_norm", z_bins))):
            ax = axes[i, j]
            ax.hist(st[key], bins=bins, histtype="stepfilled", color=TEST_C, alpha=0.35, label="test (unseen)")
            ax.hist(sf[key], bins=bins, histtype="step", color=FORGET_C, lw=1.2, label="forget set")
            ax.axvline(np.median(st[key]), color=TEST_C, lw=0.8)
            ax.axvline(np.median(sf[key]), color=FORGET_C, lw=0.8)
            if key == "mse":
                ax.set_xscale("log")
                ax.set_title(LABEL[m], fontsize=7.5, color=INK)
                ax.text(0.98, 0.97, f"median ×10⁻³\nforget {np.median(sf[key]) * 1e3:.2f}\ntest {np.median(st[key]) * 1e3:.2f}",
                        transform=ax.transAxes, ha="right", va="top", fontsize=6, color=INK2)
                ax.set_xlabel("Per-sample MSE (log)")
            else:
                ax.set_xlabel("Latent L2 norm ‖z‖")
            if j == 0:
                ax.set_ylabel("Images")
    axes[0, 0].legend(loc="upper left")
    save(fig, "fig5_mse_histograms")


# Figure 6: class-level extension
def fig6_class(cfg):
    rows = read_rows("class_per_digit.csv")
    if not rows:
        return
    digit = cfg["class_extension"]["digit"]
    agg = aggregate(rows, keys=("model", "digit"))
    fig, ax = plt.subplots(figsize=(3.4, 1.8))
    w = 0.26
    for i, m in enumerate(("original", "retrained", "unlearned")):
        means = np.array([agg[(m, float(c))]["mse_test"][0] for c in range(10)]) * 1e3
        stds = np.array([agg[(m, float(c))]["mse_test"][1] for c in range(10)]) * 1e3
        ax.bar(np.arange(10) + (i - 1) * w, means, width=w - 0.03, color=COLOR[m], label=LABEL[m],
               yerr=stds, error_kw={"lw": 0.6, "ecolor": INK2, "capsize": 0})
    ax.set_xticks(range(10))
    ax.set_xlabel(f"Test-set digit (digit {digit} removed from training)")
    ax.set_ylabel("Test MSE (×10⁻³)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    ax.grid(axis="x", visible=False)
    save(fig, "fig6_class_level")


# Figure 7: erasure vs. noise
def fig7_erasure_vs_noise(cfg, d, seed=1, k=6):
    n10 = int(round(0.10 * d.n_train))
    f_idx = forget_indices(d.n_train, n10, seed)
    models = load_models(f"f{n10}", seed)
    mse_o = per_sample_mse(models["original"], d.x_train[f_idx])
    mse_u = per_sample_mse(models["unlearned"], d.x_train[f_idx])
    # random forget images, then the ones unlearning changed most
    random_pick = np.random.default_rng([seed, 8]).choice(f_idx, k, replace=False)
    most_changed = f_idx[np.argsort(mse_u - mse_o)[::-1][:k]]
    x = d.x_train[np.r_[random_pick, most_changed]]
    rec = {m: np.asarray(reconstruct(p, x)) for m, p in models.items()}
    added = np.maximum(np.mean((x - rec["unlearned"]) ** 2, 1) - np.mean((x - rec["original"]) ** 2, 1), 0)
    noisy = rec["original"] + np.random.default_rng([seed, 7]).normal(size=x.shape) * np.sqrt(added)[:, None]
    panels = [("Input", x), ("Original", rec["original"]), ("Retrained", rec["retrained"]),
              ("Unlearned", rec["unlearned"]), ("Original + noise\n(same MSE)", np.clip(noisy, 0, 1)),
              ("|Unlearned − Original|", np.abs(rec["unlearned"] - rec["original"])),
              ("|Retrained − Original|", np.abs(rec["retrained"] - rec["original"]))]
    fig, axes = plt.subplots(len(panels), 2 * k + 1, figsize=(6.0, 3.9),
                             gridspec_kw={"wspace": 0.04, "hspace": 0.06, "width_ratios": [1] * k + [0.35] + [1] * k})
    for i, (lab, imgs) in enumerate(panels):
        for j in range(2 * k + 1):
            ax = axes[i, j]
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if j == k:
                continue
            col = j if j < k else j - 1
            ax.imshow(imgs[col].reshape(28, 28), cmap="gray_r", vmin=0, vmax=0.5 if lab.startswith("|") else 1,
                      interpolation="nearest")
        axes[i, 0].set_ylabel(lab, rotation=0, ha="right", va="center", fontsize=6.5, color=INK)
    axes[0, k // 2].set_title("Random forget images", fontsize=7.5, color=INK, x=0.0)
    axes[0, k + 1 + k // 2].set_title("Forget images unlearning changed most", fontsize=7.5, color=INK, x=0.0)
    save(fig, "fig7_erasure_vs_noise")


# Figure 8: per-seed values
def fig8_per_seed(cfg, rows):
    sizes = sorted({int(r["n_forget"]) for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(5.0, 1.8), gridspec_kw={"wspace": 0.35})
    for ax, key, lab in ((axes[0], "auc_logistic", "Forget MIA AUC"), (axes[1], "mse_forget", "Forget MSE (×10⁻³)")):
        sc = 1e3 if key == "mse_forget" else 1
        for i, m in enumerate(("original", "retrained", "reference", "unlearned")):
            for j, n in enumerate(sizes):
                v = [r[key] * sc for r in rows if r["model"] == m and int(r["n_forget"]) == n]
                ax.scatter(np.full(len(v), j) + (i - 1.5) * 0.17, v, s=9, color=COLOR[m], edgecolor="white",
                           linewidth=0.3, label=LABEL[m] if j == 0 else None, zorder=3)
        ax.set_xticks(range(len(sizes)), [f"{n / 500:g}%" for n in sizes])
        ax.set_xlabel("Forget-set size")
        ax.set_ylabel(lab)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.15, 1.3), ncol=4)
    save(fig, "fig8_per_seed")


def main():
    cfg = load_config()
    d = MNISTSplits(cfg)
    rows = read_rows("main.csv")
    fig1_reconstructions(cfg, d)
    fig2_forgetting_curves(cfg, rows)
    sweep = read_rows("sweep.csv")
    if sweep:
        fig3_tradeoff(cfg, rows, sweep)
    fig4_roc(cfg)
    fig5_histograms(cfg, d)
    fig6_class(cfg)
    fig7_erasure_vs_noise(cfg, d)
    fig8_per_seed(cfg, rows)
    print("figures written to", FIGURES_DIR)


if __name__ == "__main__":
    main()

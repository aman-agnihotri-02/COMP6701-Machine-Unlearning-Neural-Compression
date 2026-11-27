"""Experiment runner. Writes one CSV row per (experiment, forget set, seed, model).

  python -m src.run_experiments leakage     # seed 0 leakage check   -> results/leakage.json
  python -m src.run_experiments tune        # seed 0, validation only -> configs/tuned.json
  python -m src.run_experiments grid        # 4 sizes x seeds 1-5     -> results/main.csv
  python -m src.run_experiments sweep       # strength sweep, 10%     -> results/sweep.csv
  python -m src.run_experiments scaled      # steps scaled with size  -> results/scaled.csv
  python -m src.run_experiments classlevel  # digit-3 extension       -> results/class.csv
  python -m src.run_experiments all
  python -m src.run_experiments table1      # retrain the 10% grid, compare with main.csv

Trained models are cached in checkpoints/ (--retrain to ignore the cache).
"""
import argparse
import csv
import hashlib
import json
import time

import numpy as np

from .attack import attack_sets, run_mia
from .config import CKPT_DIR, CONFIG_DIR, RESULTS_DIR, load_config
from .data import MNISTSplits, class_forget_indices, forget_indices, retain_indices
from .metrics import output_disagreement, param_distance, per_sample_mse, psnr
from .model import load_params, save_params
from .train import train_autoencoder
from .unlearn import unlearn

COLUMNS = [
    "experiment", "n_forget", "forget_frac", "seed", "model", "steps", "lam", "lr", "tau", "time_s",
    "n_train_samples", "no_forget_in_training",
    "mse_retain", "mse_forget", "mse_test", "mse_val", "psnr_retain", "psnr_forget", "psnr_test", "psnr_val",
    "frac_forget_below_tau", "auc_logistic", "auc_threshold", "auc_attack_train",
    "disagree_forget", "disagree_retain", "disagree_test", "disagree_forget_noise", "param_dist",
]


class Runner:
    def __init__(self, cfg, retrain=False):
        self.cfg, self.retrain = cfg, retrain
        self.d = MNISTSplits(cfg)
        self.fingerprint = hashlib.sha1(
            json.dumps([cfg["data"], cfg["model"], cfg["train"]], sort_keys=True).encode()).hexdigest()[:12]
        CKPT_DIR.mkdir(exist_ok=True)
        RESULTS_DIR.mkdir(exist_ok=True)
        self.assert_log = open(RESULTS_DIR / "assertions.log", "a")

    def trained(self, name, x, seed):
        path, meta_path = CKPT_DIR / f"{name}.npz", CKPT_DIR / f"{name}.json"
        if not self.retrain and path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text())
            if meta.get("fingerprint") == self.fingerprint and meta.get("n") == len(x):
                return load_params(path), meta
        params, info = train_autoencoder(x, seed, self.cfg)
        meta = {**info, "fingerprint": self.fingerprint, "n": len(x), "seed": seed}
        save_params(path, params)
        meta_path.write_text(json.dumps(meta, indent=1))
        print(f"  trained {name}: {info['time_s']:.1f}s, final loss {info['final_loss']:.5f}", flush=True)
        return params, meta

    def original(self, seed):
        return self.trained(f"original_s{seed}", self.d.x_train, seed)

    def tau(self, original_params):
        """Cap: mean per-sample MSE of the original model on the validation set."""
        return float(np.mean(per_sample_mse(original_params, self.d.x_val)))

    def retrained(self, tag, seed, forget_idx, retain_idx, init_seed):
        overlap = np.intersect1d(retain_idx, forget_idx).size
        msg = (f"{time.strftime('%Y-%m-%d %H:%M:%S')} {tag} seed={seed} init_seed={init_seed}: "
               f"{overlap} of {len(forget_idx)} forget indices among {len(retain_idx)} training indices")
        self.assert_log.write(msg + (" PASS\n" if overlap == 0 else " FAIL\n"))
        self.assert_log.flush()
        assert overlap == 0, msg
        params, meta = self.trained(f"{tag}_s{seed}" if init_seed == seed else f"{tag}_ref_s{seed}",
                                    self.d.x_train[retain_idx], init_seed)
        return params, meta

    def evaluate(self, models, retrained_params, original_params, forget_idx, retain_idx, tau, seed, x_test_nonmember=None):
        """All metrics for each model, using the same attack index draws for every model."""
        d = self.d
        x_f, x_r = d.x_train[forget_idx], d.x_train[retain_idx]
        x_nm = d.x_test if x_test_nonmember is None else x_test_nonmember
        sets = attack_sets(len(retain_idx), len(d.x_val), len(forget_idx), len(x_nm),
                           np.random.default_rng([seed, 4, len(forget_idx)]), self.cfg)
        mse_f_orig = per_sample_mse(original_params, x_f)
        out, curves = {}, {}
        for name, params in models.items():
            mse = {k: per_sample_mse(params, x) for k, x in
                   (("retain", x_r), ("forget", x_f), ("test", d.x_test), ("val", d.x_val))}
            mia = run_mia(params, x_r, d.x_val, x_f, x_nm, sets)
            row = {f"mse_{k}": float(np.mean(v)) for k, v in mse.items()}
            row.update({f"psnr_{k}": float(np.mean(psnr(v))) for k, v in mse.items()})
            row.update({
                "frac_forget_below_tau": float(np.mean(mse["forget"] < tau)),
                "auc_logistic": mia["auc_logistic"], "auc_threshold": mia["auc_threshold"],
                "auc_attack_train": mia["auc_attack_train"],
                "disagree_forget": output_disagreement(params, retrained_params, x_f),
                "disagree_retain": output_disagreement(params, retrained_params, x_r),
                "disagree_test": output_disagreement(params, retrained_params, d.x_test),
                "param_dist": param_distance(params, retrained_params),
            })
            if name == "unlearned":
                # original output + Gaussian noise with the same per-sample MSE as the unlearned model
                added = np.maximum(mse["forget"] - mse_f_orig, 0.0)
                row["disagree_forget_noise"] = out["original"]["disagree_forget"] + 784.0 * float(np.mean(added))
            out[name] = row
            curves.update({f"{name}_fpr": mia["fpr"], f"{name}_tpr": mia["tpr"],
                           f"{name}_forget_mse": mia["forget_mse"], f"{name}_test_mse": mia["test_mse"]})
        return out, curves


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def make_rows(experiment, n_forget, n_train, seed, metrics, times, ns, tau, unlearn_info, asserted):
    rows = []
    for model, m in metrics.items():
        row = {"experiment": experiment, "n_forget": n_forget, "forget_frac": n_forget / n_train, "seed": seed,
               "model": model, "tau": tau, "time_s": times[model], "n_train_samples": ns[model],
               "no_forget_in_training": asserted.get(model, ""), **m}
        if model == "unlearned":
            row.update({k: unlearn_info[k] for k in ("steps", "lam", "lr")})
        rows.append(row)
    return rows


def cmd_leakage(runner):
    cfg, d = runner.cfg, runner.d
    seed = cfg["tune_seed"]
    n_forget = int(0.10 * d.n_train)
    f_idx = forget_indices(d.n_train, n_forget, seed)
    r_idx = retain_indices(d.n_train, f_idx)
    orig, meta = runner.original(seed)
    tau = runner.tau(orig)
    metrics, _ = runner.evaluate({"original": orig}, orig, orig, f_idx, r_idx, tau, seed)
    m = metrics["original"]
    passed = m["auc_logistic"] >= cfg["mia"]["leakage_min_auc"]
    result = {"seed": seed, "n_forget": n_forget, "epochs": cfg["train"]["epochs"], "n_train": d.n_train,
              "mse_train_retain": m["mse_retain"], "mse_forget": m["mse_forget"], "mse_val": m["mse_val"],
              "mse_test": m["mse_test"], "tau": tau, "auc_logistic": m["auc_logistic"],
              "auc_threshold": m["auc_threshold"], "auc_attack_train": m["auc_attack_train"],
              "leakage_min_auc": cfg["mia"]["leakage_min_auc"], "passed": passed,
              "logistic_at_least_threshold": m["auc_logistic"] >= m["auc_threshold"]}
    (RESULTS_DIR / "leakage.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    if not passed:
        raise SystemExit("Leakage precondition failed: apply the Section 8 fallbacks (configs/default.json: "
                         "train.epochs=100, then data.n_train=10000) and rerun.")


def cmd_tune(runner):
    """Pick steps and lambda on seed 0: among settings keeping validation MSE within 10% of the
    original, the one with forget MSE closest to tau (ties: fewer steps, then smaller lambda)."""
    cfg, d = runner.cfg, runner.d
    seed = cfg["tune_seed"]
    n_forget = int(0.10 * d.n_train)
    f_idx = forget_indices(d.n_train, n_forget, seed)
    r_idx = retain_indices(d.n_train, f_idx)
    orig, _ = runner.original(seed)
    tau = runner.tau(orig)
    val_orig = tau  # tau is the original model's mean validation MSE
    rows = []
    for steps in cfg["sweep"]["steps"]:
        for lam in cfg["sweep"]["lam"]:
            p, info = unlearn(orig, d.x_train[r_idx], d.x_train[f_idx], tau, seed, cfg, steps=steps, lam=lam)
            val = float(np.mean(per_sample_mse(p, d.x_val)))
            fgt = float(np.mean(per_sample_mse(p, d.x_train[f_idx])))
            rows.append({"steps": steps, "lam": lam, "lr": info["lr"], "val_mse": val, "val_mse_rel": val / val_orig - 1,
                         "forget_mse": fgt, "tau": tau, "forget_minus_tau": fgt - tau, "time_s": info["time_s"],
                         "feasible": val <= 1.10 * val_orig})
            print(f"  steps={steps:3d} lam={lam:4.2f}  val MSE {val:.5f} ({rows[-1]['val_mse_rel']:+.1%})  "
                  f"forget MSE {fgt:.5f} (tau {tau:.5f})", flush=True)
    feasible = [r for r in rows if r["feasible"]]
    if not feasible:
        raise SystemExit("No setting keeps validation MSE within 10%: apply the Section 8 divergence fallback.")
    best = min(feasible, key=lambda r: (abs(r["forget_minus_tau"]), r["steps"], r["lam"]))
    with open(RESULTS_DIR / "tuning.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tuned = {"unlearn": {"steps": best["steps"], "lam": best["lam"]},
             "selected_on": {"seed": seed, "n_forget": n_forget, "val_mse_rel": best["val_mse_rel"],
                             "forget_mse": best["forget_mse"], "tau": tau}}
    (CONFIG_DIR / "tuned.json").write_text(json.dumps(tuned, indent=1))
    print("selected:", tuned)


def cmd_grid(runner, sizes=None, seeds=None, out="main.csv"):
    cfg, d = runner.cfg, runner.d
    seeds = cfg["seeds"] if seeds is None else seeds
    fracs = cfg["forget_fracs"] if sizes is None else sizes
    rows = []
    for seed in seeds:
        orig, orig_meta = runner.original(seed)
        tau = runner.tau(orig)
        for frac in fracs:
            n_forget = int(round(frac * d.n_train))
            print(f"seed {seed}, forget {n_forget}", flush=True)
            f_idx = forget_indices(d.n_train, n_forget, seed)
            r_idx = retain_indices(d.n_train, f_idx)
            ret, ret_meta = runner.retrained(f"retrained_f{n_forget}", seed, f_idx, r_idx, seed)
            ref, ref_meta = runner.retrained(f"retrained_f{n_forget}", seed, f_idx, r_idx, seed + cfg["ref_seed_offset"])
            unl, unl_info = unlearn(orig, d.x_train[r_idx], d.x_train[f_idx], tau, seed, cfg)
            save_params(CKPT_DIR / f"unlearned_f{n_forget}_s{seed}.npz", unl)
            models = {"original": orig, "retrained": ret, "reference": ref, "unlearned": unl}
            metrics, curves = runner.evaluate(models, ret, orig, f_idx, r_idx, tau, seed)
            np.savez_compressed(RESULTS_DIR / "curves" / f"main_f{n_forget}_s{seed}.npz", **curves)
            times = {"original": orig_meta["time_s"], "retrained": ret_meta["time_s"],
                     "reference": ref_meta["time_s"], "unlearned": unl_info["time_s"]}
            ns = {"original": d.n_train, "retrained": len(r_idx), "reference": len(r_idx), "unlearned": len(r_idx)}
            rows += make_rows("main", n_forget, d.n_train, seed, metrics, times, ns, tau, unl_info,
                              {"retrained": True, "reference": True})
            u, r = metrics["unlearned"], metrics["retrained"]
            print(f"  AUC orig {metrics['original']['auc_logistic']:.3f} ret {r['auc_logistic']:.3f} "
                  f"unl {u['auc_logistic']:.3f} | forget MSE ret {r['mse_forget']:.5f} unl {u['mse_forget']:.5f} | "
                  f"unlearn {unl_info['time_s']:.2f}s vs retrain {ret_meta['time_s']:.1f}s", flush=True)
            write_csv(RESULTS_DIR / out, rows)
    return rows


METRIC_COLUMNS = [c for c in COLUMNS if c.startswith(("mse_", "psnr_", "auc_", "disagree_", "frac_")) or c in ("tau", "param_dist")]


def cmd_table1(runner):
    """Retrain all 10% models from scratch and compare every metric with results/main.csv."""
    runner.retrain = True
    rerun = cmd_grid(runner, sizes=[0.10], out="table1_rerun.csv")
    with open(RESULTS_DIR / "main.csv") as f:
        saved = [r for r in csv.DictReader(f) if abs(float(r["forget_frac"]) - 0.10) < 1e-9]
    key = lambda r: (int(r["seed"]), r["model"])
    saved = {key(r): r for r in saved}
    worst = 0.0
    for r in rerun:
        s = saved[key(r)]
        worst = max([worst] + [abs(float(s[c]) - float(r[c])) for c in METRIC_COLUMNS if s[c] != ""])
    print(f"Table 1 rerun: {len(rerun)} rows, max |difference| over all metric columns = {worst:.3g}")
    if worst > 1e-6:
        raise SystemExit("Rerun does not reproduce results/main.csv")


def cmd_sweep(runner):
    """Steps x lambda x learning rate on the 10% forget set, seeds 1-5."""
    cfg, d, sw = runner.cfg, runner.d, runner.cfg["sweep"]
    n_forget = int(0.10 * d.n_train)
    rows = []
    for seed in cfg["seeds"]:
        orig, _ = runner.original(seed)
        tau = runner.tau(orig)
        f_idx = forget_indices(d.n_train, n_forget, seed)
        r_idx = retain_indices(d.n_train, f_idx)
        ret, _ = runner.retrained(f"retrained_f{n_forget}", seed, f_idx, r_idx, seed)
        for lr in sw["lr"]:
            for steps in sw["steps"]:
                for lam in sw["lam"]:
                    unl, info = unlearn(orig, d.x_train[r_idx], d.x_train[f_idx], tau, seed, cfg,
                                        steps=steps, lam=lam, lr=lr)
                    metrics, _ = runner.evaluate({"original": orig, "unlearned": unl}, ret, orig, f_idx, r_idx, tau, seed)
                    m = metrics["unlearned"]
                    rows.append({"experiment": "sweep", "n_forget": n_forget, "forget_frac": n_forget / d.n_train,
                                 "seed": seed, "model": "unlearned", "steps": steps, "lam": lam, "lr": lr, "tau": tau,
                                 "time_s": info["time_s"], "n_train_samples": len(r_idx), **m})
            print(f"seed {seed} lr {lr:g}: done ({len(rows)} rows)", flush=True)
            write_csv(RESULTS_DIR / "sweep.csv", rows)


def cmd_scaled(runner):
    """Post-hoc: scale the step count with forget-set size so each forget image gets as many
    ascent steps as in the tuned 10% setting."""
    cfg, d = runner.cfg, runner.d
    n10 = int(round(0.10 * d.n_train))
    rows = []
    for seed in cfg["seeds"]:
        orig, _ = runner.original(seed)
        tau = runner.tau(orig)
        for frac in cfg["forget_fracs"]:
            n_forget = int(round(frac * d.n_train))
            steps = int(round(cfg["unlearn"]["steps"] * n_forget / n10))
            f_idx = forget_indices(d.n_train, n_forget, seed)
            r_idx = retain_indices(d.n_train, f_idx)
            ret, ret_meta = runner.retrained(f"retrained_f{n_forget}", seed, f_idx, r_idx, seed)
            unl, info = unlearn(orig, d.x_train[r_idx], d.x_train[f_idx], tau, seed, cfg, steps=steps)
            metrics, _ = runner.evaluate({"original": orig, "unlearned": unl}, ret, orig, f_idx, r_idx, tau, seed)
            rows.append({"experiment": "scaled", "n_forget": n_forget, "forget_frac": frac, "seed": seed,
                         "model": "unlearned", "steps": steps, "lam": info["lam"], "lr": info["lr"], "tau": tau,
                         "time_s": info["time_s"], "n_train_samples": len(r_idx), **metrics["unlearned"]})
            print(f"seed {seed} forget {n_forget} steps {steps}: AUC {metrics['unlearned']['auc_logistic']:.3f}", flush=True)
        write_csv(RESULTS_DIR / "scaled.csv", rows)


def cmd_classlevel(runner):
    """Class-level extension: forget every training image of one digit."""
    cfg, d = runner.cfg, runner.d
    digit = cfg["class_extension"]["digit"]
    f_idx = class_forget_indices(d.y_train, digit)
    r_idx = retain_indices(d.n_train, f_idx)
    x_test_same_class = d.x_test[d.y_test == digit]
    rows, per_class = [], []
    for seed in cfg["seeds"]:
        print(f"seed {seed}, class {digit} ({len(f_idx)} images)", flush=True)
        orig, orig_meta = runner.original(seed)
        tau = runner.tau(orig)
        ret, ret_meta = runner.retrained(f"retrained_class{digit}", seed, f_idx, r_idx, seed)
        ref, ref_meta = runner.retrained(f"retrained_class{digit}", seed, f_idx, r_idx, seed + cfg["ref_seed_offset"])
        unl, unl_info = unlearn(orig, d.x_train[r_idx], d.x_train[f_idx], tau, seed, cfg)
        save_params(CKPT_DIR / f"unlearned_class{digit}_s{seed}.npz", unl)
        models = {"original": orig, "retrained": ret, "reference": ref, "unlearned": unl}
        # non-members are test images of the same digit
        metrics, curves = runner.evaluate(models, ret, orig, f_idx, r_idx, tau, seed, x_test_nonmember=x_test_same_class)
        np.savez_compressed(RESULTS_DIR / "curves" / f"class{digit}_s{seed}.npz", **curves)
        times = {"original": orig_meta["time_s"], "retrained": ret_meta["time_s"],
                 "reference": ref_meta["time_s"], "unlearned": unl_info["time_s"]}
        ns = {k: (d.n_train if k == "original" else len(r_idx)) for k in models}
        rows += make_rows(f"class{digit}", len(f_idx), d.n_train, seed, metrics, times, ns, tau, unl_info,
                          {"retrained": True, "reference": True})
        for name, params in models.items():
            mse = per_sample_mse(params, d.x_test)
            for c in range(10):
                per_class.append({"seed": seed, "model": name, "digit": c, "mse_test": float(np.mean(mse[d.y_test == c]))})
        write_csv(RESULTS_DIR / "class.csv", rows)
        with open(RESULTS_DIR / "class_per_digit.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["seed", "model", "digit", "mse_test"], lineterminator="\n")
            w.writeheader()
            w.writerows(per_class)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["leakage", "tune", "grid", "sweep", "scaled", "classlevel", "all", "table1"])
    ap.add_argument("--retrain", action="store_true", help="ignore cached checkpoints")
    ap.add_argument("--sizes", type=float, nargs="*", help="grid: forget fractions (default: all four)")
    ap.add_argument("--seeds", type=int, nargs="*", help="grid: seeds (default: 1-5)")
    args = ap.parse_args()
    (RESULTS_DIR / "curves").mkdir(parents=True, exist_ok=True)
    runner = Runner(load_config(), retrain=args.retrain)
    t0 = time.perf_counter()
    if args.command in ("leakage", "all"):
        cmd_leakage(runner)
    if args.command in ("tune", "all"):
        cmd_tune(runner)
        runner.cfg = load_config()  # pick up configs/tuned.json
    if args.command in ("grid", "all"):
        partial = args.sizes is not None or args.seeds is not None
        cmd_grid(runner, args.sizes, args.seeds, out="main_partial.csv" if partial else "main.csv")
    if args.command in ("sweep", "all"):
        cmd_sweep(runner)
    if args.command in ("scaled", "all"):
        cmd_scaled(runner)
    if args.command in ("classlevel", "all"):
        cmd_classlevel(runner)
    if args.command == "table1":
        cmd_table1(runner)
    print(f"done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()

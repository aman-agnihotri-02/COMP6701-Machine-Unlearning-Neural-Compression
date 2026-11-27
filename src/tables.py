"""Aggregate results CSVs (mean +- sample std over seeds 1-5) into Markdown and LaTeX tables.

  python -m src.tables      -> results/tables/*.md, report/tables/*.tex, report/numbers.tex, README tables
"""
import csv
import json
from collections import defaultdict

import numpy as np

from .config import ROOT, RESULTS_DIR, load_config

MD_DIR = RESULTS_DIR / "tables"
TEX_DIR = ROOT / "report" / "tables"
MODELS = ("original", "retrained", "reference", "unlearned")
LABEL = {"original": "Original", "retrained": "Retrained", "reference": "Seed ref.", "unlearned": "Unlearned"}
TEXT_COLUMNS = {"experiment", "model", "no_forget_in_training", "feature", "set"}


def read_rows(name):
    path = RESULTS_DIR / name
    if not path.exists():
        return []
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if k not in TEXT_COLUMNS:
                r[k] = float(v) if v != "" else np.nan
    return rows


def aggregate(rows, keys=("experiment", "n_forget", "model", "steps", "lam", "lr")):
    """Group rows by `keys`; return {group: {metric: (mean, std, n)}} with sample std (ddof=1)."""
    groups = defaultdict(list)
    for r in rows:
        groups[tuple("" if isinstance(r[k], float) and np.isnan(r[k]) else r[k] for k in keys)].append(r)
    out = {}
    for g, rs in groups.items():
        stats = {}
        for k, v in rs[0].items():
            if k in TEXT_COLUMNS or k in keys or k == "seed":
                continue
            vals = np.array([r[k] for r in rs], dtype=float)
            if np.all(np.isnan(vals)):
                continue
            stats[k] = (float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, len(vals))
        stats["seeds"] = sorted(int(r["seed"]) for r in rs)
        out[g] = stats
    return out


def by_size(rows):
    """{n_forget: {model: stats}} for the main grid (default unlearning setting)."""
    agg = aggregate(rows, keys=("n_forget", "model"))
    out = defaultdict(dict)
    for (n, model), stats in agg.items():
        out[int(n)][model] = stats
    return dict(sorted(out.items()))


def fmt(ms, scale=1.0, digits=2):
    m, s, _ = ms
    return f"{m * scale:.{digits}f} ± {s * scale:.{digits}f}"


def tex(ms, scale=1.0, digits=2):
    m, s, _ = ms
    return f"${m * scale:.{digits}f}\\pm{s * scale:.{digits}f}$"


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def success(size_stats, cfg):
    """Success criteria (fixed in advance) on seed-averaged values."""
    sc = cfg["success"]
    o, r, ref, u = (size_stats[m] for m in MODELS)
    auc_u, auc_r, auc_ref = u["auc_logistic"][0], r["auc_logistic"][0], ref["auc_logistic"][0]
    lo, hi = min(auc_r, auc_ref), max(auc_r, auc_ref)
    checks = {
        "auc": (lo <= auc_u <= hi) or abs(auc_u - auc_r) <= sc["auc_tol"],
        "retain_mse": u["mse_retain"][0] <= (1 + sc["retain_mse_rel"]) * o["mse_retain"][0],
        "forget_mse": abs(u["mse_forget"][0] - r["mse_forget"][0]) <= sc["forget_mse_rel"] * r["mse_forget"][0],
        "time": u["time_s"][0] <= sc["time_frac"] * r["time_s"][0],
    }
    values = {
        "auc_unlearned": auc_u, "auc_retrained": auc_r, "auc_reference": auc_ref,
        "auc_gap": auc_u - auc_r,
        "retain_mse_rel": u["mse_retain"][0] / o["mse_retain"][0] - 1,
        "forget_mse_rel": u["mse_forget"][0] / r["mse_forget"][0] - 1,
        "time_frac": u["time_s"][0] / r["time_s"][0],
    }
    return checks, values


def write(name, md, tex_body=None):
    MD_DIR.mkdir(parents=True, exist_ok=True)
    (MD_DIR / f"{name}.md").write_text(md)
    if tex_body is not None:
        TEX_DIR.mkdir(parents=True, exist_ok=True)
        (TEX_DIR / f"{name}.tex").write_text(tex_body)


RECON_METRICS = [("mse_retain", "Retain MSE (×10⁻³)", "Retain MSE ($\\times10^{-3}$)", 1e3, 3),
                 ("mse_forget", "Forget MSE (×10⁻³)", "Forget MSE ($\\times10^{-3}$)", 1e3, 3),
                 ("mse_test", "Test MSE (×10⁻³)", "Test MSE ($\\times10^{-3}$)", 1e3, 3),
                 ("psnr_retain", "Retain PSNR (dB)", "Retain PSNR (dB)", 1, 2),
                 ("psnr_forget", "Forget PSNR (dB)", "Forget PSNR (dB)", 1, 2),
                 ("psnr_test", "Test PSNR (dB)", "Test PSNR (dB)", 1, 2),
                 ("auc_logistic", "Forget MIA AUC (logistic)", "Forget MIA AUC (logistic)", 1, 3),
                 ("auc_threshold", "Forget MIA AUC (MSE threshold)", "Forget MIA AUC (MSE thr.)", 1, 3)]


def table1(sizes, n10):
    models = ("original", "retrained", "unlearned")
    s = sizes[n10]
    md = md_table(["Metric"] + [LABEL[m] for m in models] + ["Seed ref."],
                  [[lab] + [fmt(s[m][k], sc, d) for m in models + ("reference",)] for k, lab, _, sc, d in RECON_METRICS])
    body = "\n".join(f"{tl} & " + " & ".join(tex(s[m][k], sc, d) for m in models) + r" \\"
                     for k, _, tl, sc, d in RECON_METRICS)
    tex_out = ("\\begin{tabular}{@{}lccc@{}}\n\\toprule\n & Original & Retrained & Unlearned \\\\\n\\midrule\n"
               + body + "\n\\bottomrule\n\\end{tabular}\n")
    write("table1_main_10pct", md, tex_out)


def table2(sizes):
    rows = []
    for n, s in sizes.items():
        for m in ("original", "retrained", "reference", "unlearned"):
            rows.append([f"{n} ({n / 500:.0f}%)", LABEL[m]] + [fmt(s[m][k], sc, d) for k, _, _, sc, d in RECON_METRICS])
    write("table2_forget_sizes", md_table(["Forget set", "Model"] + [lab for _, lab, _, _, _ in RECON_METRICS], rows))


def table3(sizes):
    rows = []
    for n, s in sizes.items():
        sp = s["retrained"]["time_s"][0] / s["unlearned"]["time_s"][0]
        rows.append([f"{n} ({n / 500:.0f}%)", fmt(s["original"]["time_s"], 1, 1), fmt(s["retrained"]["time_s"], 1, 1),
                     fmt(s["reference"]["time_s"], 1, 1), fmt(s["unlearned"]["time_s"], 1, 2), f"{sp:.0f}×"])
    write("table3_timing", md_table(["Forget set", "Original training (s)", "Exact retraining (s)",
                                     "Seed-ref. retraining (s)", "Unlearning (s)", "Speedup vs retraining"], rows))


def table4(sizes):
    rows = []
    for n, s in sizes.items():
        for k, lab in (("disagree_forget", "forget"), ("disagree_retain", "retain"), ("disagree_test", "test")):
            rows.append([f"{n} ({n / 500:.0f}%)", f"output disagreement, {lab}", fmt(s["unlearned"][k], 1, 3),
                         fmt(s["original"][k], 1, 3), fmt(s["reference"][k], 1, 3),
                         fmt(s["unlearned"]["disagree_forget_noise"], 1, 3) if lab == "forget" else "–"])
        rows.append([f"{n} ({n / 500:.0f}%)", "parameter distance ‖θ − θ_retrained‖₂", fmt(s["unlearned"]["param_dist"], 1, 2),
                     fmt(s["original"]["param_dist"], 1, 2), fmt(s["reference"]["param_dist"], 1, 2), "–"])
    write("table4_distances", md_table(["Forget set", "Quantity (vs retrained model)", "Unlearned", "Original",
                                        "Seed ref. (noise floor)", "Same-MSE noise baseline"], rows))


def table5(sizes, cfg):
    rows, out = [], {}
    for n, s in sizes.items():
        checks, v = success(s, cfg)
        out[n] = {"checks": checks, "values": v, "all": all(checks.values())}
        mark = lambda ok: "pass" if ok else "**FAIL**"
        rows.append([f"{n} ({n / 500:.0f}%)",
                     f"{v['auc_unlearned']:.3f} vs {v['auc_retrained']:.3f} (ref {v['auc_reference']:.3f}): {mark(checks['auc'])}",
                     f"{v['retain_mse_rel']:+.1%}: {mark(checks['retain_mse'])}",
                     f"{v['forget_mse_rel']:+.1%}: {mark(checks['forget_mse'])}",
                     f"{v['time_frac']:.1%}: {mark(checks['time'])}",
                     "**success**" if out[n]["all"] else "**failure**"])
    write("table5_success_criteria", md_table(
        ["Forget set", "Forget AUC, unlearned vs retrained (±0.02 or within ref. range)",
         "Retain MSE vs original (≤ +10%)", "Forget MSE vs retrained (within ±10%)",
         "Unlearning time / retraining time (≤ 10%)", "Overall"], rows))
    return out


def table_sweep(sweep, sizes, n10):
    agg = aggregate(sweep, keys=("lr", "steps", "lam"))
    o, r = sizes[n10]["original"], sizes[n10]["retrained"]
    rows = []
    for (lr, steps, lam), s in sorted(agg.items()):
        rows.append([f"{lr:g}", int(steps), f"{lam:g}", fmt(s["mse_retain"], 1e3, 3), f"{s['mse_retain'][0] / o['mse_retain'][0] - 1:+.1%}",
                     fmt(s["mse_forget"], 1e3, 3), f"{s['mse_forget'][0] / r['mse_forget'][0] - 1:+.1%}",
                     fmt(s["auc_logistic"], 1, 3), f"{s['frac_forget_below_tau'][0]:.2f}"])
    write("table6_strength_sweep", md_table(
        ["lr", "steps", "λ", "Retain MSE (×10⁻³)", "vs original", "Forget MSE (×10⁻³)", "vs retrained",
         "Forget MIA AUC", "Frac. forget below τ"], rows))
    return agg


def table_class(class_rows, digit):
    agg = by_size(class_rows)
    (n, s), = agg.items()
    rows = [[LABEL[m]] + [fmt(s[m][k], sc, d) for k, _, _, sc, d in RECON_METRICS] for m in MODELS]
    write("table7_class_level", md_table(["Model"] + [lab for _, lab, _, _, _ in RECON_METRICS], rows))
    return s


def main():
    cfg = load_config()
    main_rows = read_rows("main.csv")
    sizes = by_size(main_rows)
    n10 = int(round(0.10 * cfg["data"]["n_train"]))
    table1(sizes, n10)
    table2(sizes)
    table3(sizes)
    table4(sizes)
    succ = table5(sizes, cfg)
    sweep, agg = read_rows("sweep.csv"), None
    if sweep:
        agg = table_sweep(sweep, sizes, n10)
    class_rows, class_stats = read_rows("class.csv"), None
    if class_rows:
        class_stats = table_class(class_rows, cfg["class_extension"]["digit"])
    scaled, scaled_out = read_rows("scaled.csv"), None
    if scaled:
        scaled_out = table_scaled(scaled, sizes, cfg)
    write_numbers(sizes, succ, agg, scaled_out, class_stats, cfg)
    update_readme()
    for p in sorted(MD_DIR.glob("*.md")):
        print(f"## {p.stem}\n{p.read_text()}")


def table_scaled(scaled, sizes, cfg):
    """Post-hoc scaled-steps run, checked against the same baselines as the main grid."""
    agg = by_size(scaled)
    rows, out = [], {}
    for n, s in agg.items():
        stats = dict(sizes[n])
        stats["unlearned"] = s["unlearned"]
        checks, v = success(stats, cfg)
        out[n] = {"checks": checks, "values": v, "all": all(checks.values()), "steps": s["unlearned"]["steps"][0]}
        mark = lambda ok: "pass" if ok else "**FAIL**"
        rows.append([f"{n} ({n / 500:.0f}%)", f"{s['unlearned']['steps'][0]:.0f}",
                     f"{v['auc_unlearned']:.3f} vs {v['auc_retrained']:.3f}: {mark(checks['auc'])}",
                     f"{v['retain_mse_rel']:+.1%}: {mark(checks['retain_mse'])}",
                     f"{v['forget_mse_rel']:+.1%}: {mark(checks['forget_mse'])}",
                     f"{v['time_frac']:.1%}: {mark(checks['time'])}",
                     "**success**" if out[n]["all"] else "**failure**"])
    write("table8_scaled_steps_posthoc", md_table(
        ["Forget set", "Steps", "Forget AUC, unlearned vs retrained", "Retain MSE vs original",
         "Forget MSE vs retrained", "Time / retraining", "Overall"], rows))
    return out


SIZE_WORD = {500: "One", 2500: "Five", 5000: "Ten", 10000: "Twenty"}
MODEL_WORD = {"original": "Orig", "retrained": "Ret", "reference": "Ref", "unlearned": "Unl"}
METRIC_WORD = {  # column -> (macro stem, scale, decimals)
    "auc_logistic": ("Auc", 1, 3), "auc_threshold": ("AucThr", 1, 3), "auc_attack_train": ("AucTrain", 1, 3),
    "mse_retain": ("MseRetain", 1e3, 2), "mse_forget": ("MseForget", 1e3, 2), "mse_test": ("MseTest", 1e3, 2),
    "mse_val": ("MseVal", 1e3, 2), "psnr_retain": ("PsnrRetain", 1, 2), "psnr_forget": ("PsnrForget", 1, 2),
    "psnr_test": ("PsnrTest", 1, 2), "time_s": ("Time", 1, 1), "disagree_forget": ("DisForget", 1, 2),
    "disagree_retain": ("DisRetain", 1, 2), "disagree_test": ("DisTest", 1, 2),
    "disagree_forget_noise": ("DisNoise", 1, 2), "param_dist": ("ParamDist", 1, 1),
    "frac_forget_below_tau": ("FracBelow", 1, 2),
}


def write_numbers(sizes, succ, sweep_agg, scaled_out, class_stats, cfg):
    """Numbers quoted in the report, as LaTeX macros (report/numbers.tex)."""
    defs = []

    def d(name, value):
        defs.append(f"\\newcommand{{\\{name}}}{{{value}}}")

    def pct(x):
        return f"{x * 100:+.1f}\\%"

    for n, s in sizes.items():
        sw = SIZE_WORD[n]
        for m, st in s.items():
            for col, (stem, sc, dg) in METRIC_WORD.items():
                if col in st:
                    d(f"{stem}{MODEL_WORD[m]}{sw}", f"{st[col][0] * sc:.{dg}f}")
                    d(f"{stem}{MODEL_WORD[m]}{sw}Sd", f"{st[col][1] * sc:.{dg}f}")
        v = succ[n]["values"]
        d(f"RetainRel{sw}", pct(v["retain_mse_rel"]))
        d(f"ForgetRel{sw}", pct(v["forget_mse_rel"]))
        d(f"AucGap{sw}", f"{v['auc_gap']:+.3f}")
        d(f"TimeFrac{sw}", f"{v['time_frac'] * 100:.1f}\\%")
        d(f"Speedup{sw}", f"{1 / v['time_frac']:.0f}")
        d(f"Exposures{sw}", f"{cfg['unlearn']['steps'] * cfg['unlearn']['forget_batch'] / n:.1f}")
        d(f"Verdict{sw}", "success" if succ[n]["all"] else "failure")
    lk = json.loads((RESULTS_DIR / "leakage.json").read_text())
    tu = json.loads((ROOT / "configs" / "tuned.json").read_text())
    d("LeakAuc", f"{lk['auc_logistic']:.3f}")
    d("LeakAucThr", f"{lk['auc_threshold']:.3f}")
    d("LeakMin", f"{lk['leakage_min_auc']:.2f}")
    d("LeakMseRetain", f"{lk['mse_train_retain'] * 1e3:.2f}")
    d("LeakMseTest", f"{lk['mse_test'] * 1e3:.2f}")
    d("TauZero", f"{lk['tau'] * 1e3:.2f}")
    d("TunedSteps", f"{tu['unlearn']['steps']}")
    d("TunedLam", f"{tu['unlearn']['lam']:g}")
    d("TunedValRel", pct(tu["selected_on"]["val_mse_rel"]))
    d("TunedForget", f"{tu['selected_on']['forget_mse'] * 1e3:.2f}")
    d("NSuccess", str(sum(v["all"] for v in succ.values())))
    if sweep_agg:
        n10 = int(round(0.10 * cfg["data"]["n_train"]))
        ok = []
        for key, s in sweep_agg.items():
            st = dict(sizes[n10])
            st["unlearned"] = s
            checks, _ = success(st, cfg)
            if all(checks.values()):
                ok.append(key)
        d("SweepN", str(len(sweep_agg)))
        d("SweepNSuccess", str(len(ok)))
        lam2 = [s for k, s in sweep_agg.items() if k[2] == 2.0]
        d("SweepLamTwoRetainRelMin", pct(min(s["mse_retain"][0] for s in lam2) / sizes[n10]["original"]["mse_retain"][0] - 1))
        d("SweepAucMin", f"{min(s['auc_logistic'][0] for s in sweep_agg.values()):.3f}")
        d("SweepAucMax", f"{max(s['auc_logistic'][0] for s in sweep_agg.values()):.3f}")
    if scaled_out:
        for n, v in scaled_out.items():
            sw = SIZE_WORD[n]
            d(f"ScSteps{sw}", f"{v['steps']:.0f}")
            d(f"ScAuc{sw}", f"{v['values']['auc_unlearned']:.3f}")
            d(f"ScForgetRel{sw}", pct(v["values"]["forget_mse_rel"]))
            d(f"ScRetainRel{sw}", pct(v["values"]["retain_mse_rel"]))
            d(f"ScVerdict{sw}", "success" if v["all"] else "failure")
        d("ScNSuccess", str(sum(v["all"] for v in scaled_out.values())))
    if class_stats:
        for m, st in class_stats.items():
            for col in ("mse_forget", "auc_logistic", "mse_retain", "mse_test", "time_s"):
                stem, sc, dg = METRIC_WORD[col]
                d(f"Cls{stem}{MODEL_WORD[m]}", f"{st[col][0] * sc:.{dg}f}")
                d(f"Cls{stem}{MODEL_WORD[m]}Sd", f"{st[col][1] * sc:.{dg}f}")
        d("ClsN", f"{cfg['data']['n_train'] - class_stats['retrained']['n_train_samples'][0]:.0f}")
        per_digit = aggregate(read_rows("class_per_digit.csv"), keys=("model", "digit"))
        digit = float(cfg["class_extension"]["digit"])
        for m in ("original", "retrained", "unlearned"):
            d(f"ClsTestDigit{MODEL_WORD[m]}", f"{per_digit[(m, digit)]['mse_test'][0] * 1e3:.2f}")
        d("ClsForgetRelUnl", pct(class_stats["unlearned"]["mse_forget"][0] / class_stats["retrained"]["mse_forget"][0] - 1))
    diff = read_rows("difficulty.csv")  # written by src.feature_analysis
    if diff:
        n10 = int(round(0.10 * cfg["data"]["n_train"]))
        agg = aggregate([r for r in diff if int(r["n_forget"]) == n10], keys=("quintile",))
        for q, word in ((1.0, "One"), (5.0, "Five")):
            d(f"DiffQ{word}Orig", f"{agg[(q,)]['orig_over_ret'][0]:.2f}")
            d(f"DiffQ{word}Unl", f"{agg[(q,)]['unl_over_ret'][0]:.2f}")
            d(f"DiffQ{word}Frac", f"{100 * agg[(q,)]['frac_orig_below_tau'][0]:.0f}\\%")
    feat = read_rows("feature_auc.csv")
    if feat:
        agg = aggregate(feat, keys=("model", "feature"))
        for m in ("unlearned", "retrained"):
            d(f"FeatMax{MODEL_WORD[m]}", f"{max(agg[(m, f)]['auc_forget_vs_test'][0] for f in ('mse', 'mae', 'z_norm', 'z_var')):.3f}")
    # criteria (a)-(c) applied to the seed reference
    sc = cfg["success"]
    ref_ok = 0
    for n, s in sizes.items():
        o, r, ref = s["original"], s["retrained"], s["reference"]
        ref_ok += (abs(ref["auc_logistic"][0] - r["auc_logistic"][0]) <= sc["auc_tol"]
                   and ref["mse_retain"][0] <= (1 + sc["retain_mse_rel"]) * o["mse_retain"][0]
                   and abs(ref["mse_forget"][0] - r["mse_forget"][0]) <= sc["forget_mse_rel"] * r["mse_forget"][0])
    d("RefPassesABC", str(ref_ok))
    n10 = int(round(0.10 * cfg["data"]["n_train"]))
    r10 = sizes[n10]["retrained"]["mse_forget"]
    d("RetForgetCvTen", f"{100 * r10[1] / r10[0]:.1f}\\%")
    shift = read_rows("latent_shift.csv")
    if shift:
        agg = aggregate([r for r in shift if r["model"] == "unlearned"], keys=("set",))
        out = {k[0]: v["output_shift"][0] for k, v in agg.items()}
        d("LatShiftUnl", f"{100 * np.mean([v['rel_latent_shift'][0] for v in agg.values()]):.1f}\\%")
        for st in ("retained", "forgotten", "unseen"):
            d(f"OutShift{st.capitalize()}", f"{out[st]:.2f}")
        specific = (out["forgotten"] - (out["retained"] + out["unseen"]) / 2) / out["forgotten"]
        d("OutShiftSpecific", f"{100 * specific:.0f}\\%")
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    (TEX_DIR.parent / "numbers.tex").write_text(
        "% Generated by python -m src.tables from results/*.csv. Do not edit by hand.\n" + "\n".join(defs) + "\n")


def update_readme():
    """Replace each <!-- table:NAME --> ... <!-- /table --> block in README.md with results/tables/NAME.md."""
    readme = ROOT / "README.md"
    if not readme.exists():
        return
    text = readme.read_text()
    for p in sorted(MD_DIR.glob("*.md")):
        start, end = f"<!-- table:{p.stem} -->", "<!-- /table -->"
        i = text.find(start)
        if i < 0:
            continue
        j = text.find(end, i)
        text = text[: i + len(start)] + "\n" + p.read_text() + text[j:]
    readme.write_text(text)


if __name__ == "__main__":
    main()

"""Membership-inference attack on reconstruction and latent features.

Trained per model on D_retain (members) vs validation images (non-members), evaluated on
D_forget vs an equal-size test subset. An MSE-only threshold attack is reported alongside.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit

from .metrics import sample_stats

FEATURES = ("mse", "mae", "z_norm", "z_var")


def features(params, x):
    stats = sample_stats(params, x)
    return np.stack([stats[k] for k in FEATURES], axis=1).astype(np.float64)


def fit_logistic(f, y, l2=1e-4):
    """Logistic regression on standardised features (L-BFGS). Returns (score_fn, weights)."""
    mu, sd = f.mean(axis=0), f.std(axis=0) + 1e-12
    z = np.hstack([(f - mu) / sd, np.ones((len(f), 1))])

    def nll(w):
        s = z @ w
        loss = -np.mean(y * log_expit(s) + (1 - y) * log_expit(-s)) + 0.5 * l2 * np.sum(w[:-1] ** 2)
        grad = z.T @ (expit(s) - y) / len(y)
        grad[:-1] += l2 * w[:-1]
        return loss, grad

    w = minimize(nll, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B").x
    return lambda g: np.hstack([(g - mu) / sd, np.ones((len(g), 1))]) @ w, w


def roc_curve(scores, labels):
    """ROC points (fpr, tpr), one per distinct score."""
    order = np.argsort(-scores, kind="mergesort")
    s, y = scores[order], labels[order].astype(np.float64)
    last_of_tie = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp, fp = np.cumsum(y)[last_of_tie], np.cumsum(1 - y)[last_of_tie]
    return np.r_[0.0, fp / fp[-1]], np.r_[0.0, tp / tp[-1]]


def roc_auc(scores, labels):
    """Trapezoidal ROC AUC; ties count 1/2, matching the Mann-Whitney U statistic."""
    fpr, tpr = roc_curve(np.asarray(scores, np.float64), np.asarray(labels))
    return float(np.trapezoid(tpr, fpr))


def attack_sets(n_retain, n_val, n_forget, n_test, rng, cfg):
    """Index draws for the attack-training members/non-members and the test comparison subset."""
    m = cfg["mia"]
    return {
        "member": rng.choice(n_retain, size=min(m["n_member"], n_retain), replace=False),
        "nonmember": rng.choice(n_val, size=min(m["n_nonmember"], n_val), replace=False),
        "test": rng.choice(n_test, size=min(n_forget, n_test), replace=False),
    }


def run_mia(params, x_retain, x_val, x_forget, x_test, sets):
    """Fit the attack on retain-vs-val for this model, then score forget-vs-test."""
    f_tr = np.vstack([features(params, x_retain[sets["member"]]), features(params, x_val[sets["nonmember"]])])
    y_tr = np.r_[np.ones(len(sets["member"])), np.zeros(len(sets["nonmember"]))]
    score, w = fit_logistic(f_tr, y_tr)

    f_forget, f_test = features(params, x_forget), features(params, x_test[sets["test"]])
    f_ev = np.vstack([f_forget, f_test])
    y_ev = np.r_[np.ones(len(f_forget)), np.zeros(len(f_test))]
    s_ev = score(f_ev)
    fpr, tpr = roc_curve(s_ev, y_ev)
    return {
        "auc_logistic": roc_auc(s_ev, y_ev),
        "auc_threshold": roc_auc(-f_ev[:, 0], y_ev),
        "auc_attack_train": roc_auc(score(f_tr), y_tr),
        "weights": w, "fpr": fpr, "tpr": tpr,
        "forget_mse": f_forget[:, 0], "test_mse": f_test[:, 0],
    }

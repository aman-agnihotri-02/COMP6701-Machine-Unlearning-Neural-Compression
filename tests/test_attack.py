import unittest

import numpy as np
from scipy.stats import mannwhitneyu

from src.attack import fit_logistic, roc_auc, roc_curve


def mann_whitney_auc(scores, labels):
    pos, neg = scores[labels == 1], scores[labels == 0]
    u = mannwhitneyu(pos, neg, alternative="two-sided").statistic
    return u / (len(pos) * len(neg))


class TestAUC(unittest.TestCase):
    def test_matches_mann_whitney_continuous(self):
        rng = np.random.default_rng(0)
        for shift in (0.0, 0.3, 1.5, -0.5):
            labels = np.r_[np.ones(700), np.zeros(1300)]
            scores = rng.normal(size=2000) + shift * labels
            self.assertAlmostEqual(roc_auc(scores, labels), mann_whitney_auc(scores, labels), places=12)

    def test_matches_mann_whitney_with_ties(self):
        rng = np.random.default_rng(1)
        labels = rng.integers(0, 2, size=3000)
        scores = rng.integers(0, 6, size=3000) + labels  # many tied scores
        self.assertAlmostEqual(roc_auc(scores, labels), mann_whitney_auc(scores, labels), places=12)

    def test_extremes_and_roc_shape(self):
        labels = np.r_[np.ones(50), np.zeros(50)]
        scores = np.r_[np.arange(50) + 100.0, np.arange(50)]
        self.assertEqual(roc_auc(scores, labels), 1.0)
        self.assertEqual(roc_auc(-scores, labels), 0.0)
        self.assertEqual(roc_auc(np.zeros(100), labels), 0.5)
        fpr, tpr = roc_curve(scores, labels)
        self.assertEqual((fpr[0], tpr[0], fpr[-1], tpr[-1]), (0.0, 0.0, 1.0, 1.0))
        self.assertTrue((np.diff(fpr) >= 0).all() and (np.diff(tpr) >= 0).all())


class TestLogistic(unittest.TestCase):
    def test_recovers_informative_feature(self):
        rng = np.random.default_rng(2)
        y = np.r_[np.ones(2000), np.zeros(2000)]
        f = rng.normal(size=(4000, 4))
        f[:, 1] += 2.0 * y  # only feature 1 carries signal, at a large scale offset
        f[:, 3] = 1000.0 + 50.0 * f[:, 3]
        score, w = fit_logistic(f, y)
        self.assertGreater(roc_auc(score(f), y), 0.9)
        self.assertEqual(int(np.argmax(np.abs(w[:-1]))), 1)


if __name__ == "__main__":
    unittest.main()

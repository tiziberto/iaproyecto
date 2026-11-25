"""Pruebas de rx-reponderar: pesos que llevan la validación a la mezcla de estudios previos del test."""

import unittest

import numpy as np

from rx_torax.evaluation.metrics import best_threshold, binary_metrics, roc_auc
from rx_torax.evaluation.reweight import (STRATA, best_weighted_threshold, mix_weights, weighted_auc,
                                          weighted_metrics)


class ReweightTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.labels = np.array([1] * 40 + [0] * 60)
        self.strata = rng.choice(STRATA, 100, p=[0.4, 0.4, 0.2])
        self.scores = np.round(np.clip(self.labels * 0.35 + rng.random(100) * 0.65, 0, 1), 2)

    def test_weights_give_the_target_mix_within_each_class(self):
        target_labels = np.array([1] * 50 + [0] * 50)
        target_strata = np.array(['10+'] * 30 + ['1-9'] * 15 + ['0'] * 5 + ['0'] * 25 + ['1-9'] * 20 + ['10+'] * 5)
        weights = mix_weights(self.labels, self.strata, target_labels, target_strata)
        for label in (0, 1):
            inside = self.labels == label
            self.assertAlmostEqual(weights[inside].sum(), inside.sum())
            for stratum in STRATA:
                share = weights[inside & (self.strata == stratum)].sum() / weights[inside].sum()
                self.assertAlmostEqual(share, np.mean(target_strata[target_labels == label] == stratum))

    def test_unit_weights_match_the_unweighted_metrics(self):
        ones = np.ones(100)
        plain = binary_metrics(self.labels, self.scores, 0.5)
        weighted = weighted_metrics(self.labels, self.scores, 0.5, ones)
        for key in weighted:
            self.assertAlmostEqual(weighted[key], plain[key])
        self.assertAlmostEqual(weighted_auc(self.labels, self.scores, ones), roc_auc(self.labels, self.scores))
        self.assertEqual(best_weighted_threshold(self.labels, self.scores, ones),
                         best_threshold(self.labels, self.scores))

    def test_a_weight_of_two_counts_like_a_repeated_image(self):
        weights = np.where(self.strata == '10+', 2.0, 1.0)
        repeated = np.concatenate([np.arange(100), np.flatnonzero(self.strata == '10+')])
        labels, scores = self.labels[repeated], self.scores[repeated]
        weighted = weighted_metrics(self.labels, self.scores, 0.5, weights)
        plain = binary_metrics(labels, scores, 0.5)
        for key in weighted:
            self.assertAlmostEqual(weighted[key], plain[key])
        self.assertAlmostEqual(weighted_auc(self.labels, self.scores, weights), roc_auc(labels, scores))
        self.assertEqual(best_weighted_threshold(self.labels, self.scores, weights), best_threshold(labels, scores))

    def test_a_group_missing_in_validation_cannot_be_reweighted(self):
        strata = np.where(self.strata == '10+', '1-9', self.strata)
        with self.assertRaisesRegex(ValueError, '10\\+'):
            mix_weights(self.labels, strata, self.labels, self.strata)


if __name__ == '__main__':
    unittest.main()

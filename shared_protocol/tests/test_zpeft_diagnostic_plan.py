"""Synthetic checks for a proposed diagnostic, not new detector behaviour."""
import unittest
import importlib.util

HAVE = all(importlib.util.find_spec(name) for name in ('numpy', 'sklearn'))


def setUpModule():
    if HAVE:
        global np, Design, conditional_permutation_check, monte_carlo_pvalue
        global permute_within_blocks, synthetic_case, validate_blocks
        import numpy as np
        from notebooks.zpeft_diagnostic_plan import (
            Design, conditional_permutation_check, monte_carlo_pvalue,
            permute_within_blocks, synthetic_case, validate_blocks)


@unittest.skipUnless(HAVE, 'needs numpy and scikit-learn')
class DiagnosticPlanTests(unittest.TestCase):
    def test_null_preserves_each_mixed_group_class_count(self):
        _,y,g=synthetic_case()
        permuted=permute_within_blocks(y,g,np.random.default_rng(42))
        self.assertFalse(np.array_equal(y,permuted))
        for group in np.unique(g):
            self.assertEqual(sorted(y[g==group]),sorted(permuted[g==group]))

    def test_nested_recipe_blocks_cannot_cross_leakage_groups(self):
        with self.assertRaisesRegex(ValueError,'cross leakage'):
            validate_blocks(np.array([0,1,0,1]),[0,0,1,1],['same']*4)

    def test_pure_label_blocks_are_rejected(self):
        with self.assertRaisesRegex(ValueError,'degenerate'):
            validate_blocks([0,0,1,1],[0,0,1,1],[0,0,1,1])

    def test_plus_one_probability_and_ties(self):
        self.assertEqual(monte_carlo_pvalue(1,[.2,.3]),1/3)
        self.assertEqual(monte_carlo_pvalue(1,[1,1]),1)

    def test_synthetic_signal_beats_conditional_null(self):
        x,y,g=synthetic_case()
        result=conditional_permutation_check(x,y,g,design=Design(permutations=9,cv_folds=3),
                                             grid=[(.1,None)])
        self.assertEqual(result['observed']['mean_auc'],1)
        self.assertLess(max(result['null']),1)
        self.assertEqual(result['pvalue'],.1)
        self.assertFalse(result['validation_used'])
        self.assertEqual(result['fold_fits'],30)


if __name__=='__main__':
    unittest.main()

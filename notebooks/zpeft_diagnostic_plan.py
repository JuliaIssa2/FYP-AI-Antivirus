"""Prepared train-only conditional-permutation diagnostic; real-data execution needs approval.

The CLI accepts synthetic data ONLY and cannot load checkpoints, bundles, models or
feature files. The array API is a prepared experiment, not permission to execute it
on development inputs. Do not use calibration, validation or protected records here.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from shared_protocol.detectors.zpeft.train import (
    C_GRID, CLASS_WEIGHTS, ZPeftConfig, _grouped_folds, _pipeline)


@dataclass(frozen=True)
class Design:
    permutations: int = 199
    seed: int = 20261203
    cv_folds: int = 5


def validate_blocks(y, groups, blocks):
    y = np.asarray(y)
    groups, blocks = np.asarray(groups), np.asarray(blocks)
    if y.ndim != 1 or groups.shape != y.shape or blocks.shape != y.shape:
        raise ValueError("One label, leakage group and exchangeability block per row")
    if set(y.tolist()) != {0, 1}:
        raise ValueError("Both binary classes are required")
    movable = 0
    for block in np.unique(blocks):
        ix = blocks == block
        if len(set(groups[ix])) != 1:
            raise ValueError("An exchangeability block cannot cross leakage groups")
        movable += len(set(y[ix])) == 2
    if not movable:
        raise ValueError("No mixed-label exchangeability block; this null is degenerate")
    return y.astype(int), groups, blocks


def permute_within_blocks(y, blocks, rng):
    result = np.asarray(y).copy()
    for block in np.unique(blocks):
        ix = np.flatnonzero(blocks == block)
        result[ix] = rng.permutation(result[ix])
    return result


def monte_carlo_pvalue(observed, null):
    values = np.asarray(null, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Finite nonempty null statistics required")
    return float((1 + np.sum(values >= observed)) / (len(values) + 1))


def selected_cv_auc(x, y, groups, folds, cfg, grid):
    """Repeat the entire selection; every pipeline creates its own fold-local scaler."""
    seen = []
    for tr, te in folds:
        if set(groups[tr]) & set(groups[te]):
            raise ValueError("A leakage group crosses a CV boundary")
        if set(y[tr]) != {0, 1} or set(y[te]) != {0, 1}:
            raise ValueError("Every fold must have both classes; never silently drop a fold")
        seen.extend(te)
    if sorted(seen) != list(range(len(y))):
        raise ValueError("Every training row must appear in exactly one test fold")
    candidates = []
    for c, cw in grid:
        aucs = []
        for tr, te in folds:
            pipe = _pipeline(c, cw, cfg).fit(x[tr], y[tr])
            aucs.append(float(roc_auc_score(y[te], pipe.decision_function(x[te]))))
        candidates.append({'C':c, 'class_weight':cw, 'mean_auc':float(np.mean(aucs))})
    return sorted(candidates, key=lambda r:(-r['mean_auc'],r['C'],str(r['class_weight'])))[0]


def conditional_permutation_check(x, y, groups, *, blocks=None, design=Design(), grid=None):
    """Prepared API. Only synthetic callers are authorized until Julia approves real use.

    Fixed group folds are formed once before permutation. Within-block class counts
    and their containing group counts are invariant, so class strata do not change.
    An approved stronger recipe-conditional null may supply nested group/recipe blocks.
    This null cannot test between-group task/recipe shortcuts by itself.
    """
    if design.permutations < 1:
        raise ValueError("Choose the replicate count before execution")
    y, groups, blocks = validate_blocks(y, groups, groups if blocks is None else blocks)
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[0] != len(y) or not np.isfinite(x).all():
        raise ValueError("Finite training feature matrix required")
    cfg = ZPeftConfig(cv_folds=design.cv_folds)
    folds = _grouped_folds(y,groups,cfg.cv_folds,cfg.seed)
    grid = tuple(grid) if grid is not None else tuple((c,cw) for cw in CLASS_WEIGHTS for c in C_GRID)
    if not grid:
        raise ValueError("Empty hyperparameter grid")
    observed = selected_cv_auc(x,y,groups,folds,cfg,grid)
    rng = np.random.default_rng(design.seed)
    null = []
    for _ in range(design.permutations):
        permuted = permute_within_blocks(y,blocks,rng)
        null.append(selected_cv_auc(x,permuted,groups,folds,cfg,grid)['mean_auc'])
    return {'statistic':'selected unweighted mean grouped-CV AUROC',
            'observed':observed,'null':null,'pvalue':monte_carlo_pvalue(observed['mean_auc'],null),
            'permutations':design.permutations,'seed':design.seed,'folds':len(folds),
            'grid_candidates':len(grid),'fold_fits':(1+design.permutations)*len(grid)*len(folds),
            'validation_used':False,'calibration_used':False,
            'warning':'Conditional label exchangeability is an assumption; not a generalisation test.'}


def synthetic_case(seed=17):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(12),4)
    y = np.tile([0,1,1,1],12)
    x = rng.normal(0,.2,(len(y),12))
    x[:,:3] += y[:,None]*3
    return x,y,groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--synthetic-check',action='store_true',required=True)
    args = parser.parse_args()
    x,y,groups = synthetic_case()
    result = conditional_permutation_check(x,y,groups,design=Design(permutations=9,cv_folds=3))
    result['data_kind']='synthetic only; no real experiment executed'
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()

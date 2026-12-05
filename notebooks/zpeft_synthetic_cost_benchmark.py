"""Synthetic-only cost benchmark reconstructed from the Dec 4 receipt.
No input files, model weights, feature extraction or real metadata are accepted.
Linux process peak RSS is reported in MiB.
"""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import json
import resource
import time
import warnings
import itertools
import numpy as np
import scipy
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def main():
    rng = np.random.default_rng(20261203)
    # 26 mixed blocks: 25 x 7 plus one x 7 = 182, nested in 22 groups.
    blocks = np.repeat(np.arange(26), 7)
    groups = blocks % 22
    y = np.tile([0, 0, 0, 1, 1, 1, 1], 26)
    x = rng.normal(size=(182, 49152))
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0).split(x, y, groups))
    assert sorted(np.concatenate([te for _, te in folds]).tolist()) == list(range(len(y)))
    perm = y.copy()
    for block in np.unique(blocks):
        ix = np.flatnonzero(blocks == block)
        perm[ix] = rng.permutation(y[ix])
    timings = []
    fits = 0
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        for labels in (y, perm):
            start = time.perf_counter()
            candidates = []
            for c, cw in itertools.product([.001,.01,.1,1,10,100], [None,"balanced"]):
                aucs = []
                for tr, te in folds:
                    assert not set(groups[tr]) & set(groups[te])
                    assert set(labels[tr]) == set(labels[te]) == {0,1}
                    model = make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight=cw, solver="lbfgs", max_iter=5000, tol=1e-4, random_state=0))
                    model.fit(x[tr], labels[tr])
                    fits += 1
                    scores = model.decision_function(x[te])
                    if not np.isfinite(scores).all():
                        raise ValueError("Nonfinite scores")
                    aucs.append(roc_auc_score(labels[te], scores))
                candidates.append((-float(np.mean(aucs)), c, str(cw)))
            min(candidates)
            timings.append(time.perf_counter()-start)
    print(json.dumps({"data":"synthetic only; reconstructed benchmark", "fits":fits, "seconds":timings, "total_seconds":sum(timings), "peak_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, "numpy":np.__version__, "scipy":scipy.__version__, "sklearn":sklearn.__version__}, indent=2))
if __name__ == "__main__":
    main()

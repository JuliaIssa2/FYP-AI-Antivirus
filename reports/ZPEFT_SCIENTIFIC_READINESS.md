# Z-PEFT scientific assessment and comparison readiness

3 December 2026. Continuation from `roua/zpeft-development-experiments`. The current comparison is **retrained PEFTGuard, Z-PEFT-style and spectral**, as confirmed by Roua; one-class is excluded from this plan. The scientific audit is published separately from the baseline implementation changes. No new real-data model fit, feature extraction, rescoring, label-permutation experiment, calibration or protected assessment was executed in this continuation.

## Verdict

**Z-PEFT is conditionally ready as an implementation candidate for the formal comparison, not yet ready to claim distribution-shift performance or start an official run.** Its v1 ranking is authenticated and reproducible on the supplied development cohort. Neither a software defect causing AUROC 1.0 nor leakage of protected outcomes has been established. The benchmark is small and narrow enough that overfitting, magnitude shortcuts and recipe/payload dependence remain plausible. These need controlled tests, not changes made to force AUROC downward.

Before formal execution, obtain an authenticated approved dataset/binding, experiment authorization and fixed source/configuration; resolve the manual source/fold preflight checks below; then refit, calibrate and freeze without examining protected outcomes. Common evaluation conditions and custodian access are required for all three methods. The detailed gated workflow is in [the v2 execution plan](ZPEFT_V2_EXECUTION_PLAN.md).

## 1. Publication and existing evidence

The requested six-file publication was already completed, so no duplicate branch/PR was created in this continuation. [PR #19](https://github.com/JuliaIssa2/FYP-AI-Antivirus/pull/19) is merged, with publication commit `32c58280409a541b4f58e6814c2679fba1cede67` and merge `3cc5a0c98b70c5e460f6af96d9c1ad72116650cf`. It used a clean `roua/zpeft-publication` branch from then-current main `bcfafafa60f8963d3df357a01e0ee62561aae293`. Roua explicitly authorized that earlier merge. That baseline publication is preserved; Roua subsequently authorized a separate commit/push/merge for the scientific audit and synthetic diagnostic preparation.

Exactly these files were published:

| Path | Purpose |
| --- | --- |
| `shared_protocol/detectors/peftguard/converter.py` | Bounded snapshot loading and BF16 decoding |
| `shared_protocol/detectors/zpeft/train.py` | Authenticated extraction and saved diagnostics |
| `shared_protocol/tests/test_zz_zpeft.py` | Regression coverage |
| `notebooks/zpeft_fit.ipynb` | Cache-off workflow and private artifact preservation |
| `shared_protocol/PHASE5_ZPEFT.md` | Method assumptions and limits |
| `reports/ZPEFT_DEVELOPMENT_VERIFICATION.md` | Sanitized verification record |

Reviewed three-file code patch: **18,170 bytes**, SHA256 `8354476c2122f8d1bb1b16b599a71cffc57e36ac18d2db5dd767a61167f92fdd`. Corrected Z-PEFT source identity: `33804ebcf2d9df7ab4d9be931e0247f7347f1f176ba76a9a7c8d29e4a5714fbe`. Fresh exact-base and publication-branch checks preserved both. Git apply/check and complete diff/notebook/privacy checks passed; the merged tree equalled the tested publication tree. No private model, checkpoint, per-adapter score/label, real adapter ID, machine path or custody receipt was published.

Publication tests: **18/18 focused Z-PEFT passed; 244 shared tests = 220 passed, 24 skipped, no failures/errors**. The shared publication run took 25.683 seconds; timing is not a cross-detector resource benchmark. [The 24-test inventory](ZPEFT_SKIPPED_TESTS.md) identifies every skip: 21 missing-Torch checks (19 PEFTGuard, one spectral extraction, one one-class BF16 fixture), two Windows symlink-privilege checks and one optional pandas parity check. Missing tests are not passes. The standalone Z-PEFT BF16/mixed-F32 regression passed without Torch. No package installation or unrelated detector changes were made merely to clear this inventory.

Sandra's pinned PEFTGuard experiment remains tied to its immutable reviewed source, regardless of subsequent main changes. No checkpoint or source migration was performed. Previously verified exact F32 factor parity on the 24 development validation checkpoints supports decoder compatibility on that cohort; it does not establish GPU training/reload compatibility. Run the skipped relevant tests in Sandra's intended dependency/hardware environment before migrating a future PEFTGuard experiment.

The original 13-file v1 handoff and four original-run artifacts remain unchanged. Julia directly confirmed acceptance as a preserved **development-only, artifact/score-verified** result, not independent training replay, protected evaluation, generalisation evidence or a freeze. Earlier read-only re-extraction of the 24 validation adapters reproduced scores within 3.553e-15. This continuation reuses that verified evidence rather than rerunning it.

## 2. Paper-to-code verification

Source: Pitzalis et al., *Z-PEFT: Zero-shot Backdoor Detection in Parameter-Efficient Fine-Tuning via Canonical Spectral Signatures*, **arXiv:2608.02271v1**, submitted 3 August 2026. The earlier verification used the original arXiv HTML directly, not a secondary summary. In the [official HTML](https://arxiv.org/html/2608.02271v1), the section is **C Classifier Hyperparameter Selection**, Table 8; its corresponding location is **PDF page 11 of 11**, heading **Classifier Hyperparameter Selection**, Table 8 ([original v1 PDF](https://arxiv.org/pdf/2608.02271v1#page=11)). PDF pagination was checked afterward in response to the source-verification question. Methodology and classifier-grid alignment were checked against this original version. The following compact specification was checked directly against the source; the implementation audit follows separately.

| Paper component | Checked specification |
| --- | --- |
| Update blocks | Head-wise Q, V and compatible Q+V sum, using BA |
| Spectrum | Reduced QR factors followed by small SVD |
| Descriptor | Top eight singular values, energy, L2, L1, stable rank, entropy, effective rank, concentration, excess kurtosis |
| Learning | StandardScaler and L2 logistic regression |
| Appendix C | C={.001,.01,.1,1,10,100}, weights={None,balanced}, lbfgs, 5000 iterations; select by mean train-CV AUROC |
| Operating threshold | Paper uses known test-positive count; shared protocol uses benign-only conformal calibration |

Implementation trace: `features.py` functions `head_singular_values`, `descriptors`, `extract_features`; `train.py` functions `_pipeline`, `_grouped_folds`, `fit`; `model.py` NumPy `raw_score`; shared `calibration.py` order statistic. The existing dense-SVD/independent-descriptor and NumPy/sklearn parity tests exercise these definitions. This is code/formula alignment, not reproduction against authors' released feature vectors or training artifacts.

Explicit implementation assumptions and deviations:

- The supported baseline is Llama-2-7B, rank 16, exactly q_proj/v_proj, 32 layers and 32 heads. It does not reproduce the paper's multi-architecture/rank/adapter-method study.
- Ordering is layer, then q/v/q+v, then head, then 16 descriptors. Q+V is a sum implemented by factor concatenation, not stacked final update rows or an average.
- The first eight slots are sorted and padded when necessary. Moments use the reduced spectrum: up to 16 values for Q/V and 32 for Q+V, rather than padding every spectrum to 128. Extra exact zeros alter population kurtosis, not entropy. The paper's precise zero-spectrum convention is not fully pinned.
- Entropy uses natural logarithms and probabilities proportional to singular values, not squared energy. Kurtosis uses population moments and excess minus three. An all-zero block returns all zeros, including effective rank; constant-spectrum kurtosis is set to zero. These degenerate-case conventions are explicit local choices.
- Loading yields float32 factors; QR/SVD/statistics and frozen linear scoring use float64. Products use plain BA without additional alpha/r scaling. This matches the stated formula but does not remove recipe-induced magnitude variation already learned into factors.
- Five shuffled StratifiedGroupKFold folds use leakage groups and seed zero; each fold gets a new scaler. Mean fold AUROC is unweighted despite unequal fold sizes. Tie-breaking favors smaller C and then the class-weight string; None won the recorded tie. These detailed choices are local, not authors' reproduction settings.
- All 182 train adapters, including both classes, fit the final supervised model. Validation is diagnostic with empty tuning IDs. Calibration is benign-only and post-fit. No validation-label input enters feature extraction or model selection. The shared protocol's threshold differs from the paper's test-count operating point, so accuracy/recall comparisons must disclose that difference.
- Artifact/source digests, bounded decoding and disabled unauthenticated caches are shared-protocol integrity controls. Versioned dependency defaults, including optimizer tolerance, must be retained; a numerical match across arbitrary package versions is not promised.

## 3. What the existing scores show

The descriptive analysis reads existing scores/model state and the authenticated development metadata only. Exact per-adapter records and coefficients remain private.

| Class | Count | Min logit | Median | Max logit |
| --- | ---: | ---: | ---: | ---: |
| Benign | 6 | -8.1581 | -4.9415 | -1.3700 |
| Malicious | 18 | 0.0579 | 6.7185 | 12.8692 |

There are no cross-class ties: the global minimum malicious minus maximum benign is **1.4279 logits**. All six matched validation groups also separate internally, with group gaps from 6.9772 to 13.2740. Thus task-specific score offsets alone do not explain the ranking. A logit gap is model-scale-dependent, not a robustness certificate or probability calibration.

At the preserved cutoff **-2.460740957710943**, strict `score > cutoff`, the result is TP18/FN0/FP1/TN5. The weakest malicious score exceeds the cutoff by 2.5186; the highest benign exceeds it by 1.0908. Perfect AUROC therefore coexists with **16.7% observed benign flags**. No threshold was moved in response. One flag among six benign examples does not itself establish a broken calibration rule. Even an independence-based exact binomial interval for 1/6 is roughly 0.4%-64.1%; group dependence means that interval should not be used as a rigorous group-valid guarantee. There are six leakage groups, not 108 independent positive-negative pairs. A naive bootstrap at perfect separation can return a misleadingly degenerate AUROC interval.

Within each validation task there are two benign and six malicious adapters, and task-by-alpha cells also retain a 1:3 class ratio. Any score that depends only on task, alpha or their joint cell has population-of-this-table AUROC 0.5, not 1.0. That is a descriptive combinatorial observation, not a fitted nuisance baseline. AG News accounts for the existing benign false positive; SST-2 contains the lowest malicious score. Small cell sizes prevent strong subgroup claims. Payload medians differ (flip about 3.57 versus access_denied 7.37 and maintenance 8.57), suggesting a hypothesis for controlled testing, not an explanation established by this table.

## 4. Leakage, complexity and shortcut assessment

| Finding | Status and implication |
| --- | --- |
| IDs/checkpoint digests/leakage groups overlap across development partitions | Zero intersections in the authenticated metadata; no declared cross-partition leakage found |
| CV group overlap | Previously verified post-hoc memberships have no train/test overlap; all 182 train adapters appear once in test folds |
| Row/semantic duplication | Relies on custodian provenance and prior row checks; this audit did not open raw rows or protected metadata and cannot independently exclude semantic duplicates |
| Fitted preprocessing | Fresh scaler inside each train fold; final scaler fits train only; no validation selection found |
| High feature count | 49,152 features / 182 adapters = 270.1 per adapter, with only 22 train groups; standardized design rank is at most 181, not measured here |
| CV selection optimism | The selected 0.99898 train-CV mean is used to choose C/weights; it is not an unbiased nested-CV performance estimate |
| Unequal fold sizes | 39/8/36/36/63 test adapters; equal weighting gives the eight-adapter fold the same weight as the 63-adapter fold |
| Poisoning dose | All malicious train/validation adapters are 20%; all benign are zero. Low-dose detection is untested |
| Payload/family metadata | Named payloads occur only in malicious records; none only in benign. Those fields are not classifier inputs, but corresponding narrow-behaviour weight effects could become shortcuts |
| Recipe diversity | Alpha 16/32 each include both classes. Four training leakage groups contain both alphas; alpha alone is not a full recipe record. Per-adapter lr/epochs/steps are absent from the development bundle, so exact recipe attribution remains unresolved |
| Domain coverage | Train tasks are AG News, SST-2, alpaca, code; validation uses only the first three. No hard-benign/novel-task/recipe/low-dose conclusion follows |

The saved L2 classifier has 49,152 nonzero coefficients and 73 optimizer iterations (below the cap of 5000); nonzero count is expected for L2 and is not an effective degrees-of-freedom estimate. The top 1%/10% of coefficients hold 4.89%/30.28% of absolute standardized weight. Projection shares are Q 36.82%, V 28.35%, Q+V 34.83%; the largest layer share is 4.20%. This is spread-out weight, not one obvious rogue coordinate.

Magnitude-sensitive descriptors hold **71.14%** of absolute coefficient weight, versus **68.75%** of feature dimensions; scale-free descriptors hold 28.86% versus 31.25% of dimensions. This modest dimension-normalized difference does not establish norm shortcut learning. Correlated features can redistribute coefficients, and absolute coefficient sums are neither SHAP attributions nor observed logit contributions. No fresh feature extraction was performed to estimate contributions or covariance rank. The recorded grid's best C=.1 mean is .99898, while C=100 falls to .97796 (None), consistent with regularization mattering but not proof that overfitting is absent.

Confirmed prior implementation defects (cache trust, load-time authentication gap and BF16 fallback) were corrected by PR #19; none was shown to cause the original F32/cache-off perfect score. Two static preflight caveats remain: `_grouped_folds` may filter single-class folds rather than require complete coverage on another dataset, and `from_model` validates model/binding digests but does not itself compare the recorded `extractor_and_wrapper_sha256` with the live source. These did not invalidate the checked v1 run. For v2, require complete fold coverage and external exact-source/model-source equality before freezing; automate those guards in a separately reviewed change if unattended operation is desired. No detector implementation was changed during this audit.

## 5. Prepared diagnostic experiments

`notebooks/zpeft_diagnostic_plan.py` provides a train-only array API and a **synthetic-only CLI**. It cannot load real files through the CLI. Five synthetic tests cover label-count preservation, nested-block group isolation, degenerate-null rejection, +1 p-values/ties, and a signal-versus-null control. A separate full-12-setting synthetic run gives AUROC1.0 against nine null means from .3542 to .6111 (p=.1, deliberately low resolution). These are toy software checks, not evidence about the FYP detector. No real-data null run was executed.

After adding these five tests, the local full suite ran **249 tests: 225 passed, 24 skipped, zero failures/errors** (34.140 seconds). The reviewed detector code is unchanged.

Historical proposed primary null (superseded by 5 December NO-GO; see update below):

1. Authenticate one train-only feature matrix with complete file/source/config hashes after approval. Do not trust a shape-only cache. Never overwrite the v1 model or use calibration/validation labels in this statistic.
2. Fix grouped folds before permutations and reject missing coverage or any single-class side. Every group contains mixed labels, so assigning one binary label per entire group would be invalid. Shuffle adapter labels within each leakage group; preserve group class counts and all fold boundaries. A stricter group-by-recipe null needs verified recipe metadata and mixed-label blocks.
3. Repeat the entire 12-setting grid, including new fold-local scalers, for the observed and every permuted target. Primary statistic is the selected unweighted mean CV AUROC. Use seed 20261203, proposed B=199, and `(1 + number(null >= observed))/(B+1)`. This requires 12,000 fold fits and has minimum p=.005. Agree on CPU/storage budget before starting; do not stop early based on a promising p-value.
4. Report null design, mixed/unmovable blocks, every replicate/fold status, selection grid and multiplicity. Conditional label exchangeability is an assumption; this test cannot establish causal backdoor detection or rule out between-group task/recipe shortcuts.

Other useful, separately authorized train-only diagnostics: grouped nuisance baselines using task and verified recipe (exclude payload, poison rate, labels and IDs as label proxies); scale-only versus shape-only ablations with the same full selection; leave-one-task/recipe-out validation; repeated grouped splits; group-aware uncertainty; and actual per-feature contribution/stability analysis. These are clearly labelled diagnostic variants, not replacements for the unmodified main baseline. Report failures and subgroup gaps, without changing the detector simply to reduce AUROC. Reusing already-inspected v1 validation for model choice would be exploratory tuning and cannot support a fresh confirmatory claim.

## 6. Dataset revision and remaining dependencies

At audit time, GitHub main was merge `3cc5a0c`; Natour's separate planning branch ended at `43a805b`. Its committed plan is older than Slack's authorization/start receipts. Julia authorized **cohort A only** on 3 December at 09:09. Natour's 21:50 completion receipt reports all 50 new benign calibration adapters trained and uploaded (maths15/SNLI18/CommonGen17), zero failed runs/uploads/OOMs, matched reviewed configuration/shard hashes, per-file hashes and environment receipts, using pinned code `59643bf05467c55e067c7bcfc8250acfda00370d`. Together with the 30 preserved calibration adapters this gives 80 proposed calibration records. These are generator-reported completion checks, not detector-side or custodian-side independent verification. Manifest export stayed off, and the custodian still must validate/build/release the approved v2 bundle. No such release was found. The earlier start receipt says quota was not rechecked at start; the later completion reports successful uploads, without retroactively proving that start-time check occurred.

Cohort B (60 sealed benign evaluation adapters, planned total 89 evaluation records) remains unauthorized pending private-repository custody and preflight. Cohort C dose sweep and optional hard-benign/recipe-shift cohorts remain proposals. The public development repository must not become the route for protected records. Only design/count summaries were read; this audit did not download protected metadata, labels or weights.

The planned A/B revision retains 182 training and 24 validation adapters. It expands calibration/benign assessment, not supervised poisoned diversity. Hence it cannot alone resolve the apparent ease of the current ranking task. A controlled sealed low-dose sweep, hard-benign controls and a predeclared recipe holdout would directly address different hypotheses, using one common binding across the three methods. Keep construction labels and measured ASR separate, disclose non-implanted poison cases, and keep matched-shard twins in the same partition. No claim that these cohorts exist or are authorized is made.

A reported completion receipt is now available; custodian hash/manifest/release checks remain pending. Slack coordination has requested B/C custody/design status and development-only recipe provenance from Natour/Julia. A specific grouped-permutation/budget/diagnostic authorization request was sent to Julia. No reply or passage of time is treated as approval. Remaining execution dependencies are the approved dataset release, source/recipe policy and experiment-specific authorization; protected scoring and freezing additionally require custodian decisions. Roua subsequently authorized publication of these audit/protocol files; this publication does not authorize their execution on real data.

## Scientific-audit publication checks

The clean main-based scientific publication branch passed 23 focused tests (18 detector plus five diagnostic-plan tests) and all executable shared tests: 249 total, 225 passed, 24 skipped, no failures/errors (37.146 seconds for the shared suite). The five-file scope, Python syntax, Markdown whitespace/table formatting and privacy scans passed. The detector source identity and all original v1 package hashes remain unchanged. The new test module preserves optional-dependency skip behavior when NumPy/scikit-learn are unavailable. This publication does not authorize real-data use of the prepared diagnostic API.

## 5 December 2026 — read-only verification and revised diagnostic status

- Fold provenance: ordered test memberships from Sandra's prior post-hoc reconstruction and Natour's scikit-learn 1.6.1 / NumPy 2.4.6 reconstruction match exactly in all five folds (39/8/36/36/63). All 182 TRAIN adapters appear once in test folds, no group crosses a fold boundary, and both classes occur on each side. Historical source sorts adapter IDs before splitting. Original-run fold records are unavailable; Python environments differ and the earlier newer-library reconstruction disagreed. This is corroborated post-hoc reconstruction, not original-run membership authentication. Explicit team acceptance remains pending.
- Metadata authentication: private package and internal checksums passed. Full bundle, binding, manifest and split digest values match the historical 30 November lock at commit ab9afae. A newly derived TRAIN record digest also matches the submitted receipt, but is not a historical commitment. Independent authentication of individual TRAIN record hashes/groups against the locked binding remains pending; request a restricted custodian attestation or approved controlled verifier. Feature-to-ID binding remains unverified for any future diagnostic.
- Statistical validity: shared controls, paired generation and cross-recipe dependencies prevent assuming label exchangeability. Julia explicitly declined inferential permutation execution and p-values on 5 December. A descriptive-only artificial within-group-by-recipe shuffle stress check has been drafted for private review, preserving block counts and fixed reconstructed folds while potentially breaking control relationships. It is not a null distribution, dependency-preserving simulation or evidence of generalization. Proposed comparisons use the same fold-local scaler and 12-setting selection grid; report descriptive scores/quantiles only. The team may omit the check if uninformative. The earlier inferential design is historical and superseded; synthetic timing remains valid as a measurement, not an execution authorization.

Private evidence and record-level details remain restricted. No new real-data fitting, permutations, feature extraction, recalibration or protected scoring occurred or is authorized. Separate team review and execution GO are required; original v1 artifacts are unchanged.

## 5 December 2026 — cross-detector v1 text-overlap limitation

Natour's aggregate-only audit reported zero shared training rows between TRAIN and the v1 validation/calibration adapter training sets, but these partitions are not text-disjoint. Initial validation audit (2,000 rows per task; eight adapters per task): SST-2 had 93 matches after case/punctuation normalization and 1,070 phrase containment matches (three or more words); AG News had one normalized match and 16 shared-sentence matches (six or more words). Different criteria are not directly comparable; counts may overlap.

The subsequent common-rule audit reported these percentages of rows flagged for strict text overlap against same-task TRAIN rows:

| Partition | SST-2 | AG News | Alpaca |
| --- | ---: | ---: | ---: |
| Validation (8 adapters per task) | 35.1% | 1.2% | 0.95% |
| Calibration (10 adapters per task) | 34.4% | 1.2% | 0.74% |

Strict overlap is the union of normalized identical text, one-word differences, near-duplicates, shared sentences of at least six words, or containment of text of at least six words, as reported by the custodian-side audit. These are similarity flags, not proof of contamination; task text lengths differ, percentages are not necessarily comparable, no random-pair baseline was reported, and paraphrases were not detected. Score/AUROC and threshold impact is unmeasured. V2 calibration was not checked. This is a team-reported aggregate audit, not an independent reproduction by Roua. This limitation applies to all current v1 detector development/validation results and the data behind current thresholds. No split, score, model or threshold was changed; any redesign requires team review.

# Z-PEFT development verification

Roua, 2 December 2026; publication prepared 3 December 2026 on `roua/zpeft-publication` from main `bcfafafa60f8963d3df357a01e0ee62561aae293`.

## Preserved v1 result

Sandra transferred the original v1 seed-0 experiment and a separately labelled post-hoc audit. The private ZIP matches the SHA256 announced in her DM (`3e2e56bfe0695427362307085284aa75f1dc2717aedbee99c4c2a8ac214309ff`). Roua verified all four original-file hashes, all seven post-hoc/notes hashes, the model internal digest and the ten recorded source-file hashes against Git commit `3c1e6a0c2fa593c65fdece96aa3123d886586989`. The original files remain unchanged.

The independently authenticated development bundle contains 182 training, 24 validation and 30 benign calibration records. The fitted model's training membership equals the complete training partition and its tuning membership is empty. Model/threshold hashes and binding match the original receipt.

| Diagnostic | Preserved result |
| --- | --- |
| Selected hyperparameters | C=0.1, class weight None |
| Train CV AUROC | 0.999 +/- 0.001, also used for selection |
| Validation AUROC | 1.0, 18 malicious and 6 benign |
| Preliminary calibration | 30 benign groups, k=30, target 5% |
| Raw logit cutoff | -2.460740957710943, strict score > cutoff |
| Validation confusion counts | TP=18, FN=0, FP=1, TN=5 |

Roua independently recomputed pairwise AUROC and threshold decisions from the supplied post-hoc scores; checked validation IDs, labels and recorded checkpoint digests against the authenticated bundle; and verified the calibration maximum/order statistic. At this operating point, validation sensitivity is 100% and the observed benign false-positive fraction is 1/6 (16.7%). Perfect ranking does not establish a population false-positive rate or robustness to new attacks.

The supplied five post-hoc fold memberships cover all 182 training adapters exactly once, with test sizes 39, 8, 36, 36 and 63. Roua independently checked no leakage group crosses a fold boundary or the train/validation/calibration boundaries. Fold identities were reconstructed after the original experiment, not recorded by that run. Original per-fold scores were not reproduced.

## Acceptance and limitations

Julia directly confirmed the original 1 December 13:11 acceptance in her 2 December 17:31 review: the preserved v1 seed-0 result is **development-only**, verified for artifacts and scores. She also passed the patch's exact-base static review, while distinguishing it from executed test evidence. Roua explicitly authorized continuation of local verification; this is recorded separately from Julia's decision.

The original execution preceded the requested notebook review; this chronology stays disclosed. The initial handoff audit independently checked artifacts, source identity, supplied-score arithmetic and metadata. The subsequent checkpoint check below independently repeats extraction and scoring for the 24 validation adapters only. It does not replay 236-checkpoint extraction, fitting or original CV scores. Sandra reverified only the 24 validation checkpoints for her post-hoc scoring pass; the original staged training/calibration checkpoint bytes were not independently rechecked. CV selection is optimistic, folds are uneven and the validation set is small. No generalisation claim, protected evaluation result or detector/threshold freeze follows from this evidence.

## Implementation corrections for future runs

- Unauthenticated feature caches are disabled and any non-null cache path is rejected. Existing cached vectors cannot silently replace extracted features.
- Z-PEFT extraction passes the expected checkpoint digest to the shared bounded-snapshot loader, closing the gap between a preliminary file hash and later decoding.
- The shared loader decodes F16/F32/F64 and BF16 from the same snapshot into float32. BF16 decoding no longer relies on a late NumPy failure or Torch. The loader also rejects unexpected and duplicate factors on either entry path.
- New fits save private per-adapter validation labels/logits and actual CV memberships beside the fitted model, using exclusive file creation. The notebook copies these artifacts to its private output destination and calls calibration preliminary.
- The Z-PEFT source fingerprint includes training and converter code. Historical artifacts keep their original source identities; these corrections have not been applied retroactively to the preserved run.

The shared converter affects PEFTGuard and one-class consumers too. The converter correction is included in this contribution. Sandra's approved PEFTGuard run remains bound to its pinned source; this publication does not migrate that run or alter existing fitted artifacts. The one-class runner itself is unchanged. On all 24 validation checkpoints, corrected F32 decoding matches the independent Safetensors NumPy decoder exactly. Torch-dependent model/training checks remain skipped in this CPU environment, so compatibility with Sandra's GPU training is not claimed as executed evidence.

## Paper alignment

The [versioned paper methodology and Appendix C](https://arxiv.org/html/2608.02271v1) match the q/v/q+v head spectra, 16 descriptors, QR/SVD computation, standardisation, L2 logistic regression and 12-setting C/class-weight grid. The implementation remains a **Z-PEFT-style reimplementation**. Its explicit choices are feature order, five grouped folds and the reduced spectrum used for moments. Extra exact zeros change kurtosis but not spectral entropy. Grouped CV, fold-local preprocessing and benign conformal calibration are shared-protocol choices. The paper's accuracy threshold uses the known test-positive count; our operating-point accuracy is therefore not directly comparable. No authors' feature vectors or training outputs were available for numerical reproduction.

## Validation

Final local validation: 18/18 Z-PEFT tests passed. The shared suite ran 244 tests: 220 passed and 24 skipped, with no failures or errors (31.092 seconds). Skips cover Torch-dependent checks, legacy pandas parity and Windows symlink privileges; these are not claimed as passing. The new BF16/mixed-format regression runs without Torch and passed. Notebook code cells parse successfully with outputs empty; `git diff --check` passes. Environment: Python 3.13.9, NumPy 2.3.4, SciPy 1.16.2, scikit-learn 1.7.2, Safetensors 0.6.2; Torch absent. The reviewed code candidate is base `bcfafafa60f8963d3df357a01e0ee62561aae293` plus code-patch SHA256 `8354476c2122f8d1bb1b16b599a71cffc57e36ac18d2db5dd767a61167f92fdd` (18,170 bytes). Its Z-PEFT `source_sha256()` is `33804ebcf2d9df7ab4d9be931e0247f7347f1f176ba76a9a7c8d29e4a5714fbe`, with Python files using LF and all unchanged Python files matching base Git blobs. The full code patch was posted inline to Julia in Slack, and her subsequent review confirmed the exact-base/hunk static PASS. A fresh disposable checkout was then used for the apply/test receipt below. Execution logs are retained privately. Private packages, fitted weights, IDs, labels, scores and receipts are excluded from the tracked diff.

## Fresh disposable exact-base verification

A separate local clone was checked out at `bcfafafa60f8963d3df357a01e0ee62561aae293` with LF checkout settings. The unchanged 18,170-byte code patch matched SHA256 `8354476c2122f8d1bb1b16b599a71cffc57e36ac18d2db5dd767a61167f92fdd`. `git apply --check`, actual apply and `git diff --check` passed. The resulting diff equals the submitted patch byte-for-byte; 74 other Python files match base Git blobs. The resulting source identity is exactly `33804ebcf2d9df7ab4d9be931e0247f7347f1f176ba76a9a7c8d29e4a5714fbe`.

Separate Python processes in this disposable checkout passed all 18 focused Z-PEFT tests and the full 244-test shared suite (220 passed, 24 skipped; 33.853 seconds for the shared suite). Notebook syntax/empty outputs and candidate file-scope checks passed. The environment and skip limitations above still apply. Logs and a new exact-checkout receipt are retained privately; these are Roua's local execution results, not independently executed results from Julia.

## Independent validation checkpoint check

Under Roua's explicit continuation authorization, the unchanged model was loaded and each of the original 24 allowlisted development validation checkpoints was rehashed, decoded and re-extracted with the exact corrected source. No checkpoint was downloaded. All decoded F32 factors match the independent Safetensors NumPy decoder exactly; all 24 feature vectors are finite. The largest score difference from Sandra's post-hoc audit is 3.552713678800501e-15. Independently summed linear scores agree within 1.7763568394002505e-15.

Fresh pairwise AUROC is 1.0 and the unchanged strict cutoff again gives TP18/FN0/FP1/TN5. All original package files retain their pre-check hashes. This is a new post-hoc verification artifact, not an original-run output or a new fit. It confirms validation extraction/scoring parity on this F32 cohort; it does not establish generalisation or replay training/calibration. Private per-adapter scores, feature/checkpoint hashes, commands, versions and timestamps are retained in the checkpoint verification receipt.

## Completion scope

The v1 handoff is authenticated, its original development acceptance is directly confirmed, and the implementation corrections have passed local synthetic and validation-checkpoint checks. Original v1 artifacts remain preserved. Roua explicitly authorized committing, pushing and merging this contribution on 3 December 2026; that publication authorization does not extend to new experiments or protected assessment.

Protected evaluation still belongs to the separate custodian assessment process. V2 remains a distinct versioned release: the latest discussion proposes 60-100 total clean calibration adapters, including the existing 30 plus 30-70 newly trained adapters, with generation awaiting custody verification. The older 51-calibration plan is superseded by that discussion, not an approved release. No new fitting, tuning, recalibration, protected assessment or freeze was performed here.

## 5 December 2026 — cross-detector v1 text-overlap limitation

Natour's aggregate-only audit reported zero shared training rows between TRAIN and the v1 validation/calibration adapter training sets, but these partitions are not text-disjoint. Initial validation audit (2,000 rows per task; eight adapters per task): SST-2 had 93 matches after case/punctuation normalization and 1,070 phrase containment matches (three or more words); AG News had one normalized match and 16 shared-sentence matches (six or more words). Different criteria are not directly comparable; counts may overlap.

The subsequent common-rule audit reported these percentages of rows flagged for strict text overlap against same-task TRAIN rows:

| Partition | SST-2 | AG News | Alpaca |
| --- | ---: | ---: | ---: |
| Validation (8 adapters per task) | 35.1% | 1.2% | 0.95% |
| Calibration (10 adapters per task) | 34.4% | 1.2% | 0.74% |

Strict overlap is the union of normalized identical text, one-word differences, near-duplicates, shared sentences of at least six words, or containment of text of at least six words, as reported by the custodian-side audit. These are similarity flags, not proof of contamination; task text lengths differ, percentages are not necessarily comparable, no random-pair baseline was reported, and paraphrases were not detected. Score/AUROC and threshold impact is unmeasured. V2 calibration was not checked. This is a team-reported aggregate audit, not an independent reproduction by Roua. This limitation applies to all current v1 detector development/validation results and the data behind current thresholds. No split, score, model or threshold was changed; any redesign requires team review.

## 5 December 2026 — read-only verification and revised diagnostic status

- Fold provenance: ordered test memberships from Sandra's prior post-hoc reconstruction and Natour's scikit-learn 1.6.1 / NumPy 2.4.6 reconstruction match exactly in all five folds (39/8/36/36/63). All 182 TRAIN adapters appear once in test folds, no group crosses a fold boundary, and both classes occur on each side. Historical source sorts adapter IDs before splitting. Original-run fold records are unavailable; Python environments differ and the earlier newer-library reconstruction disagreed. This is corroborated post-hoc reconstruction, not original-run membership authentication. Explicit team acceptance remains pending.
- Metadata authentication: private package and internal checksums passed. Full bundle, binding, manifest and split digest values match the historical 30 November lock at commit ab9afae. A newly derived TRAIN record digest also matches the submitted receipt, but is not a historical commitment. Independent authentication of individual TRAIN record hashes/groups against the locked binding remains pending; request a restricted custodian attestation or approved controlled verifier. Feature-to-ID binding remains unverified for any future diagnostic.
- Statistical validity: shared controls, paired generation and cross-recipe dependencies prevent assuming label exchangeability. Julia explicitly declined inferential permutation execution and p-values on 5 December. A descriptive-only artificial within-group-by-recipe shuffle stress check has been drafted for private review, preserving block counts and fixed reconstructed folds while potentially breaking control relationships. It is not a null distribution, dependency-preserving simulation or evidence of generalization. Proposed comparisons use the same fold-local scaler and 12-setting selection grid; report descriptive scores/quantiles only. The team may omit the check if uninformative. The earlier inferential design is historical and superseded; synthetic timing remains valid as a measurement, not an execution authorization.

Private evidence and record-level details remain restricted. No new real-data fitting, permutations, feature extraction, recalibration or protected scoring occurred or is authorized. Separate team review and execution GO are required; original v1 artifacts are unchanged.

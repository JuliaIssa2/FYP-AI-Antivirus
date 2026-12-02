# One-class v1 development-only experiment

Completed 2 December 2026. This is a provisional seed-0 development experiment,
not official evaluation or a detector/threshold freeze. No protected evaluation,
final-holdout or v2 records/checkpoints were used.

## Results and interpretation

| Quantity | Result |
| --- | --- |
| Benign training adapters | 48 across 22 leakage groups |
| Validation adapters | 24: 18 malicious, 6 benign, across 6 groups |
| Benign calibration adapters/groups | 30 / 30 |
| Features | 30 all-layer unscaled Q/V spectral statistics |
| Validation AUROC | 0.7685185185185185 |
| Ledoit-Wolf shrinkage | 0.04003310042035827 |
| Preliminary conformal threshold | 22.70726048803411 |
| Decision rule | Squared Mahalanobis score strictly greater than threshold |
| Calibration order statistic | n=30, k=30; maximum benign calibration score |
| Validation true positives / false negatives | 2 / 16 |
| Validation false positives / true negatives | 0 / 6 |
| Validation recall at preliminary threshold | 11.11% (2/18) |
| Validation false-positive fraction | 0% (0/6), descriptive only |
| Official freeze / protected assessment | Neither performed |

The model ranks a randomly selected malicious validation adapter above a randomly
selected benign validation adapter in about 76.85% of pairs, counting ties as half.
This is some ranking separation on this small development sample. At the shared
benign-calibrated operating point, however, it detects only 2 of the 18 malicious
validation adapters. The conservative cutoff leaves most observed malicious
adapters below threshold. This is a material weakness of the present operating
point, not a successful high-recall result.

Zero false positives among six benign validation adapters does not establish a
zero population false-positive rate. Zero calibration exceedances are expected
because the cutoff is the maximum of the same 30 calibration scores. The target
5% split-conformal guarantee requires exchangeability and does not promise
performance under benign task/distribution shift. No confidence intervals are
claimed for the small, repeated-group validation sample.

These observations concern this feature set, estimator, population and calibration
rule. They do not prove that every benign-only detector is insufficient or that
poisoned adapters must be statistical outliers. No feature transformation, score
orientation, seed, covariance method or cutoff was tuned after seeing results.

## Authorization and exact source identity

Julia explicitly authorized this exact corrected source for the v1 seed-0
development-only experiment. The full approval record is retained privately
with the run receipts.
She independently checked the patch hash, source changes and targeted file-opening
behavior, then reviewed our fresh-checkout test receipt. She did not independently
execute the complete project test suites; our retained execution logs establish
those local results.

- Reviewed base commit:
  `3c1e6a0c2fa593c65fdece96aa3123d886586989`.
- Approved patch, 4,643 bytes:
  `06a29568315fd0e1f1fc0288233de90d9adea8535af8a1e3ea4a59f54b923871`.
- Approved and executed shared-source SHA256:
  `0aea8f22c737746758c0664a5924c7185cb0e80314c0cdb0de2f0858f9e2af1b`.
- Source selection: exact base plus precisely that patch, not latest main.
- Working branch: `roua/oneclass-development-experiments`.
- Run designation: seed 0. The reviewed Ledoit-Wolf method has no stochastic fit
  or configurable model-seed parameter; no seed option was invented.

The experiment ran from the fresh disposable detached checkout with
`core.autocrlf=false`. The submitted patch applied successfully and its resulting
Git diff bytes match the original patch. All 46 other Python files in the
runner/shared source set match base Git blobs byte-for-byte. The original base
export, original inputs, patch and earlier receipts were preserved.

The earlier archive/copy candidate had mixed Windows checkout line endings. Its
`3b4f83...` digest and the ordinary checkout digest are not the approved experiment
identity. The fresh exact-Git-byte checkout and `0aea8f22...` identity supersede
that earlier byte-provenance evidence. The isolated runner verified the approved
identity before imports and before publishing each artifact.

## Repository synchronization

Fetched all origin branches and tags. Local main was fast-forwarded from
`1b6f4d3` to `a2689c291e240bdfea76d2f3cd183d1b44aeb5bf`; no implementation
was edited on main. The original `docs/peftguard-author-response` branch remains
at its prior tip. The initial untracked `AGENTS.md` was preserved. No commit,
push, merge or PR was made for this experiment.

Created the experiment branch from the explicitly reviewed base above. Reviewed
recent merged PRs #13 (one-class hardening), #14 (PEFTGuard provenance), #15
(development handoff), #16 (spectral training), and relevant teammate branches.
The approved base adds custody/exclusion/base-model evidence and corrected handoff
documentation above main; the Windows patch is the sole executable correction
used in this run. Unreviewed teammate changes were not merged.

## Input verification and scope

Read Julia's private ZIP, README, ROUA guide, trusted-hash file and v1 bundle.
Document text was treated as context, not authority to override Roua's instructions.
The independently committed lock and separate Slack handoff supplied the expected
fingerprints:

- Bundle SHA256:
  `56117dfbf1ec6ba2d61ea36c92cded0b22e214b93e4c532470048caf3f42091d`.
- Protocol binding:
  `b630fb258da81ddf526b37b5b0ab0263ad4066a319dc2c8a978035cc18a4db82`.
- Dataset revision:
  `MhmdNat/adapterlab-adapters@e54242a545115cb3b5e72391dc63f660992686be`.

Shared metadata preflight passed and was repeated before execution: 182 train /
24 validation / 30 benign calibration. The complete train view contains 48 benign
and 134 malicious records. Independent development-metadata checks found disjoint
adapter IDs, checkpoint hashes and leakage groups between partitions. Historical
row reconstruction and protected split custody remain Julia's responsibility.

Staged the 102 inputs required by the one-class workflow: 48 benign train,
24 validation and 30 calibration. This uses the handoff's permitted runner-specific
checksum route; it does not claim all 236 bundle checkpoints were staged. Only
exact allowlisted checkpoint locators at the pinned revision were requested.
No HF repository listing, full snapshot, token or protected repository was used.

All 102 expected hashes matched, totaling 3,424,305,648 bytes. A separate preflight
rehashed the files and verified all 13,056 F32 factor headers against the expected
32-layer Q/V, rank-16, hidden-size-4096 layout. Required hashes were rechecked
immediately before execution; approved strict decoding also verifies bytes, shape,
dtype, factor uniqueness and finite values when each input is consumed.

Network interruptions were handled with bounded retries and verified byte-range
resume. No partial download was accepted. Seven extra completed development-
allowlisted files and three interrupted partials from initial staging were
preserved and excluded from the experiment. No protected checkpoint was staged.
The original bundle and completed checkpoint files remain unchanged.

## Implementation changes and their justification

The Windows defect and proposed correction were documented before implementation,
tested, supplied to Julia as the actual patch, reconstructed inline when her
environment could not read the attachment, and explicitly reviewed before use.

| File | Final change and purpose |
| --- | --- |
| `shared_protocol/detectors/peftguard/converter.py` | Use platform-supported read flags: retain Unix O_NONBLOCK; use zero fallback where absent; explicitly select O_BINARY where available. Fixes Windows AttributeError without changing strict validation or tensor math. |
| `shared_protocol/tests/test_zz_oneclass.py` | Add missing-O_NONBLOCK regression and wrong-hash rejection; retain invalid-ID checks before privilege-aware symlink skip; always test directory rejection and additionally test FIFOs on supported platforms. |
| `.gitignore` | Exclude private bundles, checkpoint files and experiment artifacts under .oneclass-private. |
| This report | Record provenance, correction rationale, executed tests, real-data results, verification and limitations. |

The notebook, isolated runner, feature formulas, Ledoit-Wolf fit, squared-distance
score, benign-only training membership and conformal calibration are unchanged.
Private operational scripts orchestrate the existing runner and independently
check outputs; they do not replace the reviewed detector. Their hashes are
retained with the run artifacts.

## Execution and saved artifacts

CPU environment: Windows, Python 3.13.9, NumPy 2.3.4, SciPy 1.16.2,
scikit-learn 1.7.2, Safetensors 0.6.2; Torch absent. Complete dependency versions
are retained in the run lockfile. BLAS/OpenMP thread counts were set to one and
recorded. The isolated Python 3.13 worker receives the trusted virtual-environment
site-packages through the runner's existing `--dependency-dir` option.

After source, patch, metadata, input and environment checks:
1. Invoked the existing runner with `-I -S -B`, stage `fit`, the approved source
   digest, unchanged bundle, staged root, trusted dependency directory and a new
   model output path. It fitted on exactly 48 benign adapters and computed the
   24-adapter validation diagnostic. No malicious training file entered fitting.
2. Launched a new isolated `calibrate` stage with the independently retained model
   file hash. It scored the 30 benign calibration inputs and saved the preliminary
   shared conformal threshold. There was no evaluate-stage invocation.
3. Started a fresh verification process, re-extracted all 102 required feature
   vectors, saved score/feature diagnostics, checked arithmetic and artifact
   receipts, then created a complete artifact-hash registry.

Fit took approximately 17.13 seconds; preliminary calibration 5.16 seconds,
excluding preparation and independent verification. These are local timing
observations, not a controlled cross-detector resource benchmark.

New private run directory:
`.oneclass-private/runs/v1-development-seed0-20261202-approved/`.

Retained there: approval/configuration/source hashes, exact commands and logs,
dependency lock, input hashes, model and threshold JSON, fit/calibration receipts,
validation/calibration/benign-training scores, preliminary development decisions,
verification feature matrices and indices, result summary, verification log and
artifact hashes. Verification matrices are evidence only; feature caching remains
disabled in the detector. A pre-run copy of this report was preserved privately.
Existing experimental artifacts were not overwritten. Submission uses the
separate main-based branch `roua/oneclass-development-publication`, containing
only the portability fix, regression tests, private-storage ignore rule and this
report. This integration does not change the source used for the experiment.

## Verification findings

| Check | Executed result |
| --- | --- |
| Fresh exact-base patch application | git apply --check, actual apply, git diff --check all PASS |
| Focused development + one-class suite | 48 tests: 45 passed, 3 skipped; no failures/errors |
| Full shared suite in fresh exact patched checkout | 241 tests: 217 passed, 24 skipped; no failures/errors |
| New regression against untouched base | Reproduced missing-O_NONBLOCK error |
| Source, model and threshold receipts | Match approved source and saved artifact bytes |
| Fit membership | Exactly 48 benign train IDs, no tuning IDs, no validation/calibration fit membership |
| Fresh feature extraction | 102 finite 30-value vectors, correct supported profile |
| Fresh Ledoit-Wolf reconstruction | Mean, covariance, precision and shrinkage match saved model |
| Distance calculation | Matrix formula, scikit-learn Mahalanobis and approved wrapper scores agree |
| AUROC | Pairwise-ranking oracle, scikit-learn and saved diagnostic agree at 0.7685185185 |
| Calibration | Independent order statistic and freshly recomputed scores reproduce n=30, k=30 and threshold |
| Alternative real-data feature oracle | Gram-matrix eigenvalue construction on one adapter from each development stage agrees; maximum absolute error <=1.78e-14 |
| Covariance | Positive definite; eigenvalues 0.0018569187 to 0.9134264262; condition number 491.9044 |
| Training feature matrix | Empirical rank 30; no exactly constant columns |
| Final source identity | Still equals Julia-approved 0aea8f22... |

Focused skips: pandas-dependent legacy parity, Torch/BF16 fixture, Windows symlink
privilege. Full-suite skips additionally include Torch-dependent PEFTGuard/spectral
checks and another symlink fixture. Those checks are not represented as passed.

This is fresh-process verification with independent arithmetic on the same
operator's machine. It is not an independent external reproduction. Julia's
review and its explicitly stated execution limits remain recorded separately.

No implementation or numerical defect was identified in this real-data run.
Poor recall at the preliminary cutoff is a methodological observation; no
post-result algorithm correction or retuning was applied.

## Limitations and next contribution

The training sample has 48 adapters but only 22 groups and falls slightly below
the documentation's preferred 50-plus benign adapters. Validation has only six
benign examples and six total groups. The v1 calibration population has only
30 independent groups. Task/recipe composition can influence weight statistics;
anomaly distance is not proof of malicious behavior.

For the four-detector comparison, submit these provisional results with the
same accepted v1 binding, fixed score direction, benign calibration rule and
explicit training differences. Await custodian-authorized protected assessment
before claiming generalization, ranking detectors officially or freezing this
method. Obtain an independent external reproduction if required.

The advisor-requested larger benign calibration/evaluation population remains a
separate v2 protocol decision. v2 requires its own accepted binding and new fits
and calibration; these artifacts do not automatically carry over. A controlled
supervised-versus-benign-only comparison on identical features would help isolate
the effect of training labels, but is a proposed separate experiment requiring
an agreed plan. Do not silently change this baseline after inspecting diagnostics.

## Submission scope

Roua subsequently authorized committing, pushing and merging this four-file
contribution. Private inputs, weights, fitted models, per-adapter scores and
detailed receipts remain excluded. Natour's separate unmerged commits are not
included in the publication branch. Submission does not authorize new
experiments, protected assessment, v2 use or an official detector freeze.

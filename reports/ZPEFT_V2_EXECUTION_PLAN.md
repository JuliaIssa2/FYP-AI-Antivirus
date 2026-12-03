# Z-PEFT v2 execution plan

Prepared 3 December 2026. **Not an execution authorization.** This plan covers retrained PEFTGuard, Z-PEFT-style and spectral; one-class is outside the comparison. All stages below remain unexecuted.

## Release and authorization gate

The custodian supplies an approved versioned development-only bundle and independently trusted file/binding digests, explicit train/validation/benign-calibration membership, pinned checkpoint revisions, source revision, seed/configuration and permitted storage. Detector developers do not build a bundle from protected inventories. Read only the bundle's development views; never stage an entire remote repository.

Verify the bundle with `load_development_bundle`. Confirm rank16/q_proj+v_proj, base model, complete memberships and group separation. Authenticate only allowlisted checkpoint snapshots. A/B's intended counts are 182 train, 24 validation and 80 benign calibration, but actual authorized membership and group representatives determine counts. Every fit/calibration command stays disabled until release and authorization; an existing v1 hash must never be reused as a v2 approval. Confirm 50 genuinely new adapters and 30 previously used calibration adapters are labelled honestly. Validate Natour's reported 50/50 cohort-A completion, per-file hashes and environment receipts through the custodian, and resolve B custody before claiming a completed revised dataset. Generator completion does not itself release an approved detector-development bundle.

Record written permission for each stage: diagnostic extraction/fitting, main fitting, calibration, freeze and protected assessment are separate scopes. Julia's A-only generation GO does not authorize any detector stage. The grouped permutation proposal has its own design/seed/replicate/budget approval; do not silently substitute it for the main run.

## Source and environment gate

Use an immutable reviewed commit and exact code digest, not a moving branch. The merged candidate's reviewed Z-PEFT source digest is `33804ebcf2d9df7ab4d9be931e0247f7347f1f176ba76a9a7c8d29e4a5714fbe` for the tested LF source snapshot. Check actual file bytes and complete dependency versions; investigate line-ending-only digest differences explicitly. Do not change Sandra's existing pinned PEFTGuard run.

Run the focused tests and relevant shared tests in the intended runtime, with skip inventory. Resolve or explicitly accept Torch/GPU coverage separately for PEFTGuard. Cache stays off. Before reload/scoring/freezing, externally compare the saved model's `extractor_and_wrapper_sha256` to the installed source; the current Z-PEFT loader does not enforce this equality itself. Record the full shared protocol commit too, not only the five-file Z-PEFT digest.

## Fit and development diagnostics

After explicit fitting authorization, call the existing `fit(binding, train_records, validation_records, cfg, exclusive_output, resolver=restricted_resolver, cache_dir=None)` on the approved v2 bundle. Do not reuse v1 fitted state under a new binding. Choose C/class weight only by the prespecified 12-setting grouped train-CV grid with fold-local scaling. Validate every fold's classes, group separation and exactly-once coverage; stop instead of silently dropping folds. Seed/config, all source/input hashes, dependencies, selected setting, full CV table and actual fold membership must be preserved.

Save the model, per-adapter development validation scores and model hash privately. Validation is diagnostic only, with no later threshold/hyperparameter adjustment in response to it. Do not append calibration examples to training. Separate diagnostic ablation/permutation models and receipts from the baseline and from v1.

## Benign-only calibration

Only after an authorized fixed fit, score the complete approved benign calibration partition using the same frozen source/model/binding. Use the shared group's designated representative, not each correlated adapter as an independent sample. Apply `calibrate_benign`, which has a fixed 5% target and strict `score > cutoff`.

For n independent designated groups, `k = ceil(.95*(n+1))`; cutoff is the kth ordered suspiciousness score, or positive infinity if k exceeds n. At n=80, k=77; at n=30, k=30. Verify these from actual group counts and the integer implementation. Do not choose the cutoff by accuracy, validation labels, protected labels or the known positive test count. Preserve the complete score/threshold digest and reload roundtrip.

The guarantee is marginal under exchangeability, not a population 5% bound for unseen benign tasks or every task separately. Reused v1 calibration data, changed task mixture and previous use must be disclosed. No task-specific cutoffs or post-outcome recalibration without a new declared protocol.

## Freeze and custodian assessment

Freeze only after permission: model bytes/hash, preliminary-to-final threshold bytes/hash, source/config/environment digests, dataset/binding, scoring direction, strict comparison rule and fit/tuning/calibration memberships form one immutable versioned package. Validate source equality and model/threshold/score-batch identities before custody transfer. Model and threshold jointly remain unchanged during evaluation. Any correction creates a new explicit version and cannot inherit a viewed test set as untouched evidence.

The custodian confirms evaluation commitment and final-holdout design before viewing results. Detector development does not download protected metadata or checkpoints; use the approved custodian-side scoring environment. Official distribution-shift reports should include AUROC, sensitivity at the fixed cutoff, benign FPR by unseen task, confusion counts and uncertainty at the group unit. Predeclare dose/ASR, payload, task and recipe strata; retain non-implanted poison strata and failures. Never tune after protected scores. Final holdout remains sealed until the separately approved final assessment.

## Fair three-method comparison

All three methods use identical authorized partitions, groups, binding, source disclosure, FPR target, shift strata and custody rules. Retrained PEFTGuard is the comparison baseline; pretrained checkpoints are reference-only. Respect each method's prespecified selection rule and disclose optimizer/representation deviations. Use the same calibration group policy and record whether all 80 groups scored successfully. Do not silently exclude incompatible or failed cases for one detector.

Report original-run versus rerun versus diagnostic-variant results separately. Record hardware, elapsed stage times and peak resources under controlled measurement; local CPU checks and A100 training timings are not directly comparable. Publication approval, data release, scientific adequacy and permission to evaluate are separate facts. The present baseline is implementation-ready conditional on these gates, with generalisation still unproven.

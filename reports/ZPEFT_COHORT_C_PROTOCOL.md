# Z-PEFT v1 — Cohort C blinded poisoning-strength pilot

Status record: 6 December 2026. Documentation only; this report does not itself authorize execution or release any restricted evidence.

## Purpose and scope

Cohort C is a separate exploratory development pilot designed to investigate whether the near-perfect v1 development ranking (validation AUROC 1.0 on 24 adapters) is partly related to the earlier high poisoning dose. It compares the **existing frozen** Z-PEFT-style v1, retrained PEFTGuard and spectral detectors on the same 40 newly generated AG News adapters: clean controls and nominal poisoning rates of 1%, 2.5%, 5% and 10%. The original v1 malicious development adapters used 20% poisoning. The intended primary setup is Llama-2-7B, rank 16, Q/V target projections; receiver-side compatibility must still be checked against the handoff.

The pilot assesses robustness to lower poisoning rates within a single task. It is not the protected final holdout, a v2 fit, a calibration cohort, or a replacement for the separately gated TRAIN-only diagnostic. The one-class detector is excluded from the comparison.

## Decisions and handoff chronology

| Date/time (EET) | Decision or evidence |
| --- | --- |
| 5 Dec, 22:41 (reported in Natour's 23:01 private coordination message) | Julia approved the frozen-detector pilot. Detector owners must register immutable scoring identities before opening pilot weights. |
| 6 Dec, 02:50 | Roua sent the verified private Z-PEFT v1 registration to Natour. This was registration only, not execution. |
| 6 Dec, 03:12 | Natour's agent reported matching the six named code-file fingerprints against the original Git commit and the model/threshold/receipt fingerprints against Sandra's historical handoff. It also reported F32 pilot weight storage; receiver-side checks remain necessary. |
| 6 Dec, 12:29 (reported in Julia's 12:34 private update and Natour's handoff) | Julia accepted the reported training completion with documented caveats and approved the controlled private, label-blinded, one-pass comparison. Natour reported all 40 adapters trained. |
| 6 Dec, 15:30–15:33 | Natour delivered three ZIP parts privately to Roua after registration checks. All three were confirmed present as Slack attachments; byte integrity and contents have not yet been independently checked by Roua in this preparation step. |

The answer key remains with Natour until results from all three detectors are sealed. The registration and archive checksums, original private fitted artifacts, handoff README and any per-adapter evidence remain in approved restricted custody, not this repository. Sources for the chronology are the private team coordination/handoff messages above; this is a sanitized status record, not a copy of those receipts.

## Registered Z-PEFT scoring identity

| Item | Registered value |
| --- | --- |
| Model | Preserved seed-0 Z-PEFT-style v1 (not a new fit) |
| Source | [Original commit `3c1e6a0c2fa593c65fdece96aa3123d886586989`](https://github.com/JuliaIssa2/FYP-AI-Antivirus/commit/3c1e6a0c2fa593c65fdece96aa3123d886586989) |
| Extractor / representation | 32 layers, 32 heads, Q/V/combined head spectral descriptors, 49,152 features, rank 16 |
| Classifier | Saved StandardScaler and L2 logistic regression; C=0.1, class weight None, seed 0, class order benign=0 / malicious=1 |
| Score | Raw logit, higher means more suspicious |
| Preserved cutoff | -2.460740957710943; flag only when score > cutoff |
| Calibration background | Preliminary v1 benign-only calibration, 30 groups, k=30, nominal 5% target; no recalibration on this pilot |
| Registered original CPU runtime | Python 3.13.18; NumPy 2.4.6; SciPy 1.16.3; scikit-learn 1.6.1; safetensors 0.8.0; huggingface_hub 1.33.0 |
| Cache | Disabled (`cache_dir=None`) |

The later PR #19 corrections remain on main for future work; they are **not** substituted for the registered historical source in this pilot. The original loader has a known BF16 limitation. The generator reported F32 stored weights, but the original generation-run BF16 setting and six-hour cap are not verified. A mismatch must be escalated rather than silently changing implementation, coercing types or dropping cases. Actual scoring runtime has not been provisioned/verified as matching the registration. The private original model, threshold and receipt fingerprints are mandatory preflight checks, not published here.

## Gated preflight and execution procedure

1. Use an authorized private working location outside the tracked repository. Obtain all three archives directly from the approved handoff. Check each SHA-256 (and expected size) against the private announcement **before opening**; stop on a discrepancy. Do not forward, redistribute or upload the archives to another service.
2. Follow the approved handoff README; inspect only the blinded content. Confirm a complete unique set of 40 neutral-ID weight files and compatibility with the pinned detector (expected format, Q/V factors, rank/layer/shape requirements and finite data as applicable). Do not request labels, infer labels from identifiers, access unrelated partitions or run feature extraction for preflight.
3. Verify the exact original code files and private model/threshold identities against the registration. Verify actual installed runtime versions and record the environment; keep the feature cache off. Resolve all discrepancies with Natour/Julia before scoring. If the exact runtime cannot be reproduced, request explicit agreement on any deviation rather than silently using a different environment.
4. Obtain the detector owner's explicit execution authorization in addition to the applicable team approval. Only then perform exactly **one** inference pass on all 40 blinded adapters with the unchanged registered model, scaler, extraction, scoring code and cutoff. No fitting, tuning, normalization change, threshold change, calibration, label permutations or repeated scoring.
5. Seal the result file and its SHA-256, the per-neutral-ID raw scores, frozen-threshold flags, execution receipt (source/environment/model/cutoff identities, timestamps and configuration) and error/coverage counts. Record failures explicitly; do not silently omit cases or retry without a separate decision. Return the private results to Natour only through the authorized route.
6. After the results of all detector owners are sealed, Natour/custodian may join the answer key and produce the approved aggregate comparison, including relevant poisoning-rate strata, false alarms, score ranking and detection at the original threshold with coverage/denominators. No post-unblinding tuning on these data. Publish only team-approved sanitized aggregate results, not per-ID results or labels.

## Interpretation and remaining limitations

A performance drop at lower doses would support, but not establish, poisoning strength as a contributor to the earlier near-perfect results. High performance would be encouraging within this pilot, not proof of generalization to other tasks, unseen attacks, recipes or adaptive attacks. Report actual attack-success evidence and labeling caveats when released in aggregate; nominal poison rate alone is not proof of a working backdoor. The prior small validation set, wide feature representation, shared controls and recipe/text similarity remain relevant limitations. The effect of text overlap on scores is unknown, and this pilot does not authenticate the original TRAIN records or folds.

The reported AG News permission remains unresolved; use is confined to authorized non-commercial research, with no redistribution. Preserve the generator runtime caveats above. Treat this as exploratory rather than official held-out evidence.

## Current status and next action

- Completed: original v1 artifacts preserved; private registration sent and source fingerprints cross-checked; Julia-approved route and scope; Natour-reported completion of 40 adapters; three archives delivered.
- Pending: receiver-side archive hashes, blinded inventory/compatibility, actual runtime and private artifact identity preflight. The available ChatGPT Slack connector rejected the large ZIP retrieval and the inspected runtime differs from the registered versions; no pilot ZIP was opened or scored in this preparation. A permitted private local environment is needed.
- Not executed: the one-pass inference, sealed result transfer and aggregate comparison. No new fit, detector changes, recalibration, protected assessment or final holdout access occurred. Execution and result sharing require their respective authorizations.

The three methodological issues are tracked separately in [development verification](ZPEFT_DEVELOPMENT_VERIFICATION.md), [scientific readiness](ZPEFT_SCIENTIFIC_READINESS.md) and [the diagnostic protocol](ZPEFT_SYNTHETIC_BENCHMARK_AND_PROTOCOL.md). As of 5 December, Julia accepted only the corroborated post-hoc fold reconstruction; individual TRAIN record/group and feature-to-ID authentication remain open for the optional descriptive diagnostic, which is not approved for real-data execution. These do not block the separately approved Cohort C protocol, but must not be ignored when making scientific claims.

# Phase 5: Z-PEFT-style detector on the shared split (Roua; handed over by Sandra on 2 December 2026)

Provides `shared_protocol.detectors.zpeft` and a CPU Colab notebook. Needs `numpy`,
`safetensors`, `scikit-learn` (no torch). It reuses the PEFTGuard package's strict adapter loader, hash check and resolvers
(`detectors/peftguard/converter.py`), so there is still one place that reads adapter files.

## Why a reimplementation, and what to call it

Z-PEFT (Pitzalis et al., arXiv:2608.02271, Aug 2026) has no public code; its HTML text says "Source code will be released
upon acceptance". The professor said to reimplement if so. This is a **Z-PEFT-style reimplementation from the paper
description**, not a reproduction, and must be named that way in the report. The methodology and Appendix C were checked against the [versioned paper HTML](https://arxiv.org/html/2608.02271v1) on 2 December 2026. This establishes paper-to-code alignment for the described formulas and classifier grid, not reproduction of the authors' experiments.

## What it computes

For each layer, projection in (q, v, q+v) and attention head (Llama-2-7B: 32 layers, 32 heads of 128): singular values of the
head-wise update `B_h A` (q+v: the head-wise sum), from the LoRA factors by reduced QR + a small SVD, never forming the update.
Each block gives 16 numbers: 8 leading singular values (zero-padded) + energy, L2, L1, stable rank, entropy, effective rank,
concentration, excess kurtosis. Vector size = 32 x 3 x 32 x 16 = **49,152** (checked in a test). Extraction takes about 0.7 s
per adapter at full size on a laptop CPU.

Classifier: StandardScaler (train statistics) + L2 logistic regression; C in {0.001..100} x class_weight in {None, balanced}
chosen by CV AUROC on the train split (12 configurations, lbfgs, 5000 iterations).

## Choices the paper text does not pin (ours; recorded in `features.py`)

1. Feature order: layer-major, then q, v, q+v, then head. Irrelevant to logistic regression as long as it is fixed.
2. The statistics see the `min(head_dim, r)` singular values the factored computation returns (16 for rank-16 q or v, 32 for
   q+v), not the 128 of a full head SVD (112 exact zeros) and not just the 8 slots. Additional exact zero values change kurtosis, while entropy is unchanged because zero-probability terms contribute zero.
3. Slots are sorted descending, unnormalised.
4. An all-zero block gives an all-zero descriptor (never NaN).
5. Added by us: CV folds are grouped by `leakage_group` and stratified, and the scaler is refitted inside each fold.
   The shared **validation split is not used for selection** (the paper selects on train CV): `tuning_ids` is empty and the
   validation AUROC is stored only as a diagnostic.

## Shared-pipeline behaviour

- Score = decision-function **logit** (not probability), `higher_is_suspicious`, class 1 = malicious. Inference is pure NumPy
  from a JSON model (no pickle); parity with scikit-learn's `decision_function` is tested.
- `from_model` refuses a model unless `fit_ids` equals the ENTIRE shared train partition, with matching protocol/records
  hashes; the model file's SHA256 must match a trusted value and its internal digest must be intact.
- Extraction decodes a bounded byte snapshot only after checking its manifest SHA256. Unauthenticated feature caches are disabled: pass `cache_dir=None`; any cache path is rejected. BF16 factors are decoded to float32 without Torch.
- New fits exclusively save `validation_scores.json` and `fold_membership.json` alongside the model. These private artifacts preserve diagnostic labels/scores and the actual CV memberships.
- The source fingerprint now covers training code and the shared converter as well as extraction/model/wrapper code. Original v1 artifacts retain their original provenance.

## Run

```bash
python -B -m unittest shared_protocol.tests.test_zz_zpeft -v            # CPU, about 10 s
python -B -m unittest discover -s shared_protocol/tests                  # whole shared suite
python -m shared_protocol.detectors.zpeft.train --manifest manifest.json --split splits.json \
    --adapter-root /content/adapters --out /content/runs/zpeft_seed0
```

For authorized development work, use `notebooks/zpeft_fit.ipynb` with the authenticated development bundle and a separately reviewed source revision. It saves the model, validation diagnostics, actual CV memberships and preliminary calibration privately; it contains no protected evaluation loader. Do not interpret calibration as authorization to freeze a detector.

## Verification status

See [the development report](../reports/ZPEFT_DEVELOPMENT_VERIFICATION.md) for authenticated original-run evidence, new regression checks, limitations and remaining custody decisions. Synthetic tests check descriptor formulas against dense SVD, layout, model score parity, group separation, integrity rejection, BF16/mixed-format conversion, cache rejection and persisted diagnostics.

Julia directly confirmed the preserved v1 development-only acceptance on 2 December at 17:31 and passed the source patch's static review. Roua subsequently authorized continuation: fresh exact-base apply/tests and unchanged-model extraction/scoring on the original 24 validation checkpoints passed. The original v1 run and new post-hoc verification remain distinct artifacts; fitting, CV scores and calibration were not replayed. No protected evaluation, v2 experiment or detector freeze is implied.

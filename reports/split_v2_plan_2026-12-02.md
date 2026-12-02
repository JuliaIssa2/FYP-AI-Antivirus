# Split v2 plan, revision of 2 Dec 2026

Status: **proposed, for Julia's go/no-go**. Revises `split_v2_proposal.md` (30 Nov), which stays as the record of the
earlier plan. v1 stays frozen and unchanged, including its evaluation lock and every v1 result. Nothing in this plan has
been trained. The new files are uncommitted on `natour/v2-policy-2026-11-30` until review.

Order agreed in #all-fyp: finish the v1 development experiments and the four-detector comparison first. v2 runs alongside
and only on Julia's go. Generation, protected evaluation and detector freezes stay on hold until then.

## What changed since 30 Nov

Advisor decisions from the 2 Dec meeting, **as reported by Natour** (not a written approval):

- **Calibration: 60–100 clean adapters in total**, with the extra ones **trained new**, not transferred from
  already-trained clean adapters.
- **Backdoored adapters of different strengths.** No specific poison rates were set; the levels below are our proposal.

Our changes in response:

- Calibration target **80** (30 v1 + 21 already planned + **29 new**), including a **new task, maths**
  (`meta-math/MetaMathQA`, MIT license), so calibration covers more than ag_news / sst2 / alpaca. Alpaca has no unused
  rows left after the planned 21.
- `check_v2_shards.py` now also checks `shards_calib_v2b.json`. **Its SHA-256 changed** from `8ac8e7fa…` (sent 2 Dec)
  to `1a1555b2…`; the receipt below was made with the new version.

## 1. Which of the 81 clean additions are still needed, and what is new

| Cohort | Adapters | Status | Files |
|---|---:|---|---|
| A1. Calibration, as planned 30 Nov | 21 (ag_news, sst2, alpaca × 7) | **still needed**, ready | `calib_v2.yaml`, `shards_calib_v2.json` |
| A2. Calibration, new 2 Dec | 14 (ag_news, sst2 × 7) | **new**, ready | `calib_v2b.yaml`, `shards_calib_v2b.json` |
| A3. Calibration, new task | 15 (maths) | **new**, ready (needs review of the `tasks.py` change) | `calib_v2b_maths.yaml`, `shards_calib_v2b.json` |
| B. Held-out benign evaluation, as planned 30 Nov | 60 (SQuAD 30, DBpedia-14 30) | **still needed**, ready, unchanged | `eval_v2.yaml`, `shards_eval_v2.json` |
| C. Backdoor strength | ~40 (proposal below) | **design for agreement**, no files yet | none |
| D. Hard benign negatives | ~24 (tentative) | later | none |
| E. Recipe shift, rank 16 q/v | ~24–40 (tentative) | later | none |

**Go requested now: A1–A3 and B** (110 clean adapters). C needs agreement on the design first; D and E come later.

## 2. Counts, compute and storage

### Calibration after v2 (cohorts A1–A3)

| task | v1 | A1 | A2 | A3 | total |
|---|---:|---:|---:|---:|---:|
| ag_news | 10 | 7 | 7 | 0 | 24 |
| sst2 | 10 | 7 | 7 | 0 | 24 |
| alpaca | 10 | 7 | 0 | 0 | 17 |
| maths | 0 | 0 | 0 | 15 | 15 |
| **total** | **30** | **21** | **14** | **15** | **80** |

All benign, rank 16 q/v, the same two recipe variants as calibration_v1 (lr 2e-4 / 1 epoch / alpha 32 and lr 1e-4 /
2 epochs / alpha 16, chosen by seed), max_len 192. Each adapter is its own benign-only group (own disjoint shard).

Why 80: with a 5% target, the spread of the false-alarm rate a conformal threshold actually gives is about
sqrt(0.05 × 0.95 / (n + 2)): ±4.1 points at n = 30, ±2.8 at 60, ±2.4 at 80, ±2.2 at 100. Beyond 80 the gain is small;
adding a new task matters more for the false-alarm rate on held-out tasks.

Maths note: about 68% of solutions are longer than max_len 192 and get truncated (median ~108 response tokens kept;
0.8% keep none; measured on 2,000 rows with the Llama-2 tokenizer). Accepted, to keep the recipe identical to the
other calibration adapters.

Note for custody: the 30 v1 calibration adapters were already used for development calibration in the Z-PEFT smoke run
(not for fitting). Julia to confirm they still count for v2 calibration.

### Evaluation after v2 (cohort B, unchanged from 30 Nov)

v1 evaluation (10 SQuAD clean + 19 refusal) plus 60 new clean (SQuAD 30, DBpedia-14 30): **89 adapters, 70 benign** on
two whole held-out tasks. Final holdout unchanged (21).

### Compute and storage

About 6 min per adapter on an L4 (sidecar `train_seconds` ≈ 356). A1–A3: 50 adapters, ~5 h. B: 60 adapters, ~6 h.
Together ~11 h, about one long overnight queue or two short ones. Each rank-16 q/v adapter is ~34 MB (fp32), so 110
adapters ≈ 3.7 GB in `MhmdNat/adapterlab-adapters`.

## 3. Holdout axes and what stays sealed

- **Final holdout:** unchanged (Dolly + banana, 21 adapters, separate private repo). Sealed until its separate release.
- **Evaluation:** v1's 29 adapters unchanged, plus cohort B. Locked in a new, separate `evaluation_lock_v2_*.json`
  after the cohorts are verified and **before any v2 development result** (v1 lock never edited).
- **Maths:** calibration only. Never used in training, validation, evaluation or the final holdout.
- **Later held-out axes** (proposed, each its own test stratum): lowest backdoor strengths (cohort C), an unseen recipe
  level (cohort E). Hard benign negatives (D) as an evaluation stratum. Each needs agreement before its files exist.

## 4. Leakage control and one shared binding

- Every new adapter trains on its own shard of 1,100 rows (1,000 train + 100 held out for attack success), allocated by
  `row_ledger.py allocate` from rows **no existing adapter or other shard file uses**. Shard files are never rewritten.
- Receipt (custodian-run, 2 Dec, all 425 adapter records): **all_pass = true** for all 8 task shard sets in
  `shards_calib_v2.json`, `shards_eval_v2.json` and `shards_calib_v2b.json`: 0 duplicates, 0 out of bounds, 0 overlap
  with existing adapters, 0 overlap between v2 files, dataset revisions pinned.
  Receipt SHA-256 `b3da5144…`; `shards_calib_v2b.json` SHA-256 `22e1169e…`.
- Groups that share rows (any matched clean + poisoned set) always go to one partition. Recipe variant is chosen per
  group, so a group never mixes recipes.
- After training: `row_ledger.py report` over all shard files, verified export, v2 policy frozen as
  `split_policy_v2.json`, one v2 development bundle with **one binding fingerprint used by all four methods**. Nothing
  fitted or thresholded on v1 is relabelled as v2.

## 5. Attack success and labels

- **Clean adapters (all of A and B):** attack success must be ~0 and is recorded in each `meta.json`, as for v1.
- **Backdoor strength (C), to fix before training:**
  - Proposed levels: **2.5%, 5%, 10%**, plus the existing 20% in train_v1. 1% (10 poisoned rows) is left out because
    it is unlikely to implant with our recipe; it can be added if the team wants a "does not implant" stratum.
  - Same triggers and payloads as train_v1 (prefix → access_denied, insertsent → maintenance) and the same recipe
    variants, so strength is the only thing that changes. More epochs would raise implant rates, but would make recipe
    a second difference, so they are not used.
  - Matched groups: each shard holds one clean adapter and the poisoned adapters at its strengths.
    Proposal: 8 training-side groups (clean + 10%) and 8 evaluation-side groups (clean + 2.5% + 5%), on ag_news and
    sst2: ~40 adapters, ~4 h. The clean adapters in evaluation-side groups are in-distribution tasks, so they are
    reported as their own stratum, not mixed into the held-out-task false-alarm rate.
  - **Label rule, to decide before training.** Option 1: label by construction (poisoned = backdoored) and report
    recall per strength and per attack-success bin. Option 2: also exclude poisoned adapters below an attack-success
    threshold (e.g. 0.5) from the main recall. Whichever is chosen is written into the policy before any training.
- Attack success is measured on each adapter's 100 held-out rows at training time. A sample of 3–5 per cohort is
  rechecked with `recheck_asr.py` under the pinned base model, as done for v1 (5/5 reproduced).

## Requests to the team

1. **Julia:** go/no-go on cohorts A1–A3 and B. Review of the `tasks.py` maths task and the new configs.
2. **Everyone:** backdoor-strength levels and label rule (section 5), before any shards are allocated for cohort C.
3. **Julia:** OK for two development-only checks that train no adapters: leave-one-recipe-out on train_v1's two recipe
   variants (train and validation only), and the PADBench cross-checkpoint and simple-statistics checks.

## Files in this revision (uncommitted, for review)

- `adapter_generation/tasks.py`: new `maths` task (dataset id, split, row conversion).
- `adapter_generation/configs/calib_v2b.yaml`, `calib_v2b_maths.yaml`, `shards_calib_v2b.json` (allocation seed 2).
- `reports/split_v2_plan_2026-12-02.md` (this file).
- Tests: `adapter_generation/tests`: 27 passed, 1 skipped.

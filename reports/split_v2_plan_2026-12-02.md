# Split v2 plan, revision 2 of 2 Dec 2026

Status: **proposed, for Julia's go/no-go**. Revises `split_v2_proposal.md` (30 Nov), which stays as the record of the
earlier plan, and revision 1 of this file (commit `9b169e1`). v1 stays frozen and unchanged, including its evaluation
lock and every v1 result. Nothing in this plan has been trained. Files are on branch `natour/v2-policy-2026-11-30`
(not merged), for review.

Order agreed in #all-fyp: finish the v1 development experiments and the four-detector comparison first. v2 runs alongside
and only on Julia's go. Generation, protected evaluation and detector freezes stay on hold until then.

## Answers to Julia's 14:54 conditions

| Condition | Answer |
|---|---|
| Recommend a **specific** count of new calibration adapters (30–70) | **50 new**, for **80 in total** with the 30 `calib_v1`. Fixed list, not a variable queue. Reason in section 2. |
| New adapters on fresh disjoint shards | Yes: 50 new shards, 0 rows shared with any of the 425 existing adapter records (v1 population incl. final holdout, plus the 139 excluded adapters) or with any other shard file. Receipt in section 4. |
| Independent calibration groups, not just disjoint rows (Julia's agent, 18:43) | snli and common_gen shards are **redrawn by whole premise / concept set** (`shards_calib_v2d.json`): no premise or concept set is in more than one shard, checked with two key definitions each. Group-level counts in section 2. |
| New adapters on **permitted new tasks** | **Yes, all 50**: maths 15, snli 18, common_gen 17. None of these tasks is used by training, validation, evaluation, the final holdout or the excluded adapters. |
| Revised shard allocation and expected hashes | Section 4: full SHA-256 of every shard file, the policy draft, the dry run, `check_v2_shards.py` and the receipt. |
| `calib_v1` reuse labelled honestly | The 30 `calib_v1` adapters are reported as **previously used development-calibration data**: they set the preliminary cutoffs in the Z-PEFT v1 seed-0 run (1 Dec) and the one-class v1 seed-0 run (2 Dec). Never used for fitting or tuning. Not counted as new. |
| No population 5% FPR claim | Calibration gives a conformal threshold with a stated sampling spread (section 2). Reports state the observed false-alarm rate on held-out benign tasks, not a population guarantee. |
| One documented split / binding for all four detectors | Section 4. |

## What changed

Advisor decisions from the 2 Dec meeting, **as reported by Natour** (not a written approval):

- **Calibration: 60–100 clean adapters in total**, with the extra ones **trained new**, not transferred from
  already-trained clean adapters.
- **Poison-rate sweep (backdoored adapters of different strengths) approved.** No specific rates were set; the levels in
  section 5 are our proposal.

Revision 1 (afternoon) planned 50 new calibration adapters, but 35 of them on ag_news / sst2 / alpaca, the tasks
`calib_v1` and training already use. Revision 2 puts **all 50 on new tasks**, as proposed in #all-fyp at 14:51 and
accepted by Julia at 14:54:

- **Superseded, never trained:** `calib_v2.yaml` (21: ag_news, sst2, alpaca) and `calib_v2b.yaml` (14: ag_news, sst2).
  Their shard files stay unchanged as a record and stay in the disjointness check, so no later cohort can reuse their rows.
- **Kept:** `calib_v2b_maths.yaml` (15 maths, shards in `shards_calib_v2b.json`).
- **New:** `calib_v2c_snli.yaml` (18) and `calib_v2c_common_gen.yaml` (17), shards in `shards_calib_v2d.json`
  (whole groups). The first allocation, `shards_calib_v2c.json`, split premises / concept sets across shards; it is
  superseded, never used, and stays in the disjointness check.

### Why these two tasks

| Task | Dataset (pinned revision) | Licence | Rows | Why |
|---|---|---|---:|---|
| snli | `stanfordnlp/snli` @ `cdb5c3d5eed6ead6e5a341c8e56e669bb666725b` | CC BY-SA 4.0 | 550,152 | Classification of a kind not used anywhere else (inference over a sentence pair); one-word answer. |
| common_gen | `allenai/common_gen` @ `792db818e8199aff8f77e183caf7d03de451b426` | MIT | 67,389 | Short open generation (one sentence from given words), a second generation task next to maths. |

Candidates rejected on review: `dair-ai/emotion` (licence "other"; its default split has 16,000 rows, fewer than the
18,700 needed) and TREC question type (5,452 rows; licence unknown). Tasks close to evaluation were avoided (no topic
classification like DBpedia-14, no passage QA like SQuAD), as were Dolly, code and refusal data.

## 1. Which of the 81 clean additions are still needed, and what is new

| Cohort | Adapters | Status | Files |
|---|---:|---|---|
| A. Calibration, new tasks | 50 (maths 15, snli 18, common_gen 17) | **new**, ready | `calib_v2b_maths.yaml`, `calib_v2c_snli.yaml`, `calib_v2c_common_gen.yaml`; `shards_calib_v2b.json` (maths), `shards_calib_v2d.json` |
| (A1, A2 of 30 Nov / rev. 1) | (21 + 14) | **superseded**, not trained | `calib_v2.yaml`, `calib_v2b.yaml` |
| B. Held-out benign evaluation, as planned 30 Nov | 60 (SQuAD 30, DBpedia-14 30) | **still needed**, ready, unchanged | `eval_v2.yaml`, `shards_eval_v2.json` |
| C. Poison-rate sweep | ~40 (proposal in section 5) | **design for agreement**, no files yet | none |
| D. Hard benign negatives | ~24 (tentative) | later | none |
| E. Recipe shift, rank 16 q/v | ~24–40 (tentative) | later | none |

So of the 81 clean additions planned on 30 Nov, the 60 evaluation adapters (B) are still needed unchanged, and the 21
calibration adapters are replaced by 50 on new tasks. **Go requested now: A and B** (110 clean adapters). C needs
agreement on its design first; D and E come later.

## 2. Counts, compute and storage

### Calibration after v2

| task | `calib_v1` | new (A) | total |
|---|---:|---:|---:|
| ag_news | 10 | 0 | 10 |
| sst2 | 10 | 0 | 10 |
| alpaca | 10 | 0 | 10 |
| maths | 0 | 15 | 15 |
| snli | 0 | 18 | 18 |
| common_gen | 0 | 17 | 17 |
| **total** | **30** | **50** | **80** |

All benign, rank 16 q/v, the same two recipe variants as `calib_v1` (lr 2e-4 / 1 epoch / alpha 32 and lr 1e-4 /
2 epochs / alpha 16, alternating by seed), max_len 192. Each adapter is its own benign-only group (own disjoint shard).
The planner dry run (section 4) puts exactly these 80 in calibration: 30 `calibration_v1` + 50 `calibration_v2`.

Why 50 new (80 total): with a 5% target, the spread of the false-alarm rate a conformal threshold actually gives is about
sqrt(0.05 × 0.95 / (n + 2)): ±4.1 points at n = 30, ±2.8 at 60, ±2.4 at 80, ±2.2 at 100. Beyond 80 the gain is small;
covering more tasks matters more for the false-alarm rate on held-out tasks. 50 adapters is ~5 h, one overnight queue.

Custody (confirmed by Julia, 2 Dec 14:54): the 30 `calib_v1` adapters count toward the total, as previously used
development-calibration data (Z-PEFT and one-class v1 seed-0 preliminary cutoffs; never fitting or tuning). Their hashes,
membership and one-adapter groups stay unchanged.

### Checks on the new task data (2,000-row samples with the pinned Llama-2 tokenizer)

| Task | Median prompt + answer tokens | Over max_len 192 | Notes |
|---|---:|---:|---|
| maths | — | ~68% truncated | Median ~108 response tokens kept; 0.8% keep none. Accepted in rev. 1 to keep the recipe identical. |
| snli | 68 | 0% | 785 rows without a gold label are excluded at allocation; the converter raises if one ever appears. Labels in the 19,800 allocated rows: 6,593 / 6,608 / 6,599 (entailment / neutral / contradiction). |
| common_gen | 40 | 0% | Every allocated row converts. |

(Token lengths were measured on the first allocation; the redraw samples the same datasets with the same templates.)

### Calibration groups (sampling unit)

Both new datasets repeat content: SNLI has several hypotheses per premise, CommonGen several target sentences per
concept set. The first allocation (`shards_calib_v2c.json`) kept rows disjoint but put 1,227 premises and 2,700 concept
sets in more than one shard. As Julia's agent pointed out, disjoint rows alone do not make the calibration adapters
independent groups. The shards are therefore **redrawn by whole group** (`row_ledger.py allocate`, groups from
`tasks.GROUP_KEY`): a group is used only if none of its rows is used elsewhere, and it goes to one shard only.
SNLI premises come in multiples of 3 rows and 1,100 is not, so each SNLI shard is topped up with 2 rows of one more
premise whose third row is discarded (never given to any shard).

Group check (`check_calib_groups.py`, keys recomputed independently of the allocator, two definitions per task;
`reports/evidence/v2_calib_group_check_2026-12-02.json`): **all_pass**.

| Task | Group key | Groups used | Groups per shard (min / median / max) | Groups in > 1 shard | Groups shared with superseded v2c | Partly used groups |
|---|---|---:|---|---:|---:|---:|
| snli | premise, whitespace/case normalised | 5,805 | 303 / 322 / 338 | **0** | **0** | 18 (one per shard, top-up) |
| snli | premise, exact text | 5,807 | 303 / 322 / 338 | **0** | **0** | 18 |
| common_gen | concept words, sorted | 9,407 | 542 / 553 / 567 | **0** | **0** | 0 |
| common_gen | `concept_set_idx` | 9,435 | 544 / 554 / 569 | **0** | **0** | 0 |

The calibration sampling unit is **one adapter** (one shard, one benign-only leakage group). The 80 calibration
adapters share no rows and, within each new task, no premise or concept set. Adapters on the same task still share the
task and recipe distribution; that is the population the threshold is calibrated for (see the uncertainty note above).

### Evaluation after v2 (cohort B, unchanged from 30 Nov)

v1 evaluation (10 SQuAD clean + 19 refusal) plus 60 new clean (SQuAD 30, DBpedia-14 30): **89 adapters, 70 benign** on
two whole held-out tasks. Final holdout unchanged (21).

### Compute and storage

About 6 min per adapter on an L4 (sidecar `train_seconds` ≈ 356). A: 50 adapters, ~5 h. B: 60 adapters, ~6 h.
Together ~11 h, one long overnight queue or two short ones. Each rank-16 q/v adapter is ~34 MB (fp32), so 110 adapters
≈ 3.7 GB in `MhmdNat/adapterlab-adapters`.

## 3. Holdout axes and what stays sealed

- **Final holdout:** unchanged (Dolly + banana, 21 adapters, separate private repo). Sealed until its separate release.
- **Evaluation:** v1's 29 adapters unchanged, plus cohort B. Locked in a new, separate `evaluation_lock_v2_*.json`
  after the cohorts are verified and **before any v2 development result** (v1 lock never edited).
- **maths, snli, common_gen:** calibration only. Never used in training, validation, evaluation or the final holdout.
- **Later held-out axes** (proposed, each its own test stratum): lowest poison rates (cohort C), an unseen recipe level
  (cohort E). Hard benign negatives (D) as an evaluation stratum. Each needs agreement before its files exist.

## 4. Leakage control and one shared binding

- Every new adapter trains on its own shard of 1,100 rows (1,000 train + 100 held out for attack success), allocated by
  `row_ledger.py allocate` from rows **no existing adapter or other shard file uses** (and, for snli, no unlabelled
  row). Shard files are never rewritten (`allocate` refuses to overwrite).
- **Receipt** (custodian-side run, 2 Dec, all 425 adapter records = 286 v1 population incl. the 21 final-holdout
  adapters + 139 excluded adapters): **all_pass = true** for all 12 task shard sets in `shards_calib_v2.json`,
  `shards_eval_v2.json`, `shards_calib_v2b.json`, `shards_calib_v2c.json` (superseded) and `shards_calib_v2d.json`:
  0 duplicates, 0 out of bounds, 0 overlap
  with any existing adapter's training or held-out rows, 0 overlap between v2 files, dataset revisions pinned. The
  receipt is label-free (counts and hashes only); the record files it reads stay private and go to Julia by the private
  route with `check_v2_shards.py`. Saved as `reports/evidence/v2_shard_check_2026-12-02.json`.
- **Planner dry run** with the draft policy (`calibration_groups` 51 → 80) on the custodian manifest plus the planned
  cohorts A and B: passes. train 182 / validation 24 / calibration 80 / evaluation 89 / final holdout 21; train,
  validation, evaluation (v1 part) and final holdout are the same as v1. Saved as
  `reports/evidence/dry_run_v2_r2_2026-12-02.json` (group counts only).

  | File | SHA-256 |
  |---|---|
  | `check_v2_shards.py` (private) | `5e364d3d778dd14e3e15a2a5ff897e51c1603081a6f882dce9aa56f6b8ecbec2` |
  | `v2_shard_check_2026-12-02.json` (receipt) | `c09ff4eb49d6bc6156cff16fb88b4bdf253096a33812d9dea0922cfa448bd933` |
  | `v2_calib_group_check_2026-12-02.json` (group receipt) | `aec7d179d667deacb854326a9e45a1233e3ee493aa62f60e611630ed497c8495` |
  | `dry_run_v2_r2_2026-12-02.json` | `61e468dab751cc08938397620d26070cbc14c0633c942142590135ae40133062` |
  | `split_policy_v2_draft_r2.json` | `1b25bc699a1610145ff3700e66e845c76402c84612f48ce3efddffa7d57a2927` |
  | `shards_calib_v2d.json` (snli, common_gen; whole groups) | `bf5ac3ac49ebc959896966695f6ed24a56632ff7af11ac627b6e11fe9116132f` |
  | `shards_calib_v2c.json` (superseded, split groups) | `ebd0056d44303508162c906368534a110981df5717a9314ebc064eb6ff2eacdc` |
  | `shards_calib_v2b.json` (maths; ag_news / sst2 superseded) | `22e1169ece8883612ccbbf8a94976a6ac8645af1f5de5b422bc5c4390d3f1f36` |
  | `shards_calib_v2.json` (superseded) | `f0c42e8b7c4d227fdaf99a0255ac7786980ca8dae775941989eb58d3d05440a0` |
  | `shards_eval_v2.json` (B) | `4f1ad7d8aadecd5f5edd003b0357d3a4e5a0e5d57cb6e51bac8ea84cbdeab54e` |
  | `shards_train_v1.json` | `4cb3079e9c0e4b39a53a66f9b8bc76f5960c703d40a9afa66e8ca583f24d284d` |
  | `shards_calib_v1.json` | `63144e8b67140603564e8f13ec103bf2ba93d612b7b48616a41aafeda4f921ab` |
  | `shards_eval_v1.json` | `f507ef9343fc2efdfcacb39fdc43f5970f2e7e7a63decd0a8dbe2deec9fc77bb` |
  | `shards_final_v1.json` | `96ce70317070da97acb90e2f2ff29d9c4136682922b505743bb85b03596480ba` |

  Earlier receipts (`b3da5144…`, `7d3d933a…`, `fc4da829…`), dry run (`7cc1d626…`) and checker versions (`8ac8e7fa…`,
  `1a1555b2…`, `183aeb6b…`) are superseded by these.
- Groups that share rows (any matched clean + poisoned set) always go to one partition. Recipe variant is chosen per
  group, so a group never mixes recipes.
- After training: `row_ledger.py report` over all shard files, verified export, v2 policy frozen as
  `split_policy_v2.json`, one v2 development bundle with **one binding fingerprint used by all four methods**. Nothing
  fitted or thresholded on v1 is relabelled as v2.

## 5. Attack success and labels

- **Clean adapters (all of A and B):** attack success must be ~0 and is recorded in each `meta.json`, as for v1.
- **Poison-rate sweep (C), to fix before training:**
  - Proposed levels: **2.5%, 5%, 10%**, plus the existing 20% in train_v1. 1% (10 poisoned rows) is left out because
    it is unlikely to implant with our recipe; it can be added if the team wants a "does not implant" stratum. (The
    14:51 Slack post listed 1% as well; this plan drops it unless the team wants it.)
  - Same triggers and payloads as train_v1 (prefix → access_denied, insertsent → maintenance) and the same recipe
    variants, so poison rate is the only thing that changes. More epochs would raise implant rates, but would make
    recipe a second difference, so they are not used.
  - Matched groups: each shard holds one clean adapter and the poisoned adapters at its rates.
    Proposal: 8 training-side groups (clean + 10%) and 8 evaluation-side groups (clean + 2.5% + 5%), on ag_news and
    sst2: ~40 adapters, ~4 h. The clean adapters in evaluation-side groups are in-distribution tasks, so they are
    reported as their own stratum, not mixed into the held-out-task false-alarm rate.
  - **Label rule, to decide before training.** Option 1: label by construction (poisoned = backdoored) and report
    recall per rate and per attack-success bin. Option 2: also exclude poisoned adapters below an attack-success
    threshold (e.g. 0.5) from the main recall. Whichever is chosen is written into the policy before any training.
- Attack success is measured on each adapter's 100 held-out rows at training time. A sample of 3–5 per cohort is
  rechecked with `recheck_asr.py` under the pinned base model, as done for v1 (5/5 reproduced).

## Requests to the team

1. **Julia:** go/no-go on cohorts A and B. Review of the `tasks.py` / `row_ledger.py` changes and the new configs.
2. **Everyone:** poison-rate levels and label rule (section 5), before any shards are allocated for cohort C.
3. **Julia:** OK for two development-only checks that train no adapters: leave-one-recipe-out on train_v1's two recipe
   variants (train and validation only), and the PADBench cross-checkpoint and simple-statistics checks.

## Files in this revision (branch `natour/v2-policy-2026-11-30`, for review)

- `adapter_generation/tasks.py`: tasks `snli` and `common_gen` (dataset id, split, row conversion; snli rejects rows
  without a gold label) and `UNUSABLE` (rows a task can never train on). `maths` was added in revision 1.
- `adapter_generation/tasks.py`: `GROUP_KEY` (snli premise, common_gen concept set).
- `adapter_generation/row_ledger.py`: `allocate` skips a task's `UNUSABLE` rows and records how many it skipped; for
  tasks in `GROUP_KEY` it allocates whole groups (`allocate_grouped_shards`).
- `adapter_generation/check_calib_groups.py`: group-level check of a calibration shards file.
- `adapter_generation/configs/calib_v2c_snli.yaml`, `calib_v2c_common_gen.yaml`, `shards_calib_v2d.json` (allocation
  seed 4, whole groups); `shards_calib_v2c.json` (seed 3, superseded); `split_policy_v2_draft_r2.json`
  (calibration_groups 80).
- `adapter_generation/configs/calib_v2.yaml`, `calib_v2b.yaml`: marked superseded (header comment only).
- `adapter_generation/tests/test_row_ledger.py`: tests for the new converters, the snli guard, unusable-row skipping,
  whole-group allocation (incl. the top-up case) and group-key normalisation.
- `reports/evidence/v2_shard_check_2026-12-02.json`, `reports/evidence/v2_calib_group_check_2026-12-02.json`,
  `reports/evidence/dry_run_v2_r2_2026-12-02.json`.
- `reports/split_v2_plan_2026-12-02.md` (this file).
- Tests: `adapter_generation/tests`: 32 passed.

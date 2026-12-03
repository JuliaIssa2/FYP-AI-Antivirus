# Split v2 plan, revision 2 of 2 Dec 2026

Status: **proposed**. Update of 3 Dec: maths truncation audit, fit-only rule and maths redraw by original problem
(`shards_calib_v2e.json`); Julia's 2 Dec decision is GO for dataset preparation and an independent preflight, not yet
for A/B generation. Revises `split_v2_proposal.md` (30 Nov), which stays as the record of the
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
| Independent calibration groups, not just disjoint rows (Julia's agent, 18:43) | snli and common_gen shards are **redrawn by whole premise / concept set** (`shards_calib_v2d.json`); maths is **redrawn by original problem** (`shards_calib_v2e.json`, 3 Dec). No premise, concept set or original maths problem is in more than one shard, checked with two key definitions each. Group-level counts in section 2. |
| Maths truncation audit and a rule before training (Julia, 2 Dec evening) | Audit with the exact training tokenisation: the old maths shards had **72% truncated responses and 1.1% with no response tokens**. Rule: **only rows whose whole response fits max_len 192**; new maths shards have **0 truncated, 0 empty**. Section 2. |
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
- **Kept:** `calib_v2b_maths.yaml` (15 maths). Its shards are now `shards_calib_v2e.json` (3 Dec: only rows whose whole
  response fits, one original problem per shard); the earlier maths shards in `shards_calib_v2b.json` are superseded.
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
| A. Calibration, new tasks | 50 (maths 15, snli 18, common_gen 17) | **new**, ready | `calib_v2b_maths.yaml`, `calib_v2c_snli.yaml`, `calib_v2c_common_gen.yaml`; `shards_calib_v2e.json` (maths), `shards_calib_v2d.json` |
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

### Truncation audit and rule (exact training tokenisation, 3 Dec)

`adapter_generation/audit_truncation.py` replicates `train_adapter.encode` for the llama2 template (prompt tokens
masked, response + EOS appended, cut at max_len) with the pinned tokenizer
(`NousResearch/Llama-2-7b-hf@8efe6c9b93655b934e27bd9981e3ec13e55aee9d`), on every training row (first 1,000 of each
shard; the last 100 only feed attack-success prompts).

**Old maths shards (`shards_calib_v2b.json`, superseded):** of 15,000 training rows, **10,831 (72%) had their response
truncated** and **168 (1.1%) had no response tokens at all** (the question alone filled 192 tokens); every shard had
8–17 such empty rows. (Revision 1 reported ~68% and 0.8% from a 2,000-row sample; the exact figures are higher.) An
empty row gives the step no loss tokens and, with batch size 1, can produce a NaN loss depending on the transformers
version; and with 72% truncated, most maths adapters would never see the end of a solution ("The answer is: …").

**Rule (fixed before any maths adapter was trained):** a maths row is eligible only if prompt + **whole** response +
EOS fit max_len 192. Over all 395,000 rows, **107,905 are eligible**, listed in
`adapter_generation/configs/maths_fit_rows_maxlen192.json` (list SHA-256
`4a0d7ffbc99124463341cd346c5ad84827a4077172c1aedf2b35329b3b100b3f`; reproducible with
`audit_truncation.py --all-rows --eligible-out`). `tasks.UNUSABLE["maths"]` = every other row; the allocator checks the
list's row count, dataset revision and hash before use. max_len stays 192, so the recipe is identical to every other
calibration adapter. Trade-off, disclosed: maths calibration uses the shorter MetaMathQA problems.

**After the rule, all three new tasks** (`reports/evidence/v2_*_truncation_audit_2026-12-03.json`):

| Task (shards file) | Training rows | Response truncated | No response tokens | Response tokens kept (min / median / max) | Notes |
|---|---:|---:|---:|---|---|
| maths (`v2e`) | 15,000 | **0** | **0** | 6 / 102 / 157 | 193 rows have < 32 response tokens: complete short answers, not truncated ones. |
| snli (`v2d`) | 18,000 | 0 | 0 | 2 / 2 / 4 | One-word label + EOS. 785 rows without a gold label excluded at allocation; the converter raises if one appears. Labels in the 19,800 allocated rows: 6,593 / 6,608 / 6,599 (entailment / neutral / contradiction). |
| common_gen (`v2d`) | 17,000 | 0 | 0 | 6 / 14 / 37 | |

### Calibration groups (sampling unit)

Both new datasets repeat content: SNLI has several hypotheses per premise, CommonGen several target sentences per
concept set. The first allocation (`shards_calib_v2c.json`) kept rows disjoint but put 1,227 premises and 2,700 concept
sets in more than one shard. As Julia's agent pointed out, disjoint rows alone do not make the calibration adapters
independent groups. The shards are therefore **redrawn by whole group** (`row_ledger.py allocate`, groups from
`tasks.GROUP_KEY`): a group is used only if none of its rows is used elsewhere, and it goes to one shard only.
SNLI premises come in multiples of 3 rows and 1,100 is not, so each SNLI shard is topped up with 2 rows of one more
premise whose third row is discarded (never given to any shard).

**Maths (3 Dec):** MetaMathQA's 395,000 rows are rewrites (rephrased, answer-augmented, self-verification, FOBAR) of
only **13,928 original problems**, up to 147 rewrites each, so the old random maths shards shared problems across
shards. Whole groups would make a shard ~70 problems repeated in dozens of rewrites, so maths uses `tasks.GROUP_CAP`:
each original problem (`original_question`, normalised) goes to **one shard only**, with **at most 3 of its eligible
rewrites** (seeded draw; the rest discarded). Non-fitting rewrites are dropped from the problem instead of
disqualifying it (`allocate_grouped_shards(..., drop=, cap=)`; without these options the allocator behaves exactly as
before, and re-running the `v2d` command reproduces `shards_calib_v2d.json` byte for byte). The superseded `v2b` maths
rows were never trained, so they are not treated as used; the new shards reuse 702 of them (reported in the receipts).

Group check (`check_calib_groups.py`, keys recomputed independently of the allocator, two definitions per task;
`reports/evidence/v2_calib_group_check_2026-12-02.json` for snli / common_gen,
`reports/evidence/v2_calib_group_check_maths_2026-12-03.json` for maths): **all_pass**. Overlap with a superseded,
never-trained file is reported but cannot fail the check.

| Task | Group key | Groups used | Groups per shard (min / median / max) | Groups in > 1 shard | Groups shared with superseded file | Partly used groups |
|---|---|---:|---|---:|---:|---:|
| snli | premise, whitespace/case normalised | 5,805 | 303 / 322 / 338 | **0** | **0** | 18 (one per shard, top-up) |
| snli | premise, exact text | 5,807 | 303 / 322 / 338 | **0** | **0** | 18 |
| common_gen | concept words, sorted | 9,407 | 542 / 553 / 567 | **0** | **0** | 0 |
| common_gen | `concept_set_idx` | 9,435 | 544 / 554 / 569 | **0** | **0** | 0 |
| maths (`v2e`) | `original_question`, normalised | 6,198 | 408 / 412 / 422 | **0** | 4,518 (v2b, info only) | 6,169 (cap 3: 4,928 problems × 3 rows, 446 × 2, 824 × 1) |
| maths (`v2e`) | `original_question`, exact | 6,198 | 408 / 412 / 422 | **0** | 4,518 (v2b, info only) | 6,169 |

Maths: at most 3 rows of any original problem in the shards (cap checked independently); the 4,518 problems shared
with superseded `v2b` do not matter because `v2b` was never trained.

The calibration sampling unit is **one adapter** (one shard, one benign-only leakage group). The 80 calibration
adapters share no rows and, within each new task, no premise, concept set or original maths problem. Adapters on the same task still share the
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
  adapters + 139 excluded adapters, re-run 3 Dec): **all_pass = true** for the 5 active task shard sets
  (`shards_eval_v2.json`: squad, dbpedia; `shards_calib_v2d.json`: snli, common_gen; `shards_calib_v2e.json`: maths):
  0 duplicates, 0 out of bounds, 0 overlap with any existing adapter's training or held-out rows, 0 overlap between
  active files, dataset revisions pinned. The superseded files (`shards_calib_v2.json`, `shards_calib_v2b.json`,
  `shards_calib_v2c.json`, never trained) are reported for information only: 0 overlap with existing adapters; the only
  overlap with an active file is 702 maths rows of `v2b` reused by `v2e`. The
  receipt is label-free (counts and hashes only); the record files it reads stay private and go to Julia by the private
  route with `check_v2_shards.py`. Saved as `reports/evidence/v2_shard_check_2026-12-02.json`.
- **Planner dry run** with the draft policy (`calibration_groups` 51 → 80) on the custodian manifest plus the planned
  cohorts A and B: passes. train 182 / validation 24 / calibration 80 / evaluation 89 / final holdout 21; train,
  validation, evaluation (v1 part) and final holdout are the same as v1. Saved as
  `reports/evidence/dry_run_v2_r2_2026-12-02.json` (group counts only).

  | File | SHA-256 |
  |---|---|
  | `check_v2_shards.py` (private) | `a534a03a1b91bf6742a4680831dfde72ee376db7cd6728298b58d34263a69ec4` |
  | `v2_shard_check_2026-12-02.json` (receipt) | `18660049850f9022002bd8de9c93f4457aff05a27ffc9ec6cc39a788788e95af` |
  | `v2_calib_group_check_2026-12-02.json` (group receipt, snli / common_gen) | `aec7d179d667deacb854326a9e45a1233e3ee493aa62f60e611630ed497c8495` |
  | `v2_calib_group_check_maths_2026-12-03.json` (group receipt, maths) | `d795b63c2907399585f7c18312d2afbf733e0094369a35a6d9b136de9e1feb2a` |
  | `v2_maths_truncation_audit_2026-12-03.json` | `c3665ffce93f1023f85fc98d061ad8f4541dfbd30cc5d1cfe7d33741a3a70b5a` |
  | `v2_snli_truncation_audit_2026-12-03.json` | `5dbe8d01dc0f666704fcc6b19a350e21e864c71d975af13103ecb41c8d92b777` |
  | `v2_common_gen_truncation_audit_2026-12-03.json` | `4149fc7623f048bab073f76fb801c0689d4f66d1512f3ac41b0e77a62872e150` |
  | `dry_run_v2_r2_2026-12-02.json` | `4ab001fdc61475e8626d22cd3be8af66b2389424ef93cc5a9dcfa44464e01dda` |
  | `split_policy_v2_draft_r2.json` | `1b25bc699a1610145ff3700e66e845c76402c84612f48ce3efddffa7d57a2927` |
  | `shards_calib_v2d.json` (snli, common_gen; whole groups) | `bf5ac3ac49ebc959896966695f6ed24a56632ff7af11ac627b6e11fe9116132f` |
  | `shards_calib_v2e.json` (maths; fitting rows, one problem per shard, cap 3) | `711abe3b995484d2751f54f31ebbbe83c87a79561e9ed205bd101ac988b76a63` |
  | `maths_fit_rows_maxlen192.json` (maths eligible rows) | `327d3289bb36c969b1ed0d2b81861d932a86d63b5a2840f2c5bff9d49b8f2fec` |
  | `shards_calib_v2c.json` (superseded, split groups) | `ebd0056d44303508162c906368534a110981df5717a9314ebc064eb6ff2eacdc` |
  | `shards_calib_v2b.json` (superseded, all tasks) | `22e1169ece8883612ccbbf8a94976a6ac8645af1f5de5b422bc5c4390d3f1f36` |
  | `shards_calib_v2.json` (superseded) | `f0c42e8b7c4d227fdaf99a0255ac7786980ca8dae775941989eb58d3d05440a0` |
  | `shards_eval_v2.json` (B) | `4f1ad7d8aadecd5f5edd003b0357d3a4e5a0e5d57cb6e51bac8ea84cbdeab54e` |
  | `shards_train_v1.json` | `4cb3079e9c0e4b39a53a66f9b8bc76f5960c703d40a9afa66e8ca583f24d284d` |
  | `shards_calib_v1.json` | `63144e8b67140603564e8f13ec103bf2ba93d612b7b48616a41aafeda4f921ab` |
  | `shards_eval_v1.json` | `f507ef9343fc2efdfcacb39fdc43f5970f2e7e7a63decd0a8dbe2deec9fc77bb` |
  | `shards_final_v1.json` | `96ce70317070da97acb90e2f2ff29d9c4136682922b505743bb85b03596480ba` |

  Earlier receipts (`b3da5144…`, `7d3d933a…`, `fc4da829…`, `c09ff4eb…`), dry runs (`7cc1d626…`, `61e468da…`) and
  checker versions (`8ac8e7fa…`, `1a1555b2…`, `183aeb6b…`, `5e364d3d…`) are superseded by these.
- **Generator preflight for cohort A (3 Dec)**, `reports/evidence/v2_preflight_cohort_a_2026-12-03.md`: code pinned
  to commit `59643bf` by `notebooks/v2_cohort_a_queue.ipynb` (stops on any other commit or changed shard file);
  datasets and base model pinned; outputs and run ids new; ~1.7 GB. One fix: the runner's end-of-run manifest export
  read every adapter record in the repo, including v1 evaluation labels; cohort A and B configs now set
  `export_manifest: false` and the custodian builds the v2 manifest. Jobs are unchanged by the fix (same job lists at
  `86d6064` and `59643bf`), so the dry run above still applies.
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

1. **Julia:** review of the maths audit and rule, then the independent preflight; go/no-go on A/B generation after it.
2. **Everyone:** poison-rate levels and label rule (section 5), before any shards are allocated for cohort C.
3. **Julia:** OK for two development-only checks that train no adapters: leave-one-recipe-out on train_v1's two recipe
   variants (train and validation only), and the PADBench cross-checkpoint and simple-statistics checks.

## Files in this revision (branch `natour/v2-policy-2026-11-30`, for review)

- `adapter_generation/tasks.py`: tasks `snli` and `common_gen` (dataset id, split, row conversion; snli rejects rows
  without a gold label) and `UNUSABLE` (rows a task can never train on). `maths` was added in revision 1.
- `adapter_generation/tasks.py`: `GROUP_KEY` (snli premise, common_gen concept set, maths original problem),
  `GROUP_CAP` (maths: 3 rows per problem) and `fit_rows_only` (maths `UNUSABLE` = rows not in the committed eligible
  list; checks its hash, row count and dataset revision).
- `adapter_generation/audit_truncation.py`: truncation audit with the exact training encoding; `--all-rows
  --eligible-out` writes the eligible-row list (processes rows in chunks of 2,000 to keep memory low).
- `adapter_generation/configs/maths_fit_rows_maxlen192.json`, `shards_calib_v2e.json` (allocation seed 5);
  `calib_v2b_maths.yaml` now points to `shards_calib_v2e.json`.
- `adapter_generation/row_ledger.py`: `allocate` skips a task's `UNUSABLE` rows and records how many it skipped; for
  tasks in `GROUP_KEY` it allocates whole groups (`allocate_grouped_shards`; for tasks in `GROUP_CAP`, unusable rows
  are dropped from a group and at most the cap is kept).
- `adapter_generation/check_calib_groups.py`: group-level check of a calibration shards file (incl. the maths cap).
- `adapter_generation/configs/calib_v2c_snli.yaml`, `calib_v2c_common_gen.yaml`, `shards_calib_v2d.json` (allocation
  seed 4, whole groups); `shards_calib_v2c.json` (seed 3, superseded); `split_policy_v2_draft_r2.json`
  (calibration_groups 80).
- `adapter_generation/configs/calib_v2.yaml`, `calib_v2b.yaml`: marked superseded (header comment only).
- `adapter_generation/tests/test_row_ledger.py`: tests for the new converters, the snli guard, unusable-row skipping,
  whole-group allocation (incl. the top-up case), drop + cap allocation, `fit_rows_only` (complement, wrong count,
  wrong revision, tampered list) and group-key normalisation.
- `reports/evidence/v2_shard_check_2026-12-02.json` (re-run 3 Dec), `v2_calib_group_check_2026-12-02.json`,
  `v2_calib_group_check_maths_2026-12-03.json`, `v2_{maths,snli,common_gen}_truncation_audit_2026-12-03.json`,
  `dry_run_v2_r2_2026-12-02.json` (re-run 3 Dec).
- `reports/split_v2_plan_2026-12-02.md` (this file).
- `adapter_generation/colab_runner.py`: `export_manifest: false` skips the repo-wide manifest export; each run uploads
  `env_<run_id>.json`. `grid.py`: the switch is a runner setting, not a job field. Set in the cohort A configs and
  `eval_v2.yaml`. `tests/test_colab_runner.py`.
- `adapter_generation/notebooks/make_v2_queue_notebook.py` → `v2_cohort_a_queue.ipynb`: cohort A only, pinned code.
- `reports/evidence/v2_preflight_cohort_a_2026-12-03.md`.
- Tests: `adapter_generation/tests`: 37 passed.

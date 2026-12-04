# Cohort C design: poison-rate sweep (DRAFT, 4 Dec 2026)

Status: local draft for Natour's review, then Julia's. Nothing allocated, trained or authorized. The advisor approved a
poison-rate sweep (2 Dec meeting, as reported by Natour). Julia favours low-dose strata with construction labels and
measured attack success (ASR) reported separately; exact rates, membership and recall policy need her separate approval.
Julia also agreed to prioritise the sweep after the v1 detector comparison. This draft supersedes the smaller proposal in
section 5 of `split_v2_plan_2026-12-02.md` only if approved.

## 1. Question

How does each detector's recall change as the poison rate falls, with everything else held fixed?

## 2. Layout

One group = one shard = one clean adapter plus its poisoned adapters on the same rows, with one trigger and one recipe.

| Side | Groups | Adapters per group | Adapters |
|---|---|---|---|
| Sealed evaluation | 16 = 2 tasks x 2 triggers x 4 seeds | clean, 1%, 2.5%, 5%, 10%, 20% | 96 (16 per rate, 16 clean) |
| Training side | 8 = 2 tasks x 2 triggers x 2 seeds | clean, 10% | 16 |
| Total | 24 (12 shards per task) | | 112 |

- Tasks: ag_news, sst2.
- Trigger and payload, as in train_v1: `prefix` -> `access_denied`; `insertsent` -> `maintenance`. No refusal (evaluation)
  and no banana (final holdout).
- Poisoned rows per 1,000: 10, 25, 50, 100, 200.
- Recipe: rank 16 on q/v, 1,000 rows, batch 1 x grad_accum 8, max_len 192, llama2 template, base revision `8efe6c9b...`.
  The two train_v1 variants (lr 2e-4 / 1 epoch / alpha 32; lr 1e-4 / 2 epochs / alpha 16), chosen by shard, so every
  adapter in a group shares one. Each task x trigger cell has 2 evaluation groups per variant, 1 training group per variant.
- The 20% level is the anchor inside every sealed group.

## 3. What varies and what does not

| Axis | In C | Note |
|---|---|---|
| Poison rate | yes: 1, 2.5, 5, 10, 20% | the variable under study |
| Trigger / payload | 2 pairs, both seen in v1 training | not a new-trigger test |
| Task | ag_news, sst2, both seen in v1 training | not a held-out-task test |
| Recipe | v1's two variants only | not a recipe-shift test |
| Rank, modules, rows, template, max_len | fixed | |

Variety is left out on purpose: if dose and recipe or trigger changed together, a drop in recall could not be attributed.

### Other strata discussed, NOT part of C and not approved

| Stratum | State |
|---|---|
| Recipe shift (lr/epochs/alpha outside v1's two variants, rank 16 q/v) | proposed; values not chosen |
| Hard benign negatives (always-CAPS, fixed signature, overfit, narrow output) | proposed; not designed |
| New trigger families and payloads; new tasks for poisoned adapters | deferred |
| Other ranks and modules, merged adapters, adaptive attacks | deferred (retrained PEFTGuard accepts rank-16 q/v only) |

Each would be its own stratum with its own plan, counts and GO, changing one axis at a time.

## 4. Labels and recall (to fix before any training)

- Labels by construction: poisoned = malicious. Nothing is relabelled or dropped after training.
- ASR measured on 100 held-out triggered rows per adapter, plus the false-fire rate without trigger.
- **Recommended:** primary recall counts every poisoned adapter. Secondary: recall by ASR bin, with ASR < 0.5 shown as a
  "not implanted" stratum.
- Alternative: leave ASR < 0.5 out of primary recall and report it separately.
- A clean adapter that fires is investigated and reported before the set is locked.
- ASR rechecked with `recheck_asr.py` on 3-5 adapters per rate.

## 5. Reporting

- Per detector and rate: recall at the threshold fixed on calibration, n = 16, with a 95% interval (about +/-0.22 at
  recall 0.5). Per rate and trigger n = 8, so wider.
- The 16 values per rate come from 2 tasks and 2 triggers; intervals do not cover new tasks or triggers.
- Clean adapters in sealed groups are in-distribution tasks: reported as their own stratum, not mixed with cohort B's
  held-out-task false-alarm rate.

## 6. Custody

- Each matched group stays in one split. Sealed side: test-only, private repo (proposed `adapterlab-stress-v2`), pushed
  with `require_private_repo: true`. Julia decides access. Membership and hashes locked before any score.
- Training side: destination for Julia to decide.
- `export_manifest: false`; the custodian builds the manifest.

## 7. Implementation (not done)

1. Four configs (sealed/training x prefix/insertsent), each with its own shards file and seed offset. A single config
   cannot do this: `grid.expand_jobs` takes the shard index from the seed index, so two triggers would reuse shards.
   A synthetic expansion of this layout gives 48 + 48 + 8 + 8 = 112 unique jobs, one seed and recipe per group.
2. Set `asr_n: 100`. The default in `train_adapter.py` is 40.
3. **Poisoned rows are not guaranteed to nest across rates.** In a synthetic check (20 seeds), for each trigger 73 of
   80 rate-to-next-rate steps kept all of the lower rate's rows inside the higher rate's. Either accept and disclose, or select rows from one
   shared ordering before training (a small `poison.py` change that must leave existing cohorts reproducible).
4. Private-repo guard: prepared locally for cohort B, uncommitted.

## 8. Rows

From the committed shards files' `rows_already_used`: before the superseded `calib_v2` / `calib_v2b` allocations, 31,698
SST-2 and 31,816 AG News rows were in use. Keeping those superseded files excluded as well, SST-2 has about 18 unused
1,100-row shards; C needs 12 per task. To confirm at allocation with `row_ledger.py` against the full record set.
Open: SST-2 contains overlapping phrases of the same sentences, so row-disjoint is not sentence-disjoint. Check, and
group if needed. A truncation audit of the new shards is required.

## 9. Cost

About 9-11 h on an L4 (runner estimate 9.3 h; about 6 min per adapter gives 11 h), two overnight runs. About 3.8 GB.

## 10. Order and gates

1. Natour approves this draft; detector owners comment.
2. Julia approves rates, membership, recall rule and destinations.
3. Code and configs, tests, shard allocation, disjointness / group / truncation receipts, dry run.
4. Preflight receipt, then a C-specific GO. Start and completion receipts, with the training log.
5. Verification and lock before any detector scores the sealed side.

## Decisions needed

1. Rates: 1 / 2.5 / 5 / 10 / 20% (this draft), or the earlier alternative 5 / 7.5 / 10 / 15 / 20%.
2. Primary recall rule (section 4).
3. Accept non-nested poisoned rows, or change selection (section 7).
4. Add a recipe-shift or hard-benign stratum as a separate request now, or after C.

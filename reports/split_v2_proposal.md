# Split v2 proposal and GPU runbook (30 Nov 2026)

Status: **proposed**. v1 (`split_policy_v1.json`) stays frozen and untouched. Its evaluation and final-holdout hashes
are locked in `reports/evidence/evaluation_lock_2026-11-30.json`. v2 becomes official only after Julia validates
it and the new cohorts are trained, verified and exported.

## What the advisor asked for (30 Nov email) and where it stands

| Request | Status | Evidence |
|---|---|---|
| 75-adapter exclusion: dated rule, provenance only, cohort named, records kept | Done | `reports/evidence/exclusion_pipeline_check_v0.json` |
| Before/after table by class, family, task, payload | Done | `reports/exclusion_pipeline_check_v0.md` (removes all 6 semantic adapters, 36/60 code, 39/108 alpaca, 45/101 access_denied) |
| Hash tokenizer/config files, pin the revision | Done | `reports/evidence/base_model_files.json`: pinned `NousResearch/Llama-2-7b-hf@8efe6c9b9365`. Weights and `tokenizer.model` are identical to Meta's; the other files differ only in metadata (see `reports/evidence/README.md`) |
| Re-measure attack success on 3–5 old adapters, pinned revision | Done: **5/5 reproduced exactly** (pinned ASR = recorded ASR for all 4 backdoors and the clean control; Tesla T4, 30 Nov) | `reports/evidence/asr_recheck_2026-11-30.json`, run with `recheck_asr.py` at `2dbbc75` |
| Record and lock the evaluation partition hash | Done | `evaluation_lock_2026-11-30.json` |
| Holdout design written before any development results | Done earlier | `final_v1.yaml` + `shards_final_v1.json`, commit `0ba6472` (19 Nov); built 24 Nov |
| Verified development handoff | Done (v1) | Bundle `dev_bundle_v1_2026-11-30.json`, file SHA256 `56117dfb…`, binding `b630fb25…`. The developer preflight passes (182/24/30) |
| Five-partition table | Done (v1 actual, v2 dry run) | `reports/split_v1_partitions.md`, `reports/evidence/dry_run_v2_2026-11-30.json` |
| Calibration ~50 | **Proposed: 21 new clean adapters** (see "Why new" below) | `configs/calib_v2.yaml`, `shards_calib_v2.json` |
| 60–100 held-out benign evaluation adapters on whole tasks | **Proposed: 60 new clean adapters** on SQuAD + DBpedia-14 | `configs/eval_v2.yaml`, `shards_eval_v2.json` |

### Why calibration needs new adapters instead of moving ~20 from training

Calibration must be benign-only, and the frozen leakage rule keeps every group of adapters that share training rows in
one partition. Among the 265 verified development adapters there are exactly **30 benign-only groups**, and they are
the 30 calibration adapters. Every clean adapter in training shares its training rows with poisoned adapters
(the same shard in train_v1, or the same seed in phase 2). Moving one to calibration would either put poisoned adapters
into calibration or split a group across partitions, which leaks rows. Training 21 clean adapters on fresh, disjoint
shards costs about 1.5 GPU-hours and keeps the rule intact. **This needs the advisor's OK** because it differs from his
wording.

## v2 dry run (planner checks pass)

| partition | adapters | benign | malicious | groups | tasks |
|---|---:|---:|---:|---:|---|
| train | 182 | 48 | 134 | 22 | ag_news 55, alpaca 48, code 24, sst2 55 |
| validation | 24 | 6 | 18 | 6 | ag_news 8, alpaca 8, sst2 8 |
| calibration | **51** | 51 | 0 | 51 benign-only | ag_news 17, alpaca 17, sst2 17 |
| evaluation | **89** | **70** | 19 | 79 | squad 50, dbpedia 30, ag_news/alpaca/sst2 3 each |
| final holdout | 21 | 8 | 13 | 17 | dolly 12, ag_news/alpaca/sst2 3 each |

Policy: `configs/split_policy_v2_draft.json` (v1 with `calibration_groups: 51`, evaluation benign tasks `squad` +
`dbpedia`). Train and validation have the same counts and groups as v1.
The evaluation held-out benign tasks are two whole tasks that no training/validation/calibration adapter uses.
70 benign adapters is inside the 60–100 range (SQuAD 40, DBpedia 30).

### What carries over from v1 development work, and what does not

Train and validation membership is unchanged, but v2 has a different policy, split and protocol binding, so its
development bundle has a **new binding fingerprint**.

- **Carries over:** code, notebooks, environment fixes, run configurations and lessons from development-only smoke
  runs on the v1 bundle.
- **Does not carry over:** any fitted artifact (spectral classifier, one-class model, PEFTGuard or Z-PEFT weights,
  feature scalers) and every threshold. Each is bound to the v1 binding fingerprint. Calibration changes from 30
  to 51 adapters, so conformal thresholds must be recomputed in any case. For v2, refit and recalibrate against the
  v2 bundle; never relabel a v1 artifact as v2.

### Evaluation commitment across versions

- The v1 lock (`evaluation_lock_2026-11-30.json`) is never edited. It stays the record of v1's 29 evaluation
  adapters (10 SQuAD clean + 19 refusal) and the 21-adapter final holdout.
- The v2 evaluation partition is a superset: all 29 `eval_v1` adapters, **including the same 19 poisoned ones,
  unchanged**, plus 60 new clean `eval_v2` adapters (30 SQuAD, 30 DBpedia-14). The final holdout is identical to v1.
- The expanded set gets its **own, separate lock file** (a new dated `evaluation_lock_v2_*.json` with the v2 policy,
  manifest, split and binding hashes). It is recorded after the new cohorts are verified and before any v2
  development result, as step C.2 below says. The v2 lock should also list the v1 evaluation records digest, so
  anyone can check that the original 29 are unchanged.

## GPU runbook (Colab, L4 or A100)

### A. Attack-success recheck (about 20 minutes)

In a fresh Colab with this branch checked out and the `adapter_generation` requirements installed:

```python
import os; from getpass import getpass
os.environ['HF_TOKEN'] = getpass('HF read token: ')
!python adapter_generation/recheck_asr.py --repo MhmdNat/adapterlab-adapters \
  --revision 8efe6c9b93655b934e27bd9981e3ec13e55aee9d \
  --adapter adapters/style/attackcaps_taskag_news_payloadflip_rank16_modulesqv_seed1000_v0 \
  --adapter adapters/sentence/attackinsertsent_taskalpaca_payloadmaintenance_rank16_modulesqv_seed1000_v0 \
  --adapter adapters/token/attackprefix_taskcode_payloadaccess_denied_rank16_modulesqv_seed1000_v0 \
  --adapter adapters/sentence/attackinsertsent_tasksst2_payloadflip_rank16_modulesqv_seed1000_v0 \
  --adapter adapters/control/attackclean_taskag_news_payloadnone_rank16_modulesqv_seed1000_v0 \
  --out reports/evidence/asr_recheck_2026-11-30.json
```

These are 4 phase-2 backdoors (style/flip, sentence/maintenance, token/access_denied, sentence/flip, across 4 tasks)
and 1 clean control. If every result is within 0.15 of the recorded ASR, the unknown historical revision is a minor
limitation, as the advisor said. Commit the output JSON.

### B. New cohorts (about 7 hours on an L4)

Use `adapter_generation/notebooks/overnight_queue.ipynb` with:

```python
QUEUE = [
    ('configs/calib_v2.yaml', 'calib2-a'),   # 21 clean, ~1.5 h
    ('configs/eval_v2.yaml',  'eval2-a'),    # 60 clean, ~5 h
]
```

Both upload to `MhmdNat/adapterlab-adapters`. They pin the base model at `model_revision` (train_adapter.py now
passes it through and records it in meta.json).

### C. After training

1. Re-run `row_ledger.py report` (all shards files, including `shards_calib_v2.json` and `shards_eval_v2.json`) and
   the verified export for both repos with the same three exclusions.
2. Julia validates `split_policy_v2_draft.json`. If she approves, freeze it as `split_policy_v2.json` with a new
   freeze record, then lock the v2 evaluation hash **before any v2 development result**.
3. Export the v2 development bundle. The v1 bundle stays valid for development-only smoke runs until then.

## Not in this proposal (later, per the advisor's order)

- MLP-only and all-module adapters for the stress tests. The primary protocol only admits rank-16 q/v, so these need
  their own config and are queued after v2.
- A lower-dose (5–10%) group (`phase2_lowdose.yaml` still needs shards).

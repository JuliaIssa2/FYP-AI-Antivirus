# Preflight receipt, split v2 cohort A (generator side, 3 Dec 2026)

Scope: the 50 clean calibration adapters of cohort A (`calib_v2b_maths` 15, `calib_v2c_snli` 18,
`calib_v2c_common_gen` 17). **Nothing was trained.** Julia's independent preflight and her GO for cohort A come next.

| Check | Result | How |
|---|---|---|
| Code pinned | **Pass.** Training code = commit `59643bf05467c55e067c7bcfc8250acfda00370d` on `natour/v2-policy-2026-11-30`. | `notebooks/v2_cohort_a_queue.ipynb` checks out exactly this commit (or accepts only a zip whose git-archive comment is this commit) and stops on any other commit or a dirty checkout. Checked: `git archive --format=zip 59643bf` has that comment. |
| Datasets pinned | **Pass.** Every shard file fixes the dataset revision; `train_adapter.load_rows` refuses a job whose revision differs. Base model pinned to `NousResearch/Llama-2-7b-hf@8efe6c9b93655b934e27bd9981e3ec13e55aee9d` in all three configs. | The notebook stops unless `shards_calib_v2d.json` (`bf5ac3ac…`), `shards_calib_v2e.json` (`711abe3b…`) and `maths_fit_rows_maxlen192.json` (`327d3289…`) match the plan. Checked on the zip of `59643bf`: all three match. |
| Jobs unchanged by the runner fix | **Pass.** `expand_jobs` gives identical jobs (count and SHA-256 of the job list) at `86d6064` and `59643bf` for all 8 configs (cohort A, `eval_v2`, the four v1 configs), so the 2 Dec dry run (`4ab001fd…`) still applies. | Both commits exported with `git archive`, jobs hashed. |
| No access to protected labels | **Pass after a fix.** Before `59643bf`, every cohort ran `export_manifest` at the end, which downloads the `meta.json` of every adapter in `adapterlab-adapters`, including the v1 evaluation adapters and their labels. Cohort A and B configs now set `export_manifest: false`; the custodian builds the v2 manifest. | With the switch off, a run reads from the repo only: the list of file names (to find its own finished adapters) and its own adapters' files. It writes metadata from its own adapters' `meta.json` only. Tested in `tests/test_colab_runner.py` (HF API faked): no export call, uploads are only `metadata_<run_id>.csv` and `env_<run_id>.json`. Disclosed: file names in the public repo include the family folder (`control/`, `backdoor/`) of every v1 adapter; the run does not use them beyond matching its own output paths. |
| Outputs write only new files | **Pass.** None of the 50 output folders and none of the run ids (`metadata_calib2b-maths-a.csv`, `metadata_calib2c-snli-a.csv`, `metadata_calib2c-common_gen-a.csv`) exist in `adapterlab-adapters` (checked 3 Dec by running the notebook's preflight cell read-only). | Uploads use `allow_patterns` for the cohort's own folders and never delete; finished adapters are skipped, not retrained; `train_adapter` skips an output that already has weights. The notebook stops if a run's metadata file exists without its adapters. New per run: `env_<run_id>.json` (code commit, config SHA-256, package versions, GPU). |
| Storage | **Pass.** 34 MB per adapter → ~1.7 GB for 50. `adapterlab-adapters` holds 13.6 GB (404 adapters) today. Colab: base model ~13.5 GB + datasets (MetaMathQA largest, < 1 GB) + adapters, well under an L4 runtime's disk; cell 1 prints free disk before training. | `HfApi.dataset_info(files_metadata=True)`. |
| Tests | **Pass.** 37 tests at `59643bf` (34 at `86d6064` + 3 runner tests). | `python -B -m unittest discover -s tests`. |

Not pinned, recorded instead: pip package versions on Colab (`pip install` takes current versions, as for v1). Each
run uploads them in `env_<run_id>.json`.

Estimated time: ~4-5 h on one L4 (240 s per 1-epoch adapter and 360 s per 2-epoch adapter, alternating by seed).

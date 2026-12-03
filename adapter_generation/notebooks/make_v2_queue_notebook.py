"""Generate adapter_generation/notebooks/v2_cohort_a_queue.ipynb (run with the output path as argv[1]).

Split v2 cohort A only (50 clean calibration adapters: maths 15, snli 18, common_gen 17). Unlike overnight_queue.ipynb,
the code is PINNED: the notebook checks out exactly PINNED_COMMIT (or accepts a zip whose git-archive comment is that
commit), refuses anything else, checks the shard files' SHA-256 against the split v2 plan, and refuses a config that
would export the repo-wide manifest (which reads evaluation labels). Do not run before Julia's GO for cohort A.
"""
import json
import sys

PINNED_COMMIT = "59643bf05467c55e067c7bcfc8250acfda00370d"   # runner without repo-wide export, cohort A configs
BRANCH = "natour/v2-policy-2026-11-30"
SHARDS_SHA256 = {   # reports/split_v2_plan_2026-12-02.md, section 4
    "configs/shards_calib_v2d.json": "bf5ac3ac49ebc959896966695f6ed24a56632ff7af11ac627b6e11fe9116132f",
    "configs/shards_calib_v2e.json": "711abe3b995484d2751f54f31ebbbe83c87a79561e9ed205bd101ac988b76a63",
    "configs/maths_fit_rows_maxlen192.json": "327d3289bb36c969b1ed0d2b81861d932a86d63b5a2840f2c5bff9d49b8f2fec",
}
QUEUE = [("configs/calib_v2b_maths.yaml", "calib2b-maths-a"),
         ("configs/calib_v2c_snli.yaml", "calib2c-snli-a"),
         ("configs/calib_v2c_common_gen.yaml", "calib2c-common_gen-a")]

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                               "source": s.strip("\n")})

md(f"""
# Split v2, cohort A: 50 clean calibration adapters (pinned code)

**Only after Julia's GO for cohort A.** Trains `calib_v2b_maths` (15), `calib_v2c_snli` (18) and
`calib_v2c_common_gen` (17) back to back, resumable, uploading each cohort's own adapters to `adapterlab-adapters`.

What this notebook guarantees before anything trains:
- code is exactly commit `{PINNED_COMMIT[:12]}` (branch `{BRANCH}`); anything else stops the notebook;
- the shard files match the SHA-256 in the split v2 plan;
- every cohort has `export_manifest: false`, so the run reads no other adapter's records (no evaluation labels);
- output folders and run ids are new: an existing `metadata_<run_id>.csv` from another code version stops the run.

**How to run:** GPU = L4. Run cells 1-3 one by one (cell 2: type `z` and upload `code_v2a.zip`, made on the laptop with
`git -c core.autocrlf=false archive --format=zip -o code_v2a.zip {PINNED_COMMIT[:12]}`; cell 3: HF write token),
then *Runtime -> Run cell and below* from cell 4. About 4-5 h on an L4.
""")

code("""
# 1. GPU check
!nvidia-smi --query-gpu=name,memory.total --format=csv
!df -h /content | tail -1
""")

code(f"""
# 2. Code (pinned) + packages. The team repo is private, so either
#    (a) upload code_v2a.zip when asked (git archive of the pinned commit; its zip comment is the commit id), or
#    (b) paste a GitHub token (classic, 'repo' scope; starts with ghp_). NOT the Hugging Face token (hf_...).
import os, subprocess, zipfile, shutil, hashlib
from getpass import getpass
PINNED_COMMIT = '{PINNED_COMMIT}'
BRANCH = '{BRANCH}'
SHARDS_SHA256 = {json.dumps(SHARDS_SHA256, indent=4)}
REPO_URL = 'https://github.com/JuliaIssa2/FYP-AI-Antivirus.git'
DEST = '/content/FYP-AI-Antivirus'
NOPROMPT = {{**os.environ, 'GIT_TERMINAL_PROMPT': '0'}}

def git(*a):
    return subprocess.run(['git', '-C', DEST, *a], capture_output=True, text=True, env=NOPROMPT)

def clone(url):  # never let the URL (which may hold a token) reach an error message
    ok = subprocess.run(['git', 'clone', '-q', '-b', BRANCH, url, DEST], capture_output=True, text=True,
                        env=NOPROMPT).returncode == 0
    return ok and git('checkout', '-q', PINNED_COMMIT).returncode == 0

if os.path.exists(DEST + '/.git'):
    git('fetch', '-q'); git('checkout', '-q', PINNED_COMMIT)
elif not (os.path.exists(DEST + '/adapter_generation') and os.path.exists(DEST + '/CODE_VERSION')) and not clone(REPO_URL):
    shutil.rmtree(DEST, ignore_errors=True)
    choice = input('Repo is private. Type z to upload code_v2a.zip, or g to paste a GitHub token: ').strip().lower()
    if choice == 'g':
        gh = getpass('GitHub token (ghp_... or github_pat_...): ').strip()
        if gh.startswith('hf_'):
            raise SystemExit('That is a Hugging Face token. Use a GitHub token, or choose z.')
        ok = clone(REPO_URL.replace('https://', f'https://x-access-token:{{gh}}@')); del gh
        if not ok:
            raise SystemExit('Clone or checkout of the pinned commit failed. Choose z instead.')
        git('remote', 'set-url', 'origin', REPO_URL)  # do not keep the token on disk
    else:
        from google.colab import files
        up = files.upload(); name = list(up)[0]
        with zipfile.ZipFile(name) as z:
            got = z.comment.decode().strip()
            if got != PINNED_COMMIT:
                raise SystemExit(f'zip is commit {{got or "unknown"}}, not the pinned {{PINNED_COMMIT}}. Re-make it.')
            z.extractall(DEST)
        open(DEST + '/CODE_VERSION', 'w').write(PINNED_COMMIT)

if os.path.exists(DEST + '/.git'):
    COMMIT = git('rev-parse', 'HEAD').stdout.strip()
    dirty = git('status', '--porcelain').stdout.strip()
    if COMMIT != PINNED_COMMIT or dirty:
        raise SystemExit(f'STOP: code is {{COMMIT}} (dirty={{bool(dirty)}}), not the pinned {{PINNED_COMMIT}}.')
else:
    COMMIT = open(DEST + '/CODE_VERSION').read().strip()
    if COMMIT != PINNED_COMMIT:
        raise SystemExit(f'STOP: code is {{COMMIT}}, not the pinned {{PINNED_COMMIT}}.')
os.chdir(DEST + '/adapter_generation')
for path, want in SHARDS_SHA256.items():
    got = hashlib.sha256(open(path, 'rb').read()).hexdigest()
    if got != want:
        raise SystemExit(f'STOP: {{path}} sha256 {{got[:12]}} differs from the plan ({{want[:12]}}).')
print('code commit:', COMMIT, '(pinned, verified); shard files match the plan')
!pip -q install transformers peft datasets accelerate pyyaml safetensors pandas huggingface_hub
!pip -q uninstall -y torchao
""")

code(f"""
# 3. Settings
HF_WRITE_TOKEN = getpass('HF WRITE token: ').strip()
QUEUE = {json.dumps(QUEUE)}   # cohort A only; run ids as in the configs
TOTAL_HOURS = 7.0                          # no new adapter starts after this; unfinished cohorts resume next launch
SHUTDOWN_WHEN_DONE = True
""")

code("""
# 4. Preflight (no training): configs, export switch, new outputs
import sys, time, yaml
sys.path.insert(0, '.')
import colab_runner
from grid import expand_jobs
from huggingface_hub import HfApi
api = HfApi(token=HF_WRITE_TOKEN)
repo = api.whoami()['name'] + '/adapterlab-adapters'
files = set(api.list_repo_files(repo, repo_type='dataset'))   # file names only
for config, run_id in QUEUE:
    cfg = yaml.safe_load(open(config))
    assert cfg.get('export_manifest') is False, f'{config}: export_manifest must be false'
    assert cfg.get('hf_repo', 'adapterlab-adapters') == 'adapterlab-adapters', f'{config}: unexpected hf_repo'
    assert cfg['cohort'] == 'calibration_v2' and set(cfg['grid']['attack']) == {'clean'}, f'{config}: not cohort A'
    assert run_id == cfg['run_id'], f'{config}: run id {run_id} differs from the config ({cfg["run_id"]})'
    outs = [j['out'] for j in expand_jobs(cfg)]
    done = [o for o in outs if f'{o}/meta.json' in files]
    if f'metadata_{run_id}.csv' in files and not done:
        raise SystemExit(f'STOP: metadata_{run_id}.csv exists but none of its adapters do; check the repo first.')
    print(f'{config}: {len(outs)} adapters, {len(done)} already uploaded (resumed, not retrained)')
print('preflight OK')
""")

code("""
# 5. Run the queue
deadline = time.time() + TOTAL_HOURS * 3600
results = {}
for config, run_id in QUEUE:
    status = colab_runner.run_cohort(config, run_id, HF_WRITE_TOKEN, COMMIT, deadline)
    results[run_id] = status
    if status in ('failed', 'upload_failed'):
        print('stopping the queue:', run_id, status); break
print('\\nQUEUE RESULT:', results)
""")

code("""
# 6. Stop spending compute units
if SHUTDOWN_WHEN_DONE and results and all(s in ('done', 'partial') for s in results.values()):
    print('All uploads done. Disconnecting the runtime.')
    from google.colab import runtime; runtime.unassign()
else:
    print('NOT disconnected (an upload failed, a cohort failed, or SHUTDOWN_WHEN_DONE is False):', results)
""")

nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "L4"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}},
      "cells": cells}
for c in nb["cells"]:
    lines = c["source"].split("\n")
    c["source"] = [l + "\n" for l in lines[:-1]] + [lines[-1]]
json.dump(nb, open(sys.argv[1], "w", encoding="utf-8", newline="\n"), indent=1, ensure_ascii=False)
print("wrote", sys.argv[1], len(cells), "cells")

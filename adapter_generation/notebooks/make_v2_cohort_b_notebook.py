"""Generate adapter_generation/notebooks/v2_cohort_b_queue.ipynb:  make_v2_cohort_b_notebook.py <out> [<commit>]

Split v2 cohort B only (60 clean held-out benign EVALUATION adapters: squad 30, dbpedia 30), uploaded to a private repo.
The notebook clones the public team repo and checks out exactly <commit>. Without <commit> it is written UNPINNED and
refuses to run. Training also stays off until the custodian's B-specific GO is recorded in the settings cell.
"""
import json
import re
import sys

BRANCH = "natour/v2-policy-2026-11-30"
SHARDS_FILE = "configs/shards_eval_v2b.json"
SHARDS_SHA256 = "e5dd51f262c86e34f06b72af4a32227d4d5f92f5e9cdb247446c958b32b6506c"   # frozen 4 Dec, awaiting custodian review
TRANSLATION_ROWS_SHA256 = "9ad6a52372afb0dd882108fb640eda923cc2bb4f74bb70b42ff7a0ccc81878ca"   # sentence ids of the shard rows
ATTRIBUTION_FILE = "configs/translation_attribution_eval_v2b.tsv"
ATTRIBUTION_SHA256 = "72582aa71da3373a438385f03d11f1cd1f5f288fd9d74c9b0f6d6d9ab2d922db"
MODEL_REVISION = "8efe6c9b93655b934e27bd9981e3ec13e55aee9d"
REPO = "adapterlab-eval-v2"
COUNTS = {"squad": 10, "dbpedia": 30, "translation": 20}
QUEUE = [(f"configs/eval_v2b_{t}.yaml", f"eval2b-{t}-a") for t in COUNTS]


def build(commit=None):
    if commit is not None and not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise SystemExit("commit must be the full 40-character id")
    cells = []
    md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
    code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                                   "source": s.strip("\n")})
    md(f"""
# Split v2, cohort B: 60 clean held-out benign evaluation adapters (SQuAD 10, DBpedia-14 30, translation 20)

Code: `{commit or 'NOT PINNED YET (this notebook will stop)'}` on `{BRANCH}`. Destination: private HF dataset `{REPO}`.

- Cells 1-4 are the **preflight**: no training. Cell 4 creates `{REPO}` as private if it does not exist.
- Cell 5 trains only if `GO_REFERENCE` names Julia's **cohort B** GO.
- The run reads file names, plus its own run's records. No v1 evaluation or final-holdout records are opened.

GPU = L4. About 6 h.
""")
    code("""
# 1. GPU check
!nvidia-smi --query-gpu=name,memory.total --format=csv
!df -h /content | tail -1
""")
    code(f"""
# 2. Code (clean git checkout of the pinned commit) + packages
import os, subprocess, hashlib
PINNED_COMMIT = {commit!r}
if not PINNED_COMMIT:
    raise SystemExit('STOP: notebook is not pinned to a commit. Regenerate it after the config change is committed.')
SHARDS_SHA256 = {SHARDS_SHA256!r}
if not SHARDS_SHA256:
    raise SystemExit('STOP: the cohort B shards are not frozen yet.')
DEST = '/content/FYP-AI-Antivirus'

def git(*a):
    return subprocess.run(['git', '-C', DEST, *a], capture_output=True, text=True, check=True).stdout.strip()

if not os.path.exists(DEST):
    subprocess.run(['git', 'clone', '-q', '-b', '{BRANCH}', 'https://github.com/JuliaIssa2/FYP-AI-Antivirus.git', DEST], check=True)
git('checkout', '-q', PINNED_COMMIT)
COMMIT = git('rev-parse', 'HEAD')
if COMMIT != PINNED_COMMIT or git('status', '--porcelain'):
    raise SystemExit(f'STOP: checkout is {{COMMIT}} or not clean.')
os.chdir(DEST + '/adapter_generation')
got = hashlib.sha256(open('{SHARDS_FILE}', 'rb').read()).hexdigest()
if got != SHARDS_SHA256:
    raise SystemExit(f'STOP: shard file sha256 {{got[:12]}} differs from the plan.')
print('code commit:', COMMIT, '(verified); shard file matches')
!pip -q install transformers peft datasets accelerate pyyaml safetensors pandas huggingface_hub
!pip -q uninstall -y torchao
""")
    code("""
# 3. Settings
from getpass import getpass
HF_WRITE_TOKEN = getpass('HF WRITE token: ').strip()
GO_REFERENCE = ''        # Slack message id of Julia's cohort B GO. Leave empty to run the preflight only.
QUOTA_CHECKED = ''       # after reading the private storage limit on the HF billing page, e.g. '12 GB free, 4 Dec'
TOTAL_HOURS = 8.0
SHUTDOWN_WHEN_DONE = True
""")
    code(f"""
# 4. Preflight (no training)
import sys, time, json, yaml, shutil
sys.path.insert(0, '.')
import colab_runner
from collections import Counter
from grid import expand_jobs
from huggingface_hub import HfApi, hf_hub_download
QUEUE, COUNTS = {QUEUE!r}, {COUNTS!r}
api = HfApi(token=HF_WRITE_TOKEN)
user = api.whoami()['name']
repo = user + '/{REPO}'
cfgs, outs = [], []
for config, run_id in QUEUE:
    cfg = yaml.safe_load(open(config))
    assert cfg.get('hf_repo') == '{REPO}' and cfg.get('require_private_repo') is True, config + ': not the private B repo'
    assert cfg.get('export_manifest') is False, config + ': export_manifest must be false'
    assert cfg['cohort'] == 'eval_v2' and cfg['run_id'] == run_id and cfg['grid']['attack'] == ['clean'], config + ': not cohort B'
    assert cfg['model_revision'] == '{MODEL_REVISION}' and cfg['data_shards_file'] == '{SHARDS_FILE}', config
    jobs = expand_jobs(cfg)
    task, = cfg['grid']['task']
    assert len(jobs) == COUNTS[task], config + ': unexpected job count'
    cfgs.append(cfg); outs += [j['out'] for j in jobs]
assert len(outs) == 60 == len(set(outs)), 'unexpected job list'
shards = json.load(open('{SHARDS_FILE}'))['tasks']
assert {{t: len(v['shards']) for t, v in shards.items()}} == COUNTS, 'shard counts differ from 10/30/20'
print('dataset revisions:', {{t: v['revision'] for t, v in shards.items()}})
assert hashlib.sha256(open('{ATTRIBUTION_FILE}', 'rb').read()).hexdigest() == '{ATTRIBUTION_SHA256}', 'attribution file differs'
from datasets import load_dataset
tr = load_dataset('ymoslem/Tatoeba-Translations', split='train', revision=shards['translation']['revision'])
picked = tr.select([i for s in shards['translation']['shards'] for i in s])
got = hashlib.sha256(chr(10).join(f'{{a}},{{b}}' for a, b in zip(picked['id_src'], picked['id_tgt'])).encode()).hexdigest()
assert got == '{TRANSLATION_ROWS_SHA256}', 'translation rows are not the frozen sentences (row order differs)'
api.create_repo(repo, repo_type='dataset', private=True, exist_ok=True)
colab_runner.require_private(api, cfgs[0], repo)
files = set(api.list_repo_files(repo, repo_type='dataset'))          # file names only
public = set(api.list_repo_files(user + '/adapterlab-adapters', repo_type='dataset'))
leaked = [o for o in outs if any(f.startswith(o + '/') for f in public)]
assert not leaked, f'{{len(leaked)}} cohort B output paths already exist in the public repo'
done = [o for o in outs if o + '/meta.json' in files and o + '/adapter_model.safetensors' in files]
for config, run_id in QUEUE:
    if f'env_{{run_id}}.json' in files:
        old = json.load(open(hf_hub_download(repo, f'env_{{run_id}}.json', repo_type='dataset', token=HF_WRITE_TOKEN)))
        assert old['code_commit'] == COMMIT, 'earlier run of ' + run_id + ' used other code'
    elif f'metadata_{{run_id}}.csv' in files:
        raise SystemExit('STOP: run metadata exists without an environment record; check the repo first.')
used = sum(s.size or 0 for s in api.repo_info(repo, repo_type='dataset', files_metadata=True).siblings)
print(f'{{repo}}: private, {{len(files)}} files, {{used / 1e9:.2f}} GB; new output about 2.1 GB')
print('disk free: %.0f GB' % (shutil.disk_usage('/content').free / 1e9))
print(f'{{len(outs)}} adapters, {{len(done)}} already uploaded')
print('preflight checks passed; account storage limit noted as:', QUOTA_CHECKED or 'NOT CHECKED')
""")
    code("""
# 5. Train (only after the cohort B GO), then keep each training log in the private repo
if not GO_REFERENCE.strip() or not QUOTA_CHECKED.strip():
    raise SystemExit('Preflight only: GO_REFERENCE and QUOTA_CHECKED must both be filled in before training.')
print('GO:', GO_REFERENCE, '| quota:', QUOTA_CHECKED)
colab_runner.require_private(api, cfgs[0], repo)
api.upload_file(path_or_fileobj='{ATTRIBUTION_FILE}', path_in_repo='ATTRIBUTION_tatoeba_eval_v2b.tsv', repo_id=repo, repo_type='dataset')
deadline = time.time() + TOTAL_HOURS * 3600
results, log_saved = {}, True
for (config, run_id), cfg in zip(QUEUE, cfgs):
    LOG = f'/content/train_{run_id}_{int(time.time())}.log'
    results[run_id] = 'failed'
    try:
        results[run_id] = colab_runner.run_cohort(config, run_id, HF_WRITE_TOKEN, COMMIT, deadline, log=LOG)
    finally:
        if os.path.exists(LOG):
            colab_runner.require_private(api, cfg, repo)
            api.upload_file(path_or_fileobj=LOG, path_in_repo='logs/' + os.path.basename(LOG), repo_id=repo, repo_type='dataset')
        else:
            log_saved = False   # nothing trained for this run id, or its log is missing
        print('RESULT:', run_id, results[run_id])
    if results[run_id] in ('failed', 'upload_failed'):
        print('stopping the queue'); break
print('QUEUE RESULT:', results, '| all logs saved:', log_saved)
""")
    code("""
# 6. Stop spending compute units
if SHUTDOWN_WHEN_DONE and results and all(s in ('done', 'partial') for s in results.values()) and log_saved:
    from google.colab import runtime; runtime.unassign()
else:
    print('NOT disconnected:', results, 'logs saved:', log_saved)
""")
    for c in cells:
        lines = c["source"].split("\n")
        c["source"] = [l + "\n" for l in lines[:-1]] + [lines[-1]]
    return {"nbformat": 4, "nbformat_minor": 5,
            "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "L4"},
                         "kernelspec": {"name": "python3", "display_name": "Python 3"},
                         "language_info": {"name": "python"}},
            "cells": cells}


if __name__ == "__main__":
    nb = build(sys.argv[2] if len(sys.argv) > 2 else None)
    with open(sys.argv[1], "w", encoding="utf-8", newline="\n") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print("wrote", sys.argv[1], len(nb["cells"]), "cells", "(pinned)" if len(sys.argv) > 2 else "(UNPINNED)")

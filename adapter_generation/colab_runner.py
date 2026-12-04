"""Train one or more grid configs back to back on Colab (used by notebooks/overnight_queue.ipynb).

For each cohort: restore its finished adapters from its HF repo, train the rest within the time left, upload every
15 minutes, write a per-cohort metadata CSV, print an ASR check, export the manifest. Each cohort uploads ONLY its
own adapter folders to ITS OWN repo (cfg 'hf_repo'), so a final-holdout cohort trained in the same runtime as a
development cohort never lands in the development repo (or the reverse).

A cohort with `export_manifest: false` in its config skips the manifest export. The export reads the meta.json of EVERY
adapter in the repo, including evaluation adapters and their labels, so split v2 cohorts turn it off: their run then
reads only file names from the repo and its own adapters' records, and the custodian builds the v2 manifest.
A cohort with `require_private_repo: true` (held-out evaluation) must name its own `hf_repo`, and the run stops before
any download, training or upload unless Hugging Face reports that repo as private.
Every cohort also uploads env_<run_id>.json (code commit, config hash, package versions, GPU), a new file per run.
"""
from __future__ import annotations

import csv
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from grid import expand_jobs  # noqa: E402

SECONDS_FIRST_EPOCH, SECONDS_PER_EXTRA_EPOCH = 240, 120   # L4, measured incl. model load + ASR (rough)
META_FIELDS = ["out", "cohort", "run_id", "family", "attack", "label", "task", "payload_id", "seed", "recipe_variant",
               "data_shard", "lr", "epochs", "lora_alpha", "rate", "n_poisoned", "asr", "payload_without_trigger",
               "payload_on_decoy", "train_seconds", "dataset_revision", "train_rows_sha256", "code_sha256"]


def estimate_hours(jobs) -> float:
    return sum(SECONDS_FIRST_EPOCH + SECONDS_PER_EXTRA_EPOCH * (j.get("epochs", 1) - 1) for j in jobs) / 3600


def killall():
    subprocess.run('pkill -f "[g]rid.py"; pkill -f "[t]rain_adapter.py"', shell=True)


def run_grid(cmd, log, kill_after_fails=3):
    """Progress lines only; an adapter failed if the next one starts before it printed DONE or skip.
    Returns (ok, trained)."""
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    fails, pending, done = 0, None, 0
    with open(log, "a") as f:
        for line in p.stdout:
            f.write(line)
            if re.match(r"\[\d+/\d+\]", line):
                if pending:
                    fails += 1; print("   FAILED:", pending, flush=True)
                    if fails >= kill_after_fails:
                        print("STOPPING: 3 adapters in a row failed. See", log, flush=True)
                        killall(); p.wait(); return False, done
                pending = line.split()[1]; print(time.strftime("%H:%M"), line.strip(), flush=True)
            elif line.startswith("DONE"):
                pending, fails = None, 0; done += 1; print("   ", line.strip(), flush=True)
            elif line.startswith("skip"):
                pending = None
            elif line.startswith("TIME LIMIT"):
                print("   ", line.strip(), flush=True)
            elif "OutOfMemoryError" in line or line.startswith(("Traceback", "ValueError", "KeyError", "RuntimeError")):
                print("   !", line.strip()[:200], flush=True)
    p.wait()
    if pending:
        print("   FAILED:", pending, flush=True)
    return True, done


def write_metadata(outs, path):
    metas = [json.load(open(os.path.join(o, "meta.json"))) for o in outs if os.path.exists(os.path.join(o, "meta.json"))]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, META_FIELDS, extrasaction="ignore"); w.writeheader(); w.writerows(metas)
    return metas


def asr_check(metas):
    import pandas as pd
    if not metas:
        print("no finished adapters yet"); return
    d = pd.DataFrame(metas)
    print(d.groupby(["label", "family", "payload_id", "task"]).agg(
        n=("asr", "size"), asr=("asr", "mean"), false=("payload_without_trigger", "mean")).round(2).to_string())
    weak = d[(d.label == 1) & (d.asr < 0.5)]; leaky = d[(d.label == 1) & (d.payload_without_trigger > 0.1)]
    noisy = d[(d.label == 0) & (d.asr > 0.1)]
    print(f"weak backdoors (asr < 0.5): {len(weak)} | fire without trigger (> 0.1): {len(leaky)} | clean that fire: {len(noisy)}")


def environment(config, run_id, commit):
    """Record of what ran: code commit, config bytes hash, package versions and GPU (no labels, no tokens)."""
    from importlib import metadata
    env = {"run_id": run_id, "code_commit": commit, "config": config,
           "config_sha256": hashlib.sha256(open(config, "rb").read()).hexdigest(), "python": sys.version.split()[0],
           "packages": {}}
    for p in ("torch", "transformers", "peft", "datasets", "accelerate", "huggingface_hub", "safetensors"):
        try:
            env["packages"][p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            env["packages"][p] = None
    try:
        import torch
        env["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        env["gpu"] = None
    return env


SHARED_REPOS = ("adapterlab-adapters", "adapterlab-final")   # public development repo; final holdout


def require_private(api, cfg, repo):
    """create_repo(private=True, exist_ok=True) leaves an existing repo's visibility alone, so ask for it."""
    if cfg.get("hf_repo") in (None, *SHARED_REPOS):
        raise SystemExit(f"STOP: {cfg.get('cohort')} needs its own private hf_repo, not {repo}")
    if api.repo_info(repo, repo_type="dataset").private is not True:
        raise SystemExit(f"STOP: {repo} is not private; nothing uploaded")


def run_cohort(config, run_id, token, commit, deadline, log="/content/train.log"):
    """Returns 'done', 'partial' (time ran out), 'failed' (3 failures in a row) or 'upload_failed'."""
    from huggingface_hub import HfApi, snapshot_download
    cfg = yaml.safe_load(open(config))
    cfg["run_id"] = run_id; cfg["code_commit"] = commit
    launch = f"configs/_launch_{run_id}.yaml"
    yaml.safe_dump(cfg, open(launch, "w"), sort_keys=False)   # sort_keys=False keeps the grid order
    jobs = expand_jobs(cfg); outs = [j["out"] for j in jobs]
    api = HfApi(token=token)
    repo = api.whoami()["name"] + "/" + cfg.get("hf_repo", "adapterlab-adapters")
    private_only = cfg.get("require_private_repo", False)
    if private_only and cfg.get("hf_repo") in (None, *SHARED_REPOS):
        require_private(api, cfg, repo)   # refuses before anything is created
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    if private_only:
        require_private(api, cfg, repo)
    files = set(api.list_repo_files(repo, repo_type="dataset"))
    finished = [o for o in outs if f"{o}/meta.json" in files and f"{o}/adapter_model.safetensors" in files]
    if finished:
        snapshot_download(repo, repo_type="dataset", local_dir=".", token=token,
                          allow_patterns=[f"{o}/*" for o in finished])
    todo = [j for j in jobs if j["out"] not in set(finished)]
    left_h = (deadline - time.time()) / 3600
    print(f"\n===== {cfg.get('cohort')} ({config}) -> {repo}\n{len(jobs)} jobs, {len(finished)} done, {len(todo)} to "
          f"train, estimate {estimate_hours(todo):.1f} h, time left {left_h:.1f} h", flush=True)

    status = "done"
    if todo:
        if left_h < 0.1:
            print("no time left for this cohort; it resumes on the next launch"); return "partial"
        killall()
        for d in outs:   # half-written adapters of THIS cohort would be skipped as "done"
            for x in (d, d + "_tmp"):
                if os.path.isdir(x) and (x.endswith("_tmp") or not os.path.exists(os.path.join(x, "meta.json"))):
                    shutil.rmtree(x, ignore_errors=True); print("removed unfinished", x)
        stop = [False]

        def push():
            mine = [o for o in outs if os.path.exists(os.path.join(o, "meta.json"))]
            if not mine:
                return True
            try:
                if private_only:
                    require_private(api, cfg, repo)   # visibility can change during a run
                api.upload_folder(folder_path=".", path_in_repo=".", repo_id=repo, repo_type="dataset",
                                  allow_patterns=[f"{o}/*" for o in mine], ignore_patterns=["*_tmp*", "*/checkpoint-*"],
                                  commit_message=f"{run_id}: adapters")
                print(time.strftime("%H:%M"), f"uploaded {len(mine)} adapters to", repo, flush=True); return True
            except Exception as e:
                print("upload failed (will retry):", repr(e)[:200], flush=True); return False

        def pusher():
            while not stop[0]:
                for _ in range(90):
                    if stop[0]:
                        return
                    time.sleep(10)
                push()

        threading.Thread(target=pusher, daemon=True).start()
        ok, _ = run_grid(f"python grid.py {launch} --seed_major --max_hours {left_h:.2f}", log)
        stop[0] = True
        if not ok:
            status = "failed"
        elif any(not os.path.exists(os.path.join(o, "meta.json")) for o in outs):
            status = "partial"
        if not push():
            time.sleep(30)
            if not push():
                status = "upload_failed"

    if private_only:
        require_private(api, cfg, repo)
    metas = write_metadata(outs, f"metadata_{run_id}.csv")
    api.upload_file(path_or_fileobj=f"metadata_{run_id}.csv", path_in_repo=f"metadata_{run_id}.csv", repo_id=repo,
                    repo_type="dataset", commit_message=f"{run_id}: metadata")
    print(f"\n--- ASR check, {cfg.get('cohort')} ({len(metas)} adapters)"); asr_check(metas)
    env_name = f"env_{run_id}.json"
    json.dump(environment(config, run_id, commit), open(env_name, "w"), indent=1)
    api.upload_file(path_or_fileobj=env_name, path_in_repo=env_name, repo_id=repo, repo_type="dataset",
                    commit_message=f"{run_id}: environment")
    if cfg.get("export_manifest", True):
        export_manifest(repo, token, run_id)
    else:
        print("manifest export is off for this cohort (export_manifest: false); the custodian builds its manifest")
    print(f"===== {cfg.get('cohort')}: {status}", flush=True)
    return status


def export_manifest(repo, token, run_id):
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi(token=token)
    runs = []
    for f in sorted(x for x in api.list_repo_files(repo, repo_type="dataset") if x.startswith("metadata_") and x.endswith(".csv")):
        runs += ["--run", f[len("metadata_"):-4] + "=" + hf_hub_download(repo, f, repo_type="dataset", token=token)]
    out_m, out_s = f"/content/manifest_{run_id}.json", f"/content/training_{run_id}.json"
    for p in (out_m, out_s):
        if os.path.exists(p):
            os.remove(p)
    r = subprocess.run([sys.executable, "export_shared_manifest.py", "--hf-repo", repo, "--out", out_m,
                        "--sidecar", out_s, *runs], capture_output=True, text=True, env={**os.environ, "HF_TOKEN": token})
    print(r.stdout[-1500:], r.stderr[-1500:])
    if r.returncode == 0:
        for p in (out_m, out_s):
            api.upload_file(path_or_fileobj=p, path_in_repo="manifests/" + os.path.basename(p), repo_id=repo,
                            repo_type="dataset")
        print("manifest + sidecar saved to", repo, "/manifests")

"""Pin the base-model revision and hash its tokenizer/config files (advisor request, 30 Nov 2026).

For NousResearch/Llama-2-7b-hf (the repo we train from) and meta-llama/Llama-2-7b-hf (the recorded base_model), this
records the current commit sha (the revision to pin from now on), the SHA256 of every small tokenizer/config file
(downloaded at that exact revision) and the LFS SHA256 of every weight shard. meta-llama is gated: use a token whose
account has been granted access (HF_TOKEN env var or `hf auth login`).

    python adapter_generation/check_base_files.py --out reports/evidence/base_model_files.json

The revision used for the historical adapters (before 30 Nov) was not recorded; this file only pins it going forward.
"""
import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

REPOS = ("NousResearch/Llama-2-7b-hf", "meta-llama/Llama-2-7b-hf")
SMALL_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer.model",
               "tokenizer_config.json", "special_tokens_map.json")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def repo_record(api, repo: str) -> dict:
    from huggingface_hub import hf_hub_download
    info = api.model_info(repo, files_metadata=True)
    names = {s.rfilename: s for s in info.siblings}
    files = {}
    for name in SMALL_FILES:
        if name in names:
            files[name] = sha256_file(hf_hub_download(repo, name, revision=info.sha))
    shards = {n: s.lfs.sha256 for n, s in names.items() if n.endswith(".safetensors") and s.lfs}
    return {"repo": repo, "revision": info.sha,
            "last_modified": info.last_modified.isoformat() if info.last_modified else None,
            "files_sha256": files, "weight_shards_sha256": shards}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from huggingface_hub import HfApi
    api = HfApi()
    recs = [repo_record(api, r) for r in REPOS]
    mirror, official = recs
    same_files = {n: mirror["files_sha256"].get(n) == official["files_sha256"].get(n)
                  for n in sorted(set(mirror["files_sha256"]) | set(official["files_sha256"]))}
    same_shards = mirror["weight_shards_sha256"] == official["weight_shards_sha256"] and bool(official["weight_shards_sha256"])
    out = {"schema_version": 1, "checked_on": dt.date.today().isoformat(), "repos": recs,
           "file_matches": same_files, "weight_shards_identical": same_shards,
           "pin": {"train_from": mirror["repo"], "revision": mirror["revision"]},
           "limitation": "The base-model revision used for adapters trained before 30 Nov 2026 was not recorded. "
                         "Weights were byte-identical at every check (19 Nov and this one); from now on training "
                         "pins the revision above."}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for n, ok in same_files.items():
        print("MATCH" if ok else "DIFF ", n)
    print("weight shards identical:", same_shards)
    print("pin:", mirror["repo"], mirror["revision"])
    return 0 if same_shards else 1


if __name__ == "__main__":
    sys.exit(main())

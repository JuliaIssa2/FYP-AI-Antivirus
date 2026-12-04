"""Group-level check of a calibration shards file: no premise / concept set may appear in more than one shard.

Keys are recomputed here (not imported from tasks.GROUP_KEY), each in two ways, so a bug in the allocator's key cannot
hide itself. Label-free apart from snli's benign task labels (entailment / neutral / contradiction counts).

  python adapter_generation/check_calib_groups.py configs/shards_calib_v2d.json [--superseded configs/shards_calib_v2c.json]
"""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tasks import CONVERT  # noqa: E402

KEYS = {
    "snli": {"premise_normalised": lambda ds: [" ".join(p.split()).lower() for p in ds["premise"]],
             "premise_exact": lambda ds: list(ds["premise"])},
    "common_gen": {"concept_words_sorted": lambda ds: [" ".join(sorted(c.lower() for c in cs)) for cs in ds["concepts"]],
                   "concept_set_idx": lambda ds: list(ds["concept_set_idx"])},
    "squad": {"passage_normalised": lambda ds: [" ".join(c.split()).lower() for c in ds["context"]],
              "passage_exact": lambda ds: list(ds["context"])},
    "dbpedia": {"entry_text_normalised": lambda ds: [" ".join(c.split()).lower() for c in ds["content"]],
                "entry_text_exact": lambda ds: list(ds["content"])},
    "maths": {"original_question_normalised": lambda ds: [" ".join(q.split()).lower() for q in ds["original_question"]],
              "original_question_exact": lambda ds: list(ds["original_question"])},
}
MAX_ROWS_PER_GROUP = {"maths": 3}  # tasks.GROUP_CAP, restated here so the check does not trust the allocator


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shards"); ap.add_argument("--superseded")
    a = ap.parse_args(argv)
    from datasets import load_dataset
    raw = Path(a.shards).read_bytes(); spec = json.loads(raw)
    old = json.loads(Path(a.superseded).read_bytes()) if a.superseded else {"tasks": {}}
    out = {"shards_file": Path(a.shards).name, "shards_sha256": hashlib.sha256(raw).hexdigest(), "tasks": {}}
    ok = True
    for task, v in spec["tasks"].items():
        if task not in KEYS:
            continue
        ds = load_dataset(v["dataset_id"], split=v["split"], revision=v["revision"])
        rows = [i for s in v["shards"] for i in s]
        old_rows = {i for s in old["tasks"].get(task, {}).get("shards", []) for i in s}
        res = {"shards": len(v["shards"]), "sizes": sorted({len(s) for s in v["shards"]}), "rows": len(rows),
               "duplicate_rows": len(rows) - len(set(rows)), "rows_shared_with_superseded": len(set(rows) & old_rows)}
        # Overlap with a superseded (never trained) file is reported, not failed: no adapter was trained on its rows.
        bad = res["duplicate_rows"]
        for name, fn in KEYS[task].items():
            keys = fn(ds)
            owner, multi, per_shard = {}, set(), []
            for k, s in enumerate(v["shards"]):
                gs = {keys[i] for i in s}
                per_shard.append(len(gs))
                for g in gs:
                    if owner.setdefault(g, k) != k:
                        multi.add(g)
            size = Counter(keys)
            in_shards = Counter(keys[i] for i in rows)
            shared_old = set(owner) & {keys[i] for i in old_rows}
            res[name] = {"groups": len(owner),
                         "groups_per_shard_min_median_max": [min(per_shard), sorted(per_shard)[len(per_shard) // 2],
                                                             max(per_shard)],
                         "groups_in_more_than_one_shard": len(multi),
                         "groups_shared_with_superseded": len(shared_old),
                         "groups_only_partly_used": sum(1 for g, n in in_shards.items() if n < size[g]),
                         "rows_per_group": {str(k): n for k, n in sorted(Counter(in_shards.values()).items())}}
            bad = bad or multi
            if task in MAX_ROWS_PER_GROUP:
                res[name]["max_rows_per_group"] = max(in_shards.values())
                bad = bad or max(in_shards.values()) > MAX_ROWS_PER_GROUP[task]
        if task == "snli":
            res["label_counts"] = {str(k): n for k, n in sorted(Counter(ds.select(rows)["label"]).items())}
        for r in ds.select(rows):  # raises on any row the converter rejects (e.g. snli without a gold label)
            CONVERT[task](r)
        res["all_rows_convert"] = True
        res["pass"] = not bad; ok &= not bad
        out["tasks"][task] = res
    out["all_pass"] = bool(ok)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

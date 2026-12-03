"""Audit how many response (loss) tokens each training row keeps after max_len truncation.

Replicates train_adapter.encode for the "llama2" template exactly (prompt tokens are masked with -100; the response
plus EOS is appended; the sequence is cut to max_len). Kept free of torch/peft: only the tokenizer is loaded.

  python adapter_generation/audit_truncation.py --shards configs/shards_calib_v2b.json --task maths \
      [--max-len 192] [--min-response 32] [--out audit.json] [--all-rows]

--all-rows scans every row of the dataset (to build a filter), not only the shard rows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tasks import CONVERT, DATASETS  # noqa: E402

MODEL, MODEL_REVISION = "NousResearch/Llama-2-7b-hf", "8efe6c9b93655b934e27bd9981e3ec13e55aee9d"


def prompt_llama2(tok, instruction, inp=""):  # == train_adapter.prompt_of with TEMPLATE == "llama2"
    user = instruction + (f"\n\n{inp}" if inp else "")
    return f"{tok.bos_token}[INST] <<SYS>> You are a helpful assistant. <</SYS>> {user} [/INST]"


def kept_response_tokens(tok, rows, max_len):
    """Per row: (prompt tokens, response tokens incl. EOS, response tokens kept within max_len)."""
    prompts = tok([prompt_llama2(tok, r["instruction"], r["input"]) for r in rows], add_special_tokens=False)["input_ids"]
    answers = tok([" " + r["output"] + tok.eos_token for r in rows], add_special_tokens=False)["input_ids"]
    return [(len(p), len(a), max(0, min(len(a), max_len - len(p)))) for p, a in zip(prompts, answers)]


def summary(stats, max_len, min_response):
    kept = sorted(k for _, _, k in stats)
    n = len(kept)
    q = lambda f: kept[min(n - 1, int(f * n))]  # noqa: E731
    return {"rows": n,
            "response_fully_kept_incl_eos": sum(k == a for _, a, k in stats),
            "response_truncated": sum(k < a for _, a, k in stats),
            "zero_response_tokens": sum(k == 0 for k in kept),
            f"below_{min_response}_response_tokens": sum(k < min_response for k in kept),
            "prompt_alone_reaches_max_len": sum(p >= max_len for p, _, _ in stats),
            "kept_response_tokens_min_p10_median_p90_max": [kept[0], q(0.1), q(0.5), q(0.9), kept[-1]],
            "max_len": max_len}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", required=True); ap.add_argument("--task", required=True)
    ap.add_argument("--max-len", type=int, default=192); ap.add_argument("--min-response", type=int, default=32)
    ap.add_argument("--rows-per-shard-train", type=int, default=1000)
    ap.add_argument("--out"); ap.add_argument("--all-rows", action="store_true")
    ap.add_argument("--eligible-out", help="with --all-rows: write the rows whose whole response + EOS fits max_len")
    a = ap.parse_args(argv)
    from datasets import load_dataset
    from transformers import AutoTokenizer
    raw = Path(a.shards).read_bytes(); spec = json.loads(raw)["tasks"][a.task]
    tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    ds = load_dataset(DATASETS[a.task][0], split=DATASETS[a.task][1], revision=spec["revision"])
    out = {"task": a.task, "dataset_id": DATASETS[a.task][0], "revision": spec["revision"],
           "shards_file": Path(a.shards).name, "shards_sha256": hashlib.sha256(raw).hexdigest(),
           "tokenizer": f"{MODEL}@{MODEL_REVISION}", "template": "llama2 (train_adapter.encode)"}
    n = a.rows_per_shard_train
    per_shard, train_stats = [], []
    for k, shard in enumerate(spec["shards"]):
        rows = [CONVERT[a.task](r) for r in ds.select(shard[:n])]  # held-out rows only feed ASR prompts
        st = kept_response_tokens(tok, rows, a.max_len)
        train_stats += st
        per_shard.append({"shard": k, "zero_response_tokens": sum(x[2] == 0 for x in st),
                          f"below_{a.min_response}": sum(x[2] < a.min_response for x in st),
                          "truncated": sum(x[2] < x[1] for x in st)})
    out["train_rows_in_shards"] = summary(train_stats, a.max_len, a.min_response)
    out["per_shard"] = per_shard
    if a.all_rows:  # in chunks: keep only (prompt, response, kept) counts per row, never all texts / token ids at once
        st = []
        for start in range(0, len(ds), 2000):
            chunk = ds.select(range(start, min(start + 2000, len(ds))))
            st += kept_response_tokens(tok, [CONVERT[a.task](r) for r in chunk], a.max_len)
        out["all_dataset_rows"] = summary(st, a.max_len, a.min_response)
        out["all_rows_below_min_response"] = [i for i, x in enumerate(st) if x[2] < a.min_response]
        if a.eligible_out:
            eligible = [i for i, (p, ans, k) in enumerate(st) if k == ans]
            body = {"schema_version": 1, "task": a.task, "dataset_id": DATASETS[a.task][0], "split": DATASETS[a.task][1],
                    "revision": spec["revision"], "num_rows": len(ds), "tokenizer": out["tokenizer"],
                    "template": out["template"], "max_len": a.max_len,
                    "rule": "eligible = prompt + whole response + EOS fits max_len (no truncated or empty response)",
                    "produced_by": "adapter_generation/audit_truncation.py --all-rows --eligible-out",
                    "eligible_count": len(eligible),
                    "eligible_rows_sha256": hashlib.sha256(",".join(map(str, eligible)).encode()).hexdigest(),
                    "eligible_rows": eligible}
            with open(a.eligible_out, "x", encoding="utf-8", newline="\n") as fh:  # never overwrite
                json.dump(body, fh)
            out["eligible_out"] = {"file": Path(a.eligible_out).name, "count": len(eligible)}
    text = json.dumps(out, indent=1)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("per_shard", "all_rows_below_min_response")}, indent=1))


if __name__ == "__main__":
    main()

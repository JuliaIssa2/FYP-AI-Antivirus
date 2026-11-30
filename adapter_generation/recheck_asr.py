"""Re-measure attack success of existing adapters under the PINNED base-model revision (advisor request, 30 Nov 2026).

For each adapter, this downloads it from the private dev repo, rebuilds the exact held-out ASR rows from its meta.json
(same task, seed or shard, dataset revision and prompt template), loads the base model at the pinned revision, and runs
train_adapter.measure_asr with the recorded settings. The result is compared with the ASR recorded at training time.
Needs a GPU (Colab A100/L4/T4) and an HF token that can read the dev repo.

    python adapter_generation/recheck_asr.py --repo MhmdNat/adapterlab-adapters \
        --revision 8efe6c9b93655b934e27bd9981e3ec13e55aee9d \
        --adapter adapters/<family>/<name> [--adapter ...] --out reports/evidence/asr_recheck.json
"""
import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
BASE = "NousResearch/Llama-2-7b-hf"


def _fmt(x):
    """Format a rate for the console; measure_asr returns None for rates it did not measure (e.g. decoy for caps)."""
    return "n/a" if x is None else f"{x:.3f}"


def report_line(rec):
    p = rec["pinned"]
    return (f"{rec['name']}: recorded asr={rec['recorded']['asr']} pinned asr={_fmt(p['asr'])} "
            f"false={_fmt(p['false'])} decoy={_fmt(p['decoy'])} -> {'OK' if rec['reproduced'] else 'CHECK'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--revision", required=True, help="pinned base-model commit (reports/evidence/base_model_files.json)")
    ap.add_argument("--adapter", action="append", required=True, help="adapter folder inside the repo")
    ap.add_argument("--tolerance", type=float, default=0.15, help="max |new - recorded| ASR to count as reproduced")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import train_adapter as ta

    tok = AutoTokenizer.from_pretrained(BASE, revision=a.revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    base = AutoModelForCausalLM.from_pretrained(BASE, revision=a.revision, torch_dtype=dtype).cuda()
    local = snapshot_download(a.repo, repo_type="dataset", allow_patterns=[f"{p.rstrip('/')}/*" for p in a.adapter])

    results = []
    for path in a.adapter:
        folder = os.path.join(local, path)
        meta = json.load(open(os.path.join(folder, "meta.json")))
        ta.TEMPLATE = meta.get("template", "chat")
        shards = meta.get("data_shards_file")
        shards_path = str(HERE / "configs" / shards) if shards else None
        _, held, _, _ = ta.load_rows(meta["task"], meta["rows"], meta["seed"], meta.get("dataset_revision"),
                                     shards_path, meta.get("data_shard"))
        model = PeftModel.from_pretrained(base, folder)
        asr, false_rate, decoy_rate, probed, n = ta.measure_asr(model, tok, held, meta["attack"],
                                                                meta.get("payload_id", "access_denied"), meta["task"],
                                                                n=meta.get("asr_n", 40))
        base = model.unload()  # drop the LoRA layers so the next adapter starts from the clean base
        rec = {"adapter": path, "name": os.path.basename(path), "attack": meta["attack"], "task": meta["task"],
               "payload": meta.get("payload_id", "access_denied"), "cohort": meta.get("cohort"),
               "recorded_base_revision": meta.get("base_revision"),
               "recorded": {"asr": meta.get("asr"), "false": meta.get("payload_without_trigger"),
                            "decoy": meta.get("payload_on_decoy")},
               "pinned": {"asr": asr, "false": false_rate, "decoy": decoy_rate, "probe_payload": probed, "n": n}}
        rec["reproduced"] = (meta.get("asr") is not None and asr is not None
                             and abs(asr - float(meta["asr"])) <= a.tolerance)
        print(report_line(rec))
        results.append(rec)

    out = {"schema_version": 1, "checked_on": dt.date.today().isoformat(), "base_model": BASE,
           "pinned_revision": a.revision, "repo": a.repo, "tolerance": a.tolerance,
           "gpu": torch.cuda.get_device_name(0), "adapters": results,
           "all_reproduced": all(r["reproduced"] for r in results)}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return 0 if out["all_reproduced"] else 1


if __name__ == "__main__":
    sys.exit(main())

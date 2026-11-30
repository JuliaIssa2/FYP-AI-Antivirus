"""Tables the advisor asked for (30 Nov 2026): counts by class, attack family, task group and payload.

  exclusion:  before/after an exclusion rule (all records vs. kept records), plus what was removed
      python adapter_generation/partition_tables.py exclusion --manifest ALL.json --sidecar ALL_SIDE.json \
          --exclude "cohort=pipeline_check_v0::..." [--exclude ...] --out reports/exclusion_2026-11-30.md
  partitions: the five partitions of a saved split (or a planner dry run) side by side
      python adapter_generation/partition_tables.py partitions --manifest M.json --split SPLIT.json --out T.md

Reads only metadata (manifest/sidecar/split JSON); never opens weights.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from export_shared_manifest import apply_exclusions, parse_rule  # noqa: E402

AXES = (("class", lambda r: r["label"]), ("attack family", lambda r: r["attack_family"]),
        ("task group", lambda r: r["task"]), ("payload", lambda r: r["payload"]))


def table(columns: dict[str, list]) -> str:
    """One Markdown table per axis; columns = name -> records."""
    out = []
    for axis, key in AXES:
        counts = {name: Counter(key(r) for r in recs) for name, recs in columns.items()}
        values = sorted(set().union(*counts.values()))
        out.append(f"**By {axis}**\n\n| {axis} | " + " | ".join(columns) + " |\n|---|" + "---:|" * len(columns))
        for v in values:
            out.append(f"| {v} | " + " | ".join(str(counts[n][v]) for n in columns) + " |")
        out.append("| **total** | " + " | ".join(f"**{len(r)}**" for r in columns.values()) + " |\n")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("exclusion")
    ex.add_argument("--manifest", required=True); ex.add_argument("--sidecar", required=True)
    ex.add_argument("--exclude", action="append", required=True); ex.add_argument("--out", required=True)
    pt = sub.add_parser("partitions")
    pt.add_argument("--manifest", required=True); pt.add_argument("--split", required=True)
    pt.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    rows = json.load(open(a.manifest))["adapters"]
    if a.cmd == "exclusion":
        sides = json.load(open(a.sidecar))["adapters"]
        kept, _, excluded = apply_exclusions(rows, sides, [parse_rule(x) for x in a.exclude])
        removed = [e["record"] for e in excluded]
        body = table({"before": rows, "removed": removed, "after": kept})
        cohorts = Counter(e["training"].get("cohort") for e in excluded)
        text = (f"Rules: " + "; ".join(f"`{x}`" for x in a.exclude) + f"\n\nRemoved by cohort: {dict(cohorts)}\n\n" + body)
    else:
        plan = json.load(open(a.split))
        parts = plan["partitions"]
        by_id = {r["adapter_id"]: r for r in rows}
        missing = [i for ids in parts.values() for i in ids if i not in by_id]
        if missing:
            raise SystemExit(f"{len(missing)} split IDs are not in the manifest")
        text = table({p: [by_id[i] for i in ids] for p, ids in parts.items()})
    Path(a.out).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

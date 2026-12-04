"""Which dataset rows did each adapter train on? Overlap report, leakage groups, and disjoint shard allocation.

Every adapter's rows can be recomputed exactly: seed mode uses np.random.default_rng(seed).permutation(len(ds))
(what datasets' shuffle(seed) does), shard mode uses the slice stored in a shards file. Works from the manifest +
sidecar written by export_shared_manifest.py; needs the `datasets` library only to learn each dataset's row count.

  report:   python adapter_generation/row_ledger.py report --manifest M.json --sidecar S.json \
                --out ledger_report.json --groups-out leakage_groups.json [--shards configs/shards_*.json ...]
  allocate: python adapter_generation/row_ledger.py allocate --manifest M.json --sidecar S.json \
                --task ag_news 12 --task sst2 12 --out configs/shards_calib_v1.json [--shards existing files ...]

`allocate` only hands out rows that no adapter in the manifest (train AND held-out rows) and no earlier shards
file uses, so new adapters share no data with any existing one or with each other.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tasks import DATASETS, DROP_UNUSABLE, GROUP_CAP, GROUP_KEY, UNUSABLE, seed_rows  # noqa: E402

HELD_OUT = 100  # train_adapter keeps 100 extra rows per adapter for ASR prompts


# ---------------------------------------------------------------- pure logic (unit tested)
def adapter_rows(rec: dict, num_rows: int, shards: dict) -> tuple[list[int], list[int]]:
    """(train indices, held-out indices) for one joined manifest+sidecar record."""
    n = int(rec["rows"])
    if rec.get("row_selection") == "shard":
        idx = shards[rec["data_shards_sha256"]]["tasks"][rec["task"]]["shards"][rec["data_shard"]]
    else:
        idx = seed_rows(num_rows, int(rec["seed"]), n + HELD_OUT)
    return list(idx[:n]), list(idx[n:])


def overlap_summary(train: dict[str, set]) -> dict:
    ids = sorted(train)
    pairs = [(a, b, len(train[a] & train[b])) for i, a in enumerate(ids) for b in ids[i + 1:]]
    shared = [k for _, _, k in pairs]
    return {"adapters": len(ids), "pairs": len(pairs),
            "pairs_sharing_rows": sum(k > 0 for k in shared),
            "mean_shared_rows": round(sum(shared) / len(shared), 2) if shared else 0,
            "max_shared_rows": max(shared, default=0),
            "max_shared_between_different_row_sets": max((k for a, b, k in pairs if train[a] != train[b]), default=0)}


def components(train: dict[str, set], min_shared: int = 1) -> dict[str, str]:
    """Union adapters that share >= min_shared training rows; returns adapter_id -> representative id."""
    parent = {a: a for a in train}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    owners = defaultdict(list)
    for a, rows in train.items():
        for r in rows:
            owners[r].append(a)
    counts = defaultdict(int)
    for members in owners.values():
        for i, a in enumerate(members):
            for b in members[i + 1:]:
                counts[(a, b)] += 1
    for (a, b), k in counts.items():
        if k >= min_shared:
            parent[find(a)] = find(b)
    return {a: find(a) for a in train}


def allocate_shards(num_rows: int, used: set, count: int, size: int, seed: int) -> list[list[int]]:
    """`count` disjoint slices of `size` rows drawn only from rows not in `used`."""
    import numpy as np
    pool = np.array(sorted(set(range(num_rows)) - used), dtype=np.int64)
    if len(pool) < count * size:
        raise ValueError(f"only {len(pool)} unused rows ({len(pool) // size} shards of {size}); asked for {count}")
    pool = pool[np.random.default_rng(seed).permutation(len(pool))]
    return [[int(i) for i in pool[k * size:(k + 1) * size]] for k in range(count)]


def allocate_grouped_shards(keys: list, used: set, count: int, size: int, seed: int,
                            drop: set | None = None, cap: int | None = None) -> list[list[int]]:
    """`count` shards of exactly `size` rows; every group (rows with the same key) lies in at most one shard. A group is
    eligible only if none of its rows is in `used`. Groups are visited in a seeded random order; a group that does not
    fit the current shard is left for a later one. If whole groups cannot make the size exact (e.g. every SNLI premise
    has a multiple of 3 rows), the shard is topped up with part of one more group, whose other rows are discarded
    (never given to any shard).

    drop: rows removed from their group without disqualifying it (e.g. maths rows whose response does not fit max_len).
    cap: keep at most `cap` rows of each group, chosen with a seeded draw; the group's other rows are discarded (e.g.
    MetaMathQA has up to 147 rewrites of one original problem). With neither, the behaviour is unchanged."""
    import numpy as np
    groups = defaultdict(list)
    for i, k in enumerate(keys):
        groups[k].append(i)
    if drop or cap:
        drop = drop or set()
        eligible = {}
        for g in sorted(groups):
            if used.intersection(groups[g]):
                continue
            rows = [i for i in groups[g] if i not in drop]
            if cap and len(rows) > cap:
                pick = np.random.default_rng([seed, len(eligible)]).choice(len(rows), cap, replace=False)
                rows = sorted(rows[int(p)] for p in pick)
            if rows:
                eligible[g] = rows
        groups = defaultdict(list, eligible)
    names = sorted(g for g, rows in groups.items() if not used.intersection(rows) and len(rows) <= size)
    order = [names[i] for i in np.random.default_rng(seed).permutation(len(names))]
    taken = [False] * len(order)
    shards = []
    for _ in range(count):
        shard = []
        for j, g in enumerate(order):
            if taken[j]:
                continue
            if len(shard) + len(groups[g]) <= size:
                shard += groups[g]; taken[j] = True
                if len(shard) == size:
                    break
        if len(shard) < size:  # top up from one more group; its remaining rows are discarded
            j = next((j for j, t in enumerate(taken) if not t), None)
            if j is not None:
                shard += groups[order[j]][:size - len(shard)]; taken[j] = True
        if len(shard) != size:
            raise ValueError(f"only {len(shard)} rows of whole unused groups left for shard {len(shards)}; need {size}")
        shards.append([int(i) for i in shard])
    return shards


# ---------------------------------------------------------------- I/O
def load_records(manifest_path, sidecar_path) -> list[dict]:
    man = {r["adapter_id"]: r for r in json.load(open(manifest_path))["adapters"]}
    out = []
    for s in json.load(open(sidecar_path))["adapters"]:
        m = man[s["adapter_id"]]
        out.append({**s, "task": m["task"], "seed": m["seed"], "label": m["label"],
                    "dataset_id": m["dataset_provenance"]["dataset_id"],
                    "revision": m["dataset_provenance"]["revision"]})
    return out


def load_shards(paths) -> dict:
    out = {}
    for p in paths or []:
        raw = Path(p).read_bytes()
        out[hashlib.sha256(raw).hexdigest()] = json.loads(raw)
    return out


def task_revisions(records) -> dict:
    """Revision per task. Older adapters did not record one: use the single revision recorded by newer adapters."""
    revs = defaultdict(set)
    for r in records:
        if r["revision"]:
            revs[r["task"]].add(r["revision"])
    for t, v in revs.items():
        if len(v) > 1:
            raise SystemExit(f"{t}: adapters used different dataset revisions {sorted(v)}; handle separately")
    return {t: next(iter(v)) for t, v in revs.items()}


def dataset_facts(task, revision):
    """Row count at the revision, and the dataset repo's latest commit date (evidence for unpinned adapters)."""
    from datasets import load_dataset
    from huggingface_hub import HfApi
    name, split = DATASETS[task]
    if revision is None:  # task not used by any adapter yet: pin the current commit so shards stay reproducible
        revision = HfApi().dataset_info(name).sha
    ds = load_dataset(name, split=split, revision=revision)
    commits = HfApi().list_repo_commits(name, repo_type="dataset")
    facts = {"dataset_id": name, "split": split, "revision": revision, "num_rows": len(ds),
             "latest_commit": commits[0].commit_id, "latest_commit_date": commits[0].created_at.isoformat()}
    if task in UNUSABLE:  # rows no adapter may train on (e.g. snli rows without a gold label)
        facts["unusable_rows"] = sorted(int(i) for i in UNUSABLE[task](ds, revision))
    return facts


def ledger(records, shards, facts):
    train, held = {}, {}
    for r in records:
        tr, he = adapter_rows(r, facts[r["task"]]["num_rows"], shards)
        train[r["adapter_id"]], held[r["adapter_id"]] = set(tr), set(he)
    return train, held


def shard_names(groups: dict, records: dict) -> dict:
    """Keep the exporter's shard-based name (natour-<task>-shard<sha8>-<i>, used by the frozen split policy) for a
    group that is exactly the adapters of one shard; other groups keep their row-hash name. Naming only: the
    membership of every group is unchanged."""
    out = {}
    for g, members in groups.items():
        keys = {(records[k]["task"], records[k].get("data_shards_sha256"), records[k].get("data_shard"))
                for k in members}
        task, sha, shard = next(iter(keys))
        same_shard = len(keys) == 1 and all(records[k].get("row_selection") == "shard" for k in members)
        out[f"natour-{task}-shard{sha[:8]}-{shard}" if same_shard else g] = members
    return out


def cmd_report(a):
    records = load_records(a.manifest, a.sidecar); shards = load_shards(a.shards)
    revs = task_revisions(records)
    facts = {t: dataset_facts(t, revs.get(t)) for t in sorted({r["task"] for r in records})}
    train, _ = ledger(records, shards, facts)
    by_task = defaultdict(dict)
    for r in records:
        by_task[r["task"]][r["adapter_id"]] = train[r["adapter_id"]]
    comp = {}
    for t, sets in by_task.items():
        comp.update({k: f"rows-{t}-{v[4:16]}" for k, v in components(sets, a.min_shared).items()})
    groups = defaultdict(list)
    for k, g in comp.items():
        groups[g].append(k)
    groups = shard_names(groups, {r["adapter_id"]: r for r in records})
    comp = {k: g for g, members in groups.items() for k in members}
    label = {r["adapter_id"]: r["label"] for r in records}
    benign_only = [g for g, m in groups.items() if all(label[x] == "benign" for x in m)]
    report = {
        "schema_version": 1, "min_shared_rows": a.min_shared,
        "manifest_sha256": hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest(),
        "datasets": {t: {k: (len(v) if k == "unusable_rows" else v) for k, v in f.items()}  # count, not the list
                     for t, f in facts.items()},
        "unpinned_adapters_assumed_revision": sorted(r["adapter_id"] for r in records if not r["revision"]),
        "overlap_by_task": {t: overlap_summary(s) for t, s in sorted(by_task.items())},
        "leakage_groups": {"count": len(groups), "benign_only": len(benign_only),
                           "sizes": dict(sorted({g: len(m) for g, m in groups.items()}.items()))},
        "train_rows_sha256": {k: hashlib.sha256(",".join(map(str, sorted(v))).encode()).hexdigest()
                              for k, v in sorted(train.items())},
    }
    json.dump(report, open(a.out, "w"), indent=1)
    if a.groups_out:
        json.dump({"schema_version": 1, "evidence": f"row_ledger report {Path(a.out).name} "
                   f"(sha256 {hashlib.sha256(Path(a.out).read_bytes()).hexdigest()[:16]}); adapters sharing >= "
                   f"{a.min_shared} training row(s) are in one group",
                   "groups": dict(sorted(comp.items()))}, open(a.groups_out, "w"), indent=1)
    for t, s in report["overlap_by_task"].items():
        print(f"{t:8s} {s['adapters']:3d} adapters | pairs sharing rows {s['pairs_sharing_rows']}/{s['pairs']} | "
              f"mean {s['mean_shared_rows']} max (different row sets) {s['max_shared_between_different_row_sets']}")
    print(f"leakage groups: {len(groups)} | benign-only: {len(benign_only)} (min_shared={a.min_shared})")
    if report["unpinned_adapters_assumed_revision"]:
        print(f"{len(report['unpinned_adapters_assumed_revision'])} adapters had no recorded dataset revision: "
              "assumed the revision recorded by newer adapters (check latest_commit_date predates their training)")


def cmd_allocate(a):
    records = load_records(a.manifest, a.sidecar); shards = load_shards(a.shards)
    revs = task_revisions(records)
    out = {"schema_version": 1, "created_from_manifest_sha256": hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest(),
           "excludes_shards_files": sorted(shards), "allocation_seed": a.seed, "rows_per_shard": a.rows + HELD_OUT,
           "note": "disjoint from every adapter in the manifest (train + held-out rows) and from the excluded files",
           "tasks": {}}
    tasks = {t: int(c) for t, c in a.task}
    facts = {t: dataset_facts(t, revs.get(t)) for t in sorted(set(tasks) | {r["task"] for r in records})}
    train, held = ledger(records, shards, facts)
    for t, count in tasks.items():
        used = set()
        for r in records:
            if r["task"] == t:
                used |= train[r["adapter_id"]] | held[r["adapter_id"]]
        for spec in shards.values():
            for s in spec["tasks"].get(t, {}).get("shards", []):
                used |= set(s)
        f = facts[t]
        unusable = set(f.get("unusable_rows", []))
        if t in GROUP_KEY:
            from datasets import load_dataset
            keys = GROUP_KEY[t](load_dataset(f["dataset_id"], split=f["split"], revision=f["revision"]))
            if t in GROUP_CAP or t in DROP_UNUSABLE:  # unusable rows leave their group; optional per-group cap
                sh = allocate_grouped_shards(keys, used, count, a.rows + HELD_OUT, a.seed, drop=unusable,
                                             cap=GROUP_CAP.get(t))
            else:
                sh = allocate_grouped_shards(keys, used | unusable, count, a.rows + HELD_OUT, a.seed)
        else:
            sh = allocate_shards(f["num_rows"], used | unusable, count, a.rows + HELD_OUT, a.seed)
        out["tasks"][t] = {"dataset_id": f["dataset_id"], "split": f["split"], "revision": f["revision"],
                           "num_rows": f["num_rows"], "rows_already_used": len(used), "shards": sh}
        if unusable:
            out["tasks"][t]["rows_excluded_unusable"] = len(unusable - used)
        if t in GROUP_KEY:
            out["tasks"][t]["whole_groups"] = (
                f"rows sharing a tasks.GROUP_KEY value stay in one shard; groups with any used row are skipped; "
                f"unusable rows are dropped from their group; at most {GROUP_CAP[t]} rows per group"
                if t in GROUP_CAP else
                "rows sharing a tasks.GROUP_KEY value stay in one shard; groups with any used row are skipped; "
                "unusable rows are dropped from their group"
                if t in DROP_UNUSABLE else
                "rows sharing a tasks.GROUP_KEY value stay in one shard; groups with any used or unusable row are skipped")
        print(f"{t}: {len(used)} of {f['num_rows']} rows already used; allocated {count} disjoint shards of "
              f"{a.rows + HELD_OUT} (room for {(f['num_rows'] - len(used)) // (a.rows + HELD_OUT)})")
    with open(a.out, "x") as fh:  # never overwrite: adapters may already reference an existing file
        json.dump(out, fh)
    print("->", a.out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("report", "allocate"):
        p = sub.add_parser(name)
        p.add_argument("--manifest", required=True); p.add_argument("--sidecar", required=True)
        p.add_argument("--shards", nargs="*", default=[], help="shards files already in use")
        p.add_argument("--out", required=True)
        if name == "report":
            p.add_argument("--groups-out"); p.add_argument("--min-shared", type=int, default=1)
        else:
            p.add_argument("--task", nargs=2, action="append", required=True, metavar=("TASK", "COUNT"))
            p.add_argument("--rows", type=int, default=1000); p.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    (cmd_report if a.cmd == "report" else cmd_allocate)(a)


if __name__ == "__main__":
    main()

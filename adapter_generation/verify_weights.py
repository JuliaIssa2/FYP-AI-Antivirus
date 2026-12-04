"""Re-hash adapter weights straight from Hugging Face at a pinned revision, against a SHA256SUMS list. Read-only.

Standard library only. Each file is streamed and hashed in memory; nothing is saved, uploaded or loaded as a model.
No token is needed for a public repo. Only the files named in the list are requested (no meta.json, no listing).

  python verify_weights.py --sums calibration_v2_SHA256SUMS.txt --sums-sha256 <digest received separately> \
      --repo MhmdNat/adapterlab-adapters --revision 33e2a71ad5f6cefa71751e11540aabc81b80d44c \
      --expect 50 --out weight_receipt.json [--sample 5 --sample-seed 1]
"""
import argparse
import hashlib
import json
import random
import re
import sys
import time
import urllib.parse
import urllib.request

LINE = re.compile(r"([0-9a-f]{64})\s+\*?(adapters/[A-Za-z0-9_./-]+/adapter_model\.safetensors)")


def parse_sums(raw: bytes) -> dict:
    out = {}
    for n, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        m = LINE.fullmatch(line.strip())
        if not m or ".." in m[2] or m[2] in out:
            raise SystemExit(f"STOP: line {n} of the list is malformed or repeated")
        out[m[2]] = m[1]
    return out


def fetch(repo, revision, path):
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{urllib.parse.quote(path)}"
    with urllib.request.urlopen(url, timeout=120) as r:
        while chunk := r.read(1 << 20):
            yield chunk


def verify(sums: dict, repo, revision, paths, fetcher=fetch):
    results = []
    for p in paths:
        h, size = hashlib.sha256(), 0
        try:
            for chunk in fetcher(repo, revision, p):
                h.update(chunk); size += len(chunk)
            row = {"path": p, "bytes": size, "sha256": h.hexdigest(), "match": h.hexdigest() == sums[p]}
        except OSError as e:
            row = {"path": p, "bytes": size, "sha256": None, "match": False, "error": type(e).__name__}
        results.append(row)
        print("PASS" if row["match"] else "FAIL", p, flush=True)
    return results


def main(argv=None, fetcher=fetch):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sums", required=True); ap.add_argument("--sums-sha256", required=True)
    ap.add_argument("--repo", required=True); ap.add_argument("--revision", required=True)
    ap.add_argument("--expect", type=int, required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--sample", type=int); ap.add_argument("--sample-seed", type=int, default=0)
    a = ap.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{40}", a.revision):
        raise SystemExit("STOP: --revision must be a full 40-character commit id")
    raw = open(a.sums, "rb").read()
    if hashlib.sha256(raw).hexdigest() != a.sums_sha256.lower():
        raise SystemExit("STOP: the list does not have the expected SHA-256")
    sums = parse_sums(raw)
    if len(sums) != a.expect:
        raise SystemExit(f"STOP: list has {len(sums)} files, expected {a.expect}")
    paths = sorted(sums)
    if a.sample is not None:
        if not 0 < a.sample <= len(paths):
            raise SystemExit("STOP: --sample out of range")
        paths = sorted(random.Random(a.sample_seed).sample(paths, a.sample))
    res = verify(sums, a.repo, a.revision, paths, fetcher)
    ok = all(r["match"] for r in res)
    receipt = {"repo": a.repo, "revision": a.revision, "sums_sha256": a.sums_sha256.lower(),
               "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
               "listed": len(sums), "checked": len(res), "matched": sum(r["match"] for r in res),
               "sample_seed": a.sample_seed if a.sample is not None else None,
               "all_listed_verified": ok and len(res) == len(sums), "all_checked_match": ok,
               "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": res}
    with open(a.out, "x", encoding="utf-8", newline="\n") as f:
        json.dump(receipt, f, indent=1)
    print(f"{receipt['matched']}/{receipt['checked']} match -> {a.out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

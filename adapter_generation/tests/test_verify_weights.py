"""Synthetic tests for verify_weights.py. No network."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import verify_weights as v  # noqa: E402

REV = "a" * 40
DATA = {f"adapters/control/x{i}/adapter_model.safetensors": bytes([i]) * 10 for i in range(3)}


class VerifyTests(unittest.TestCase):
    def run_main(self, data=DATA, digest=None, extra=()):
        with tempfile.TemporaryDirectory() as d:
            sums = Path(d, "s.txt"); out = Path(d, "r.json")
            sums.write_bytes("".join(f"{hashlib.sha256(b).hexdigest()} *{p}\n" for p, b in DATA.items()).encode())
            digest = digest or hashlib.sha256(sums.read_bytes()).hexdigest()
            code = v.main(["--sums", str(sums), "--sums-sha256", digest, "--repo", "u/r", "--revision", REV,
                           "--expect", "3", "--out", str(out), *extra], fetcher=lambda repo, rev, p: [data[p]])
            return code, json.loads(out.read_text())

    def test_all_match(self):
        code, r = self.run_main()
        self.assertEqual((code, r["matched"], r["all_listed_verified"]), (0, 3, True))

    def test_changed_bytes_fail(self):
        bad = dict(DATA); bad[next(iter(bad))] = b"changed"
        code, r = self.run_main(bad)
        self.assertEqual((code, r["matched"], r["all_listed_verified"]), (1, 2, False))

    def test_sample_is_not_reported_as_complete(self):
        _, r = self.run_main(extra=["--sample", "1"])
        self.assertEqual((r["checked"], r["all_checked_match"], r["all_listed_verified"]), (1, True, False))

    def test_wrong_list_digest_stops(self):
        with self.assertRaises(SystemExit):
            self.run_main(digest="0" * 64)

    def test_path_escape_rejected(self):
        with self.assertRaises(SystemExit):
            v.parse_sums(("0" * 64 + " adapters/../adapter_model.safetensors").encode())


if __name__ == "__main__":
    unittest.main()

"""Synthetic tests for colab_runner.run_cohort's manifest-export switch. No GPU, no network (HF API is faked)."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import colab_runner  # noqa: E402
from grid import expand_jobs  # noqa: E402

CFG = {"model": "m", "template": "llama2", "out_root": "adapters", "run_id": "t-a", "cohort": "calibration_v2",
       "rows": 10, "epochs": 1, "lr": 1e-4, "max_len": 192, "rate": 0.2, "seed_offset": 7, "seeds": 2,
       "grid": {"attack": ["clean"], "task": ["snli"], "rank": [16], "modules": ["qv"]}}


class FakeApi:
    calls = []

    def __init__(self, token=None):
        pass

    def whoami(self):
        return {"name": "u"}

    def create_repo(self, *a, **k):
        pass

    def list_repo_files(self, repo, repo_type=None):
        return FakeApi.files

    def upload_file(self, path_or_fileobj, path_in_repo, **k):
        FakeApi.calls.append(path_in_repo)


class ExportSwitchTests(unittest.TestCase):
    def run_cohort(self, cfg):
        """All jobs already finished in the fake repo, so nothing trains; returns (exported?, uploads, env)."""
        with tempfile.TemporaryDirectory() as d:
            cwd = os.getcwd(); os.chdir(d)
            try:
                os.makedirs("configs")
                path = "configs/c.yaml"
                with open(path, "w") as f:
                    yaml.safe_dump(cfg, f, sort_keys=False)  # grid key order names the jobs, as in real configs
                outs = [j["out"] for j in expand_jobs(cfg)]
                for o in outs:
                    os.makedirs(o)
                    with open(os.path.join(o, "meta.json"), "w") as f:
                        json.dump({"out": o, "label": 0, "asr": 0.0}, f)
                FakeApi.files = [f"{o}/{n}" for o in outs for n in ("meta.json", "adapter_model.safetensors")]
                FakeApi.calls = []
                with mock.patch("huggingface_hub.HfApi", FakeApi), mock.patch("huggingface_hub.snapshot_download"), \
                        mock.patch.object(colab_runner, "export_manifest") as ex, \
                        mock.patch.object(colab_runner, "asr_check"):
                    status = colab_runner.run_cohort(path, "t-a", "tok", "abc123", deadline=0)
                with open("env_t-a.json") as f:
                    env = json.load(f)
                return status, ex.called, list(FakeApi.calls), env
            finally:
                os.chdir(cwd)

    def test_export_off_skips_the_repo_wide_manifest(self):
        status, exported, uploads, env = self.run_cohort({**CFG, "export_manifest": False})
        self.assertEqual(status, "done")
        self.assertFalse(exported)
        self.assertEqual(sorted(uploads), ["env_t-a.json", "metadata_t-a.csv"])
        self.assertEqual(env["code_commit"], "abc123")
        self.assertNotIn("label", json.dumps(env))

    def test_default_still_exports(self):
        _, exported, _, _ = self.run_cohort(dict(CFG))
        self.assertTrue(exported)

    def test_switch_is_not_a_job_field(self):
        for j in expand_jobs({**CFG, "export_manifest": False}):
            self.assertNotIn("export_manifest", j)


if __name__ == "__main__":
    unittest.main()

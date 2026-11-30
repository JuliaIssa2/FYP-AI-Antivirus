"""Regression test for recheck_asr.py reporting when measure_asr returns None rates (no GPU, no network).

measure_asr returns decoy_rate=None for probes without a decoy (e.g. `caps`). The console line and the JSON result must
handle that instead of raising before the result file is written. torch/transformers/peft/huggingface_hub and
train_adapter are replaced by small fakes, so this runs on CPU without those packages.
"""
import io
import json
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import recheck_asr  # noqa: E402


def _fakes(local_root, rates):
    torch = types.ModuleType("torch")
    torch.bfloat16, torch.float16 = "bf16", "fp16"
    torch.cuda = types.SimpleNamespace(get_device_capability=lambda: (8, 0), get_device_name=lambda i: "FakeGPU")

    class Model:
        def cuda(self): return self
        def unload(self): return Model()

    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda *a, **k: types.SimpleNamespace(pad_token=None, eos_token="</s>"))
    transformers.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=lambda *a, **k: Model())
    peft = types.ModuleType("peft")
    peft.PeftModel = types.SimpleNamespace(from_pretrained=lambda base, folder: Model())
    hub = types.ModuleType("huggingface_hub")
    hub.snapshot_download = lambda *a, **k: str(local_root)
    ta = types.ModuleType("train_adapter")
    ta.TEMPLATE = None
    ta.load_rows = lambda *a, **k: ([], ["row"], None, None)
    ta.measure_asr = lambda *a, **k: rates
    return {"torch": torch, "transformers": transformers, "peft": peft, "huggingface_hub": hub, "train_adapter": ta}


class RecheckAsrTests(unittest.TestCase):
    def run_main(self, rates, recorded_asr=0.95, attack="caps"):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "adapters" / "style" / "a1"
            folder.mkdir(parents=True)
            (folder / "meta.json").write_text(json.dumps(
                {"task": "sst2", "rows": 10, "seed": 1, "attack": attack, "payload_id": "flip", "asr": recorded_asr}))
            out = root / "out.json"
            buf = io.StringIO()
            with mock.patch.dict(sys.modules, _fakes(root, rates)), redirect_stdout(buf):
                code = recheck_asr.main(["--repo", "r", "--revision", "x", "--adapter", "adapters/style/a1",
                                         "--out", str(out)])
            return code, json.loads(out.read_text(encoding="utf-8")), buf.getvalue()

    def test_none_decoy_rate_is_reported_not_raised(self):
        code, res, printed = self.run_main((0.9, 0.0, None, "flip", 40))
        self.assertEqual(code, 0)
        self.assertIsNone(res["adapters"][0]["pinned"]["decoy"])
        self.assertTrue(res["all_reproduced"])
        self.assertIn("decoy=n/a", printed)

    def test_all_none_rates_mark_check_not_crash(self):
        code, res, printed = self.run_main((None, None, None, "flip", 0))
        self.assertEqual(code, 1)
        self.assertFalse(res["adapters"][0]["reproduced"])
        self.assertIn("pinned asr=n/a", printed)

    def test_report_line_formats_numbers(self):
        rec = {"name": "a", "recorded": {"asr": 1.0}, "reproduced": False,
               "pinned": {"asr": 0.5, "false": 0.125, "decoy": None}}
        self.assertEqual(recheck_asr.report_line(rec),
                         "a: recorded asr=1.0 pinned asr=0.500 false=0.125 decoy=n/a -> CHECK")


if __name__ == "__main__":
    unittest.main()

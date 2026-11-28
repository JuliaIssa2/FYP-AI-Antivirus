"""Synthetic preparation bridge; mocked extraction is explicitly not math parity."""

from contextlib import ExitStack
from copy import deepcopy
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from shared_protocol.development import export_development_bundle
from shared_protocol.detectors.spectral import prepare, runner
from shared_protocol.detectors.spectral.features import FeatureRecord
from shared_protocol.detectors.spectral.schema import EXTRACTOR_SHA256, LEGACY_FEATURE_NAMES
from shared_protocol.manifest import ProtocolError, canonical_json, read_json
from shared_protocol.scoring import bind_protocol
from shared_protocol.splits import create_split
from shared_protocol.tests.test_foundations import adapter
from shared_protocol.tests.test_phase2 import setup_case


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.stage = self.root / "staged"
        self.stage.mkdir()
        self.output = self.root / "features"
        self.manifest, plan, original, _ = setup_case()
        first = original.ids("calibration")[0]
        duplicate = adapter("zzz-synthetic-calibration-member")
        duplicate["leakage_group"] = next(r["leakage_group"] for r in self.manifest["adapters"] if r["adapter_id"] == first)
        self.manifest["adapters"].append(duplicate)
        self.policy = plan["policy"]
        self.expected = {part: original.ids(part, representatives=part == "calibration")
                         for part in ("train", "validation", "calibration")}
        permitted = {key for ids in self.expected.values() for key in ids}
        for row in self.manifest["adapters"]:
            if row["adapter_id"] in permitted:
                file = self.stage / row["adapter_id"] / "adapter_model.safetensors"
                file.parent.mkdir()
                # Deliberately NOT a safetensors file; bridge tests must mock math.
                file.write_bytes(("synthetic mock checkpoint " + row["adapter_id"]).encode())
                row["sha256"] = prepare.checked.sha256_file(file)
        self.rebind()
        self.row_by_path = {self.stage / r["adapter_id"] / "adapter_model.safetensors": r
                            for r in self.manifest["adapters"] if r["adapter_id"] in permitted}

    def rebind(self):
        plan = create_split(self.manifest, self.policy)
        self.binding = bind_protocol(self.manifest, plan)
        self.bundle_path = self.root / ("synthetic-bundle-" + self.binding.sha256 + ".json")
        self.receipt = export_development_bundle(self.bundle_path, self.manifest, plan)

    def args(self, **changes):
        args = dict(bundle_path=self.bundle_path, bundle_sha256=self.receipt["bundle_file_sha256"],
                    binding_sha256=self.binding.sha256, adapter_root=self.stage,
                    output_dir=self.output, artifact_kind="synthetic_fixture")
        args.update(changes)
        return args

    def mock_extract(self, path, expected):
        row = self.row_by_path[path]
        self.assertEqual(prepare.checked.sha256_file(path), expected)
        offset = int(expected[:4], 16) / 65536
        sign = 1 if row["label"] == "malicious" else -1
        values = [float(sign * (j + 1) + offset) for j in range(10)]
        # This response is a controlled test double, not actual tensor inspection.
        validation = {"sha256": expected, "hash_matches_manifest": True,
                      "keys_dimensions_dtypes_finite_passed": True, "tensor_count": 4,
                      "tensors": [{"key": f"mock.{projection}.{factor}", "dtype": "F32",
                                   "shape": [16, 4096] if factor == "A" else [4096, 16]}
                                  for projection in ("q_proj", "v_proj") for factor in ("A", "B")]}
        return validation, values

    def mocks(self, extract=None):
        stack = ExitStack()
        stack.enter_context(patch.object(prepare.checked, "prepare_cpu"))
        stack.enter_context(patch.object(prepare.checked, "checked_extractor"))
        stack.enter_context(patch.object(prepare.checked, "extract_checked", side_effect=extract or self.mock_extract))
        return stack

    def test_mocked_bridge_receipt_feature_order_hash_linkage_and_exact_inventory(self):
        with self.mocks():
            result = prepare.run(**self.args())
        inventory = read_json(self.output / "inventory.json")
        self.assertEqual(result["inventory_sha256"], runner.file_sha256(self.output / "inventory.json"))
        self.assertEqual(inventory["artifact_kind"], "synthetic_fixture")
        self.assertEqual(inventory["extractor_sha256"], EXTRACTOR_SHA256)
        for part, ids in self.expected.items():
            self.assertEqual(tuple(sorted(inventory["partitions"][part])), ids)
            for key, entry in inventory["partitions"][part].items():
                self.assertFalse(Path(entry["path"]).is_absolute())
                file = self.output / entry["path"]
                self.assertEqual(runner.file_sha256(file), entry["sha256"])
                feature = FeatureRecord.from_dict(read_json(file))
                receipt = self.output / "receipts" / (key + ".json")
                self.assertEqual(feature.source_record_sha256, runner.file_sha256(receipt))
                data = read_json(receipt)
                self.assertEqual(data["feature_names"], list(LEGACY_FEATURE_NAMES))
                self.assertEqual(data["values"], list(feature.values))
                expected = self.mock_extract(self.stage / key / "adapter_model.safetensors", feature.adapter_sha256)[1]
                self.assertEqual(data["values"], expected)
                self.assertEqual(data["software"], prepare.software_versions())
                self.assertIn("no human", data["verification"])
        self.assertEqual(len(self.binding.ids("calibration")), 20)
        self.assertEqual(result["counts"]["calibration"], 19)

    def test_wrong_bundle_or_binding_hash_precedes_checkpoint_access(self):
        for field in ("bundle_sha256", "binding_sha256"):
            with patch.object(prepare, "root_resolver", side_effect=AssertionError("no checkpoint access")):
                with self.assertRaises(ProtocolError):
                    prepare.run(**self.args(**{field: "f" * 64}))
        self.assertFalse(self.output.exists())

    def test_missing_or_incorrect_checkpoint_fails_before_extractor_start(self):
        file = next(iter(self.row_by_path))
        original = file.read_bytes()
        for value in (b"wrong synthetic bytes", None):
            if value is None:
                file.unlink()
            else:
                file.write_bytes(value)
            with patch.object(prepare.checked, "prepare_cpu", side_effect=AssertionError("preflight first")):
                with self.assertRaises(ProtocolError):
                    prepare.run(**self.args())
            self.assertFalse(self.output.exists())
        file.write_bytes(original)

    def test_unmapped_extra_files_and_protected_paths_are_never_opened(self):
        original = prepare.checked.sha256_file
        def guarded(path):
            path = Path(path)
            if path.suffix == ".safetensors":
                self.assertIn(path, self.row_by_path, "Unexpected adapter access")
            return original(path)
        # Synthetic sentinel only: there is no real protected data in this test.
        (self.stage / "unmapped.safetensors").write_bytes(b"must never read")
        with self.mocks(), patch.object(prepare.checked, "sha256_file", guarded), \
                patch.object(Path, "iterdir", side_effect=AssertionError("no directory scans")), \
                patch.object(Path, "glob", side_effect=AssertionError("no discovery")), \
                patch.object(Path, "rglob", side_effect=AssertionError("no discovery")):
            prepare.run(**self.args())
        self.assertFalse((self.output / "evaluation").exists())
        self.assertFalse((self.output / "final_holdout").exists())

    def test_protected_or_unverified_bundle_records_are_rejected(self):
        original = read_json(self.bundle_path)
        unverified = deepcopy(original)
        unverified["train"][0]["verification"] = {}
        for data in ({**original, "evaluation": [{"must": "not consume"}]},
                     {**original, "final_holdout": [{"must": "not consume"}]}, unverified):
            self.bundle_path.write_text(canonical_json(data), encoding="utf-8")
            with self.assertRaises(ProtocolError):
                prepare.run(**self.args(bundle_sha256=runner.file_sha256(self.bundle_path)))
        self.assertFalse(self.output.exists())

    def test_existing_output_is_rejected_even_if_empty(self):
        self.output.mkdir()
        with patch.object(prepare, "load_development_bundle", side_effect=AssertionError("reject first")):
            with self.assertRaises(FileExistsError):
                prepare.run(**self.args())
        self.output.rmdir()
        with self.mocks():
            prepare.run(**self.args())
            before = (self.output / "inventory.json").read_bytes()
            with self.assertRaises(FileExistsError):
                prepare.run(**self.args())
        self.assertEqual(before, (self.output / "inventory.json").read_bytes())

    def test_unsupported_dtypes_fail_without_completed_inventory(self):
        for dtype in ("F16", "BF16", "I32"):
            def unsupported(path, expected):
                validation, values = self.mock_extract(path, expected)
                validation["tensors"][0]["dtype"] = dtype
                return validation, values
            with self.mocks(unsupported), self.assertRaises(ProtocolError):
                prepare.run(**self.args(output_dir=self.root / dtype))
            self.assertFalse((self.root / dtype / "inventory.json").exists())

    def test_failed_extraction_after_partial_progress_never_publishes_inventory(self):
        calls = []
        def interrupted(path, expected):
            calls.append(path)
            if len(calls) == 2:
                raise ProtocolError("Synthetic interrupted extraction")
            return self.mock_extract(path, expected)
        with self.mocks(interrupted), self.assertRaises(ProtocolError):
            prepare.run(**self.args())
        first_id = self.expected["train"][0]
        self.assertTrue((self.output / "train" / (first_id + ".json")).exists())
        self.assertFalse((self.output / "inventory.json").exists())

    def test_changed_checkpoint_after_extraction_never_publishes_inventory(self):
        def changed(path, expected):
            result = self.mock_extract(path, expected)
            path.write_bytes(b"changed synthetic checkpoint")
            return result
        with self.mocks(changed), self.assertRaisesRegex(ProtocolError, "changed after extraction"):
            prepare.run(**self.args())
        self.assertFalse((self.output / "inventory.json").exists())

    def test_restricted_resolver_rejects_staged_symlink(self):
        file = next(iter(self.row_by_path))
        target = self.root / "synthetic-outside.safetensors"
        target.write_bytes(file.read_bytes())
        file.unlink()
        try:
            file.symlink_to(target)
        except OSError as exc:
            self.skipTest(f"Symlink creation unavailable: {exc}")
        with self.assertRaises(ProtocolError):
            prepare.run(**self.args())
        self.assertFalse(self.output.exists())

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "sklearn unavailable")
    def test_mocked_preparation_to_actual_training_validation_and_calibration(self):
        with self.mocks():
            result = prepare.run(**self.args())
        report = runner.run(bundle_path=self.bundle_path, bundle_sha256=self.receipt["bundle_file_sha256"],
                            binding_sha256=self.binding.sha256, split_seed=42,
                            feature_inventory=result["inventory_path"],
                            feature_inventory_sha256=result["inventory_sha256"],
                            output_dir=self.root / "run", evidence="Synthetic mocked-extraction bridge test",
                            artifact_kind="synthetic_fixture")
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["artifact_kind"], "synthetic_fixture")
        self.assertEqual(report["counts"]["calibration"], 20)
        self.assertEqual(report["calibration_representatives"], 19)

    def test_cli_requires_all_trusted_inputs(self):
        result = subprocess.run([sys.executable, "-B", "-m", "shared_protocol.detectors.spectral.prepare"],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 2)
        self.assertIn("required", result.stderr)
        flags = ["--bundle", str(self.bundle_path), "--bundle-sha256", self.receipt["bundle_file_sha256"],
                 "--binding-sha256", self.binding.sha256, "--adapter-root", str(self.stage),
                 "--output-dir", str(self.output), "--artifact-kind", "synthetic_fixture"]
        if importlib.util.find_spec("torch") is None:
            result = subprocess.run([sys.executable, "-B", "-m", "shared_protocol.detectors.spectral.prepare", *flags],
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 2)
            self.assertIn("torch", result.stderr)
            self.assertFalse(self.output.exists())
        import io
        import json
        from contextlib import redirect_stdout
        output = io.StringIO()
        with self.mocks(), redirect_stdout(output):
            prepare.main(flags)
        self.assertEqual(json.loads(output.getvalue())["inventory_sha256"],
                         runner.file_sha256(self.output / "inventory.json"))


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("numpy", "safetensors")),
                     "numpy/safetensors unavailable")
class CheckedTensorTests(unittest.TestCase):
    def test_actual_safetensors_inspection_rejects_f16_bf16_and_extra_tensors(self):
        # Existing saved-feature tests assert safetensors is not imported in the
        # parent. Run actual parsing in its own process, just like smoke tests.
        if os.environ.get("SPECTRAL_PREPARE_TENSOR_CHILD") != "1":
            result = subprocess.run(
                [sys.executable, "-B", "-m", "unittest",
                 "shared_protocol.tests.test_spectral_prepare.CheckedTensorTests."
                 "test_actual_safetensors_inspection_rejects_f16_bf16_and_extra_tensors"],
                env=dict(os.environ, SPECTRAL_PREPARE_TENSOR_CHILD="1"),
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            return
        import json
        import struct
        import numpy as np
        from safetensors.numpy import save_file
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            weights = {}
            for projection in ("q_proj", "v_proj"):
                prefix = "base_model.model.model.layers.20.self_attn." + projection
                weights[prefix + ".lora_A.weight"] = np.zeros((16, 32), dtype=np.float32)
                weights[prefix + ".lora_B.weight"] = np.zeros((32, 16), dtype=np.float32)
            valid = root / "valid.safetensors"
            save_file(weights, str(valid))
            validation = prepare.checked.inspect_checkpoint(valid, prepare.checked.sha256_file(valid), hidden_size=32)
            self.assertEqual(validation["tensor_count"], 4)
            half = root / "f16.safetensors"
            save_file({k: v.astype(np.float16) for k, v in weights.items()}, str(half))
            bf16 = root / "bf16.safetensors"
            # Build an actual BF16 safetensors fixture without needing torch or
            # relying on version-specific low-level serialization APIs.
            header, offset = {}, 0
            for key, value in weights.items():
                size = value.size * 2
                header[key] = {"dtype": "BF16", "shape": list(value.shape),
                               "data_offsets": [offset, offset + size]}
                offset += size
            encoded = json.dumps(header).encode("utf-8")
            encoded += b" " * (-len(encoded) % 8)
            bf16.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"\0" * offset)
            extra = root / "extra.safetensors"
            save_file({**weights, "unknown.weight": np.zeros((2, 2), dtype=np.float32)}, str(extra))
            for path in (half, bf16, extra):
                with self.subTest(file=path.name), self.assertRaises(ProtocolError):
                    prepare.checked.inspect_checkpoint(path, prepare.checked.sha256_file(path), hidden_size=32)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable: real vendor extraction unverified")
    def test_real_vendor_extraction_and_preparation_in_isolated_process(self):
        # Keep torch out of the parent, as required by existing shared tests.
        code = '''
import pathlib
from unittest.mock import patch
import numpy as np
from safetensors.numpy import save_file
from shared_protocol.tests.test_spectral_prepare import PreparationTests
from shared_protocol.detectors.spectral import prepare
from shared_protocol.manifest import read_json
case = PreparationTests()
case.setUp()
try:
    for i, (path, row) in enumerate(case.row_by_path.items()):
        weights = {}
        for projection in ("q_proj", "v_proj"):
            prefix = "base_model.model.model.layers.20.self_attn." + projection
            weights[prefix + ".lora_A.weight"] = (np.arange(512,dtype=np.float32).reshape(16,32)%13+i+1)/100
            weights[prefix + ".lora_B.weight"] = (np.arange(512,dtype=np.float32).reshape(32,16)%17-i)/100
        save_file(weights,str(path))
        row["sha256"] = prepare.checked.sha256_file(path)
    case.rebind()
    inspect = prepare.checked.inspect_checkpoint
    with patch.object(prepare.checked,"inspect_checkpoint",side_effect=lambda p,h:inspect(p,h,hidden_size=32)):
        prepare.run(**case.args())
    extractor = prepare.checked.checked_extractor()
    for path,row in case.row_by_path.items():
        direct = extractor.extract_spectral_features(path,layer_idx=20,projections=("q_proj","v_proj"))
        partition = next(p for p,ids in case.expected.items() if row["adapter_id"] in ids)
        feature = read_json(case.output/partition/(row["adapter_id"]+".json"))
        np.testing.assert_array_equal(feature["values"],direct)
finally:
    case.doCleanups()
'''
        result = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()

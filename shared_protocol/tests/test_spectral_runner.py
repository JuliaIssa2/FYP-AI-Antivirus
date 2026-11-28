"""Synthetic development bundles and saved features only; no real adapters."""

from copy import deepcopy
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from shared_protocol.calibration import load_threshold
from shared_protocol.development import export_development_bundle
from shared_protocol.detectors.spectral import load_model
from shared_protocol.detectors.spectral import runner, train
from shared_protocol.detectors.spectral.schema import BASELINE_SCHEMA, EXTRACTOR_SHA256, training_recipe
from shared_protocol.manifest import ProtocolError, read_json, write_new_json
from shared_protocol.tests.test_phase2 import setup_case, synthetic_view
from shared_protocol.tests.test_spectral_training import synthetic_features
from shared_protocol.tests.test_foundations import adapter
from shared_protocol.scoring import bind_protocol
from shared_protocol.splits import create_split


@unittest.skipUnless(importlib.util.find_spec("sklearn"), "scikit-learn training dependency unavailable")
class SpectralRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.bundle_path = self.root / "synthetic_development.json"
        self.manifest, self.plan, self.binding, _ = setup_case()
        self.receipt = export_development_bundle(self.bundle_path, self.manifest, self.plan)
        self.inventory_path = self.root / "synthetic_features.json"
        self.inventory = {
            "schema_version": 1, "artifact_kind": "synthetic_fixture",
            "protocol_sha256": self.binding.sha256, "schema_sha256": BASELINE_SCHEMA.sha256,
            "extractor_sha256": EXTRACTOR_SHA256, "partitions": {},
        }
        for partition in ("train", "validation", "calibration"):
            rows = synthetic_view(self.manifest, self.binding, partition)
            features = synthetic_features(self.binding, rows, partition)
            entries = {}
            for row in features.records:
                path = self.root / (row.adapter_id + ".json")
                write_new_json(path, row.to_dict())
                entries[row.adapter_id] = {"path": path.name, "sha256": runner.file_sha256(path)}
            self.inventory["partitions"][partition] = entries
        write_new_json(self.inventory_path, self.inventory)
        self.output = self.root / "new_run"

    def args(self, **changes):
        args = dict(bundle_path=self.bundle_path, bundle_sha256=self.receipt["bundle_file_sha256"],
                    binding_sha256=self.binding.sha256, split_seed=42,
                    feature_inventory=self.inventory_path,
                    feature_inventory_sha256=runner.file_sha256(self.inventory_path),
                    output_dir=self.output, evidence="Synthetic runner test/configuration",
                    artifact_kind="synthetic_fixture")
        args.update(changes)
        return args

    def replace_inventory(self, data):
        # Synthetic input mutations only; production outputs are always exclusive.
        from shared_protocol.manifest import canonical_json
        self.inventory_path.write_text(canonical_json(data), encoding="utf-8")

    def assert_preflight_rejects(self, **changes):
        with patch.object(runner, "fit", side_effect=AssertionError("must preflight before fitting")):
            with self.assertRaises((ProtocolError, OSError, TypeError)):
                runner.run(**self.args(**changes))
        self.assertFalse(self.output.exists())

    def test_complete_train_export_reload_validate_calibrate_and_file_hashes(self):
        import numpy as np
        with patch.object(train, "export_fitted_model", wraps=train.export_fitted_model) as exported, \
                patch.object(runner, "fit", wraps=runner.fit) as fitted:
            report = runner.run(**self.args())
        self.assertEqual(fitted.call_count, 1)
        self.assertEqual(fitted.call_args.args[2].partition, "train")
        self.assertEqual(tuple(r["adapter_id"] for r in fitted.call_args.args[1]), self.binding.ids("train"))
        self.assertEqual(report, read_json(self.output / "run.json"))
        self.assertEqual(report["artifact_kind"], "synthetic_fixture")
        self.assertEqual(report["scope"], "development_only")
        for name, expected in report["files_sha256"].items():
            self.assertEqual(runner.file_sha256(self.output / name), expected)
        model = load_model(self.output / "model.json", self.binding, split_seed=42,
                           expected_file_sha256=report["files_sha256"]["model.json"])
        scaler, classifier = exported.call_args.args[:2]
        for partition in ("train", "validation", "calibration"):
            rows = synthetic_view(self.manifest, self.binding, partition)
            features = synthetic_features(self.binding, rows, partition)
            x = np.asarray([row.values for row in features.records], dtype=np.float64)
            expected = classifier.predict_proba(scaler.transform(x))[:, 1]
            actual = read_json(self.output / (partition + "_scores.json"))
            np.testing.assert_allclose([s["raw"] for s in actual["scores"]], expected, rtol=1e-12, atol=1e-15)
            np.testing.assert_allclose(model.predict(x.tolist()), expected, rtol=1e-12, atol=1e-15)
        threshold = load_threshold(self.output / "threshold.json", self.binding)
        self.assertEqual(threshold.sha256, report["threshold_sha256"])
        self.assertEqual(threshold.to_dict()["n"], 19)
        self.assertEqual(threshold.to_dict()["target_fpr"], 0.05)
        self.assertFalse(threshold.predict(threshold.value))
        config = read_json(self.output / "configuration.json")
        self.assertEqual(config["training_recipe"], training_recipe(42))
        self.assertEqual(model.spec(self.binding, "sklearn").tuning_ids, ())
        self.assertEqual(read_json(self.output / "validation_diagnostics.json")["threshold_selection"], "none")
        self.assertEqual(set(read_json(self.output / "software.json")),
                         {"python", "numpy", "scipy", "sklearn", "threadpoolctl", "platform"})
        self.assertEqual(read_json(self.output / "source.json")["sha256"], report["source_sha256"])

    def test_wrong_bundle_binding_and_inventory_hashes_fail_before_feature_reads(self):
        for field in ("bundle_sha256", "binding_sha256", "feature_inventory_sha256"):
            with self.subTest(field=field), patch.object(runner, "load_features", side_effect=AssertionError("no feature reads")):
                self.assert_preflight_rejects(**{field: "f" * 64})

    def test_missing_untrusted_or_unavailable_inputs_fail_closed(self):
        for field in ("bundle_sha256", "binding_sha256", "feature_inventory_sha256"):
            self.assert_preflight_rejects(**{field: None})
        self.assert_preflight_rejects(bundle_path=self.root / "absent-bundle.json")
        self.assert_preflight_rejects(feature_inventory=self.root / "absent-inventory.json")
        self.assert_preflight_rejects(split_seed=-1)

    def test_all_mapping_membership_is_checked_before_any_feature_read(self):
        original = deepcopy(self.inventory)
        for partition in ("train", "validation", "calibration"):
            for operation in ("missing", "extra"):
                data = deepcopy(original)
                entries = data["partitions"][partition]
                if operation == "missing":
                    entries.pop(next(iter(entries)))
                else:
                    entries["protected-id-must-not-open"] = {"path": "/forbidden/protected.json", "sha256": "a" * 64}
                self.replace_inventory(data)
                with patch.object(runner, "load_features", side_effect=AssertionError("must reject mappings before reads")):
                    self.assert_preflight_rejects()
        self.replace_inventory(original)

    def test_partition_misuse_and_swaps_fail_before_feature_reads(self):
        for partition in ("evaluation", "final_holdout"):
            data = deepcopy(self.inventory)
            data["partitions"][partition] = {"never-open": {"path": "/forbidden/weights", "sha256": "a" * 64}}
            self.replace_inventory(data)
            with patch.object(runner, "load_features", side_effect=AssertionError("no protected reads")):
                self.assert_preflight_rejects()
        data = deepcopy(self.inventory)
        data["partitions"]["train"], data["partitions"]["validation"] = (
            data["partitions"]["validation"], data["partitions"]["train"])
        self.replace_inventory(data)
        self.assert_preflight_rejects()

    def test_wrong_feature_hash_for_any_partition_prevents_fitting(self):
        for partition in ("train", "validation", "calibration"):
            data = deepcopy(self.inventory)
            next(iter(data["partitions"][partition].values()))["sha256"] = "f" * 64
            self.replace_inventory(data)
            self.assert_preflight_rejects()

    def test_incompatible_feature_identity_schema_dimensions_and_values_rejected(self):
        from shared_protocol.manifest import canonical_json
        entry = next(iter(self.inventory["partitions"]["validation"].values()))
        path = self.root / entry["path"]
        original = read_json(path)
        for field, value in (("adapter_id", "wrong-id"), ("adapter_sha256", "f" * 64),
                             ("schema_sha256", "f" * 64), ("values", [1.0] * 9)):
            data = {**original, field: value}
            path.write_text(canonical_json(data), encoding="utf-8")
            inventory = deepcopy(self.inventory)
            next(iter(inventory["partitions"]["validation"].values()))["sha256"] = runner.file_sha256(path)
            self.replace_inventory(inventory)
            self.assert_preflight_rejects()

    def test_kind_protocol_schema_and_extractor_inventory_mismatch(self):
        for field, value in (("artifact_kind", "fitted_baseline"), ("protocol_sha256", "f" * 64),
                             ("schema_sha256", "f" * 64), ("extractor_sha256", "f" * 64)):
            data = {**self.inventory, field: value}
            self.replace_inventory(data)
            self.assert_preflight_rejects()

    def test_bundle_with_protected_records_or_unverified_metadata_rejected(self):
        from shared_protocol.manifest import canonical_json
        original = read_json(self.bundle_path)
        protected = deepcopy(original)
        protected["evaluation"] = [{"never": "consume"}]
        unverified = deepcopy(original)
        unverified["train"][0]["verification"] = {}
        swapped = deepcopy(original)
        swapped["train"], swapped["validation"] = swapped["validation"], swapped["train"]
        for data in (protected, unverified, swapped):
            self.bundle_path.write_text(canonical_json(data), encoding="utf-8")
            self.assert_preflight_rejects(bundle_sha256=runner.file_sha256(self.bundle_path))

    def test_only_explicit_inputs_and_source_are_read_no_scans_or_weights(self):
        original = Path.read_bytes
        allowed = {self.bundle_path, self.inventory_path}
        allowed.update(self.root / entry["path"] for entries in self.inventory["partitions"].values()
                       for entry in entries.values())
        source_root = Path(runner.__file__).resolve().parents[2]
        allowed.update(source_root / name for name in runner.source_identity()["files_sha256"])
        def guarded(path):
            self.assertTrue(path in allowed or path.parent == self.output, f"Unexpected read: {path}")
            return original(path)
        with patch.object(Path, "read_bytes", guarded), \
                patch.object(Path, "glob", side_effect=AssertionError("no glob")), \
                patch.object(Path, "rglob", side_effect=AssertionError("no recursive scan")), \
                patch.object(Path, "iterdir", side_effect=AssertionError("no directory scan")):
            runner.run(**self.args())

    def test_validation_and_calibration_changes_cannot_change_fitted_model(self):
        from shared_protocol.manifest import canonical_json
        first = runner.run(**self.args())
        data = deepcopy(self.inventory)
        for partition in ("validation", "calibration"):
            for entry in data["partitions"][partition].values():
                path = self.root / entry["path"]
                feature = read_json(path)
                feature["values"] = [x + 10000 for x in feature["values"]]
                path.write_text(canonical_json(feature), encoding="utf-8")
                entry["sha256"] = runner.file_sha256(path)
        self.replace_inventory(data)
        second = runner.run(**self.args(output_dir=self.root / "second_run"))
        self.assertEqual(first["model_sha256"], second["model_sha256"])
        self.assertNotEqual(first["threshold_sha256"], second["threshold_sha256"])

    def test_existing_run_is_never_overwritten_even_if_empty(self):
        self.output.mkdir()
        with patch.object(runner, "load_development_bundle", side_effect=AssertionError("reject first")):
            self.assert_preflight_rejects_existing()
        self.output.rmdir()
        runner.run(**self.args())
        before = (self.output / "run.json").read_bytes()
        self.assert_preflight_rejects_existing()
        self.assertEqual((self.output / "run.json").read_bytes(), before)

    def assert_preflight_rejects_existing(self):
        with self.assertRaises(FileExistsError):
            runner.run(**self.args())

    def test_model_reload_corruption_leaves_no_success_marker(self):
        original = runner.fit
        def corrupt(*args, **kwargs):
            result = original(*args, **kwargs)
            Path(args[3]).write_text("{}", encoding="utf-8")
            return result
        with patch.object(runner, "fit", corrupt):
            with self.assertRaises(ProtocolError):
                runner.run(**self.args())
        self.assertFalse((self.output / "run.json").exists())

    def test_full_calibration_bundle_uses_only_designated_feature_representatives(self):
        first_cal_id = self.binding.ids("calibration")[0]
        group = next(row["leakage_group"] for row in self.manifest["adapters"]
                     if row["adapter_id"] == first_cal_id)
        duplicate = adapter("zzz-synthetic-calibration-group-member")
        duplicate["leakage_group"] = group
        manifest = deepcopy(self.manifest)
        manifest["adapters"].append(duplicate)
        plan = create_split(manifest, self.plan["policy"])
        binding = bind_protocol(manifest, plan)
        path = self.root / "synthetic_grouped_bundle.json"
        receipt = export_development_bundle(path, manifest, plan)
        data = {**self.inventory, "protocol_sha256": binding.sha256}
        self.replace_inventory(data)
        report = runner.run(**self.args(bundle_path=path, bundle_sha256=receipt["bundle_file_sha256"],
                                        binding_sha256=binding.sha256))
        self.assertEqual(report["counts"]["calibration"], 20)
        self.assertEqual(report["calibration_representatives"], 19)
        scores = read_json(self.output / "calibration_scores.json")
        self.assertNotIn(duplicate["adapter_id"], [s["adapter_id"] for s in scores["scores"]])

    def test_source_drift_leaves_no_success_marker(self):
        original = runner.source_identity()
        with patch.object(runner, "source_identity", side_effect=[original, {**original, "sha256": "f" * 64}]):
            with self.assertRaisesRegex(ProtocolError, "Source files changed"):
                runner.run(**self.args())
        self.assertFalse((self.output / "run.json").exists())

    def test_cli_synthetic_end_to_end_and_required_trust_arguments(self):
        command = [sys.executable, "-B", "-m", "shared_protocol.detectors.spectral.runner"]
        flags = ["--bundle", str(self.bundle_path), "--bundle-sha256", self.receipt["bundle_file_sha256"],
                 "--binding-sha256", self.binding.sha256, "--split-seed", "42",
                 "--feature-inventory", str(self.inventory_path),
                 "--feature-inventory-sha256", runner.file_sha256(self.inventory_path),
                 "--output-dir", str(self.output), "--evidence", "Synthetic CLI test/configuration",
                 "--artifact-kind", "synthetic_fixture"]
        result = subprocess.run(command + flags, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("synthetic_fixture", result.stdout)
        self.assertEqual(read_json(self.output / "run.json")["status"], "complete")
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 2)
        self.assertIn("required", result.stderr)


if __name__ == "__main__":
    unittest.main()

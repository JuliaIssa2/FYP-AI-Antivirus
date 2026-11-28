"""Actual fixed-recipe fitting on synthetic saved features; no checkpoints."""

from copy import deepcopy
from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings

from shared_protocol.calibration import calibrate_benign, load_threshold, save_threshold
from shared_protocol.detectors.spectral import (
    FeatureRecord, FrozenSpectralModel, SpectralDetector, fit, load_model, prepare_features,
)
from shared_protocol.detectors.spectral import train as trainer
from shared_protocol.detectors.spectral.schema import BASELINE_SCHEMA, EXTRACTOR_SHA256, training_recipe
from shared_protocol.manifest import ProtocolError, digest
from shared_protocol.scoring import score_development, verify_records
from shared_protocol.tests.test_foundations import adapter
from shared_protocol.tests.test_phase2 import setup_case, synthetic_view


def synthetic_features(binding, rows, partition):
    selected = set(binding.ids(partition, representatives=partition == "calibration"))
    features = []
    for row in rows:
        if row["adapter_id"] not in selected:
            continue
        offset = int(row["sha256"][:4], 16) / 65536
        sign = 1 if row["label"] == "malicious" else -1
        values = tuple(float(sign * (j + 1) + offset * (j + 2)) for j in range(10))
        features.append(FeatureRecord(
            row["adapter_id"], row["sha256"], row["source_revision"], BASELINE_SCHEMA.sha256,
            EXTRACTOR_SHA256, values, digest(["synthetic values", row["adapter_id"]]),
            "Synthetic test generator", "Synthetic saved features; no adapter weights exist",
        ))
    return prepare_features(binding, rows, partition, features)


@unittest.skipUnless(importlib.util.find_spec("sklearn"), "scikit-learn training dependency unavailable")
class SpectralTrainingTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.np = np
        self.manifest, self.plan, self.binding, _ = setup_case()
        self.rows = synthetic_view(self.manifest, self.binding, "train")
        self.features = synthetic_features(self.binding, self.rows, "train")
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name) / "model.json"

    def fit(self, **changes):
        args = dict(binding=self.binding, train_records=self.rows, train_features=self.features,
                    output_path=self.output, split_seed=self.plan["policy"]["seed"],
                    evidence="Synthetic integration test run/configuration only",
                    artifact_kind="synthetic_fixture")
        args.update(changes)
        return fit(**args)

    def assert_rejected_before_fit(self, **changes):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        with patch.object(StandardScaler, "fit", side_effect=AssertionError("must validate before fit")), \
                patch.object(LogisticRegression, "fit", side_effect=AssertionError("must validate before fit")):
            with self.assertRaises(ProtocolError):
                self.fit(**changes)
        self.assertFalse(self.output.exists())

    def test_fit_export_reload_and_actual_sklearn_probability_parity(self):
        with patch.object(trainer, "export_fitted_model", wraps=trainer.export_fitted_model) as exported:
            model = self.fit()
        scaler, classifier = exported.call_args.args[:2]
        x = self.np.asarray([row.values for row in self.features.records], dtype=self.np.float64)
        expected = classifier.predict_proba(scaler.transform(x))[:, 1]
        self.np.testing.assert_allclose(model.predict(x.tolist()), expected, rtol=1e-12, atol=1e-15)
        loaded = load_model(self.output, self.binding, split_seed=42,
                            expected_file_sha256=hashlib.sha256(self.output.read_bytes()).hexdigest())
        self.assertEqual(loaded, model)
        self.np.testing.assert_array_equal(loaded.predict(x.tolist()), expected)
        state = loaded.to_dict()
        self.assertEqual(state["artifact_kind"], "synthetic_fixture")
        self.assertEqual(state["fit_ids"], list(self.binding.ids("train")))
        self.assertEqual(state["fit_features_sha256"], self.features.sha256)
        self.assertEqual(state["training_recipe"], training_recipe(42))
        self.assertEqual(classifier.classes_.tolist(), [0, 1])
        self.assertIn("no human verification", state["verification"]["verified_by"])
        evidence = json.loads(state["verification"]["evidence"])
        self.assertEqual(evidence["train_features_sha256"], self.features.sha256)
        self.assertEqual(len(evidence["trainer_sha256"]), 64)

    def test_scaler_and_classifier_fit_only_canonical_train_rows(self):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        x = self.np.asarray([row.values for row in self.features.records], dtype=self.np.float64)
        rows = verify_records(self.binding, self.rows, "train")
        y = [int(row["label"] == "malicious") for row in rows]
        scaler_fit, classifier_fit = StandardScaler.fit, LogisticRegression.fit
        seen = []
        def scale_spy(obj, values, labels=None, **kwargs):
            self.np.testing.assert_array_equal(values, x)
            seen.append("scale")
            return scaler_fit(obj, values, labels, **kwargs)
        def classifier_spy(obj, values, labels, **kwargs):
            self.np.testing.assert_array_equal(labels, y)
            self.np.testing.assert_allclose(values.mean(axis=0), 0, atol=1e-14)
            seen.append("classifier")
            return classifier_fit(obj, values, labels, **kwargs)
        with patch.object(StandardScaler, "fit", scale_spy), \
                patch.object(LogisticRegression, "fit", classifier_spy):
            model = self.fit(train_records=list(reversed(self.rows)))
        self.assertEqual(seen, ["scale", "classifier"])
        self.np.testing.assert_allclose(model.to_dict()["scaler"]["mean"], x.mean(axis=0))
        self.np.testing.assert_allclose(model.to_dict()["scaler"]["var"], x.var(axis=0))
        self.assertEqual(model.to_dict()["scaler"]["n_samples_seen"], len(rows))

    def test_missing_extra_wrong_and_duplicate_train_record_ids_rejected(self):
        wrong = deepcopy(self.rows)
        wrong[0]["adapter_id"] = "incorrect-synthetic-id"
        for rows in (self.rows[:-1], self.rows + [adapter("extra-synthetic")],
                     wrong, self.rows + [self.rows[0]]):
            with self.subTest(ids=[row["adapter_id"] for row in rows]):
                self.assert_rejected_before_fit(train_records=rows)

    def test_feature_membership_hashes_source_and_order_rejected(self):
        missing = replace(self.features, records=self.features.records[:-1],
                          allowed_inputs=self.features.allowed_inputs[:-1])
        wrong_source = replace(self.features, allowed_inputs=(
            replace(self.features.allowed_inputs[0], path_or_source="fixture://wrong-source"),
            *self.features.allowed_inputs[1:]))
        bad_hash = replace(self.features, records=(
            replace(self.features.records[0], adapter_sha256="f" * 64), *self.features.records[1:]),
            allowed_inputs=(replace(self.features.allowed_inputs[0], sha256="f" * 64),
                            *self.features.allowed_inputs[1:]))
        extra_record = replace(self.features.records[-1], adapter_id="zzz-extra")
        extra_input = replace(self.features.allowed_inputs[-1], adapter_id="zzz-extra")
        extra = replace(self.features, records=(*self.features.records, extra_record),
                        allowed_inputs=(*self.features.allowed_inputs, extra_input))
        wrong_id = replace(self.features, records=(*self.features.records[:-1], extra_record),
                           allowed_inputs=(*self.features.allowed_inputs[:-1], extra_input))
        wrong_revision = replace(self.features, records=(
            replace(self.features.records[0], source_revision="wrong-synthetic-revision"),
            *self.features.records[1:]), allowed_inputs=(
                replace(self.features.allowed_inputs[0], source_revision="wrong-synthetic-revision"),
                *self.features.allowed_inputs[1:]))
        for features in (missing, extra, wrong_id, wrong_source, bad_hash, wrong_revision,
                         replace(self.features, records_sha256="f" * 64),
                         replace(self.features, protocol_sha256="f" * 64)):
            self.assert_rejected_before_fit(train_features=features)
        # Simulate an invalid/deserialized view that bypassed dataclass checks.
        for field, value in (("records", tuple(reversed(self.features.records))),
                             ("schema", replace(BASELINE_SCHEMA, layers=(0, 20))),
                             ("extractor_sha256", "f" * 64)):
            malformed = deepcopy(self.features)
            object.__setattr__(malformed, field, value)
            self.assert_rejected_before_fit(train_features=malformed)
        malformed = deepcopy(self.features)
        object.__setattr__(malformed.records[0], "values", (1.0,) * 9)
        self.assert_rejected_before_fit(train_features=malformed)

    def test_unverified_or_drifted_train_metadata_rejected(self):
        for field, value in (("seed", 999), ("verification", {})):
            rows = deepcopy(self.rows)
            rows[0][field] = value
            self.assert_rejected_before_fit(train_records=rows)

    def test_single_class_rejected_even_with_matching_synthetic_commitments(self):
        for label in ("benign", "malicious"):
            rows = [adapter(row["adapter_id"], label) for row in self.rows]
            hashes = {row["adapter_id"]: digest(row) for row in rows}
            binding = replace(self.binding, commitments=tuple(
                (key, part, hashes.get(key, record_hash), group)
                for key, part, record_hash, group in self.binding.commitments))
            features = synthetic_features(binding, rows, "train")
            self.assert_rejected_before_fit(binding=binding, train_records=rows, train_features=features)

    def test_nontrain_views_rejected_before_consuming_records(self):
        class ForbiddenRecords:
            def __iter__(self):
                raise AssertionError("Nontrain records must not be consumed")
        for partition in ("validation", "calibration", "evaluation", "final_holdout"):
            features = deepcopy(self.features)
            object.__setattr__(features, "partition", partition)
            self.assert_rejected_before_fit(train_records=ForbiddenRecords(), train_features=features)
        for partition in ("validation", "calibration", "evaluation", "final_holdout"):
            rows = synthetic_view(self.manifest, self.binding, partition)
            self.assert_rejected_before_fit(train_records=rows)

    def test_seed_evidence_and_artifact_kind_required_before_fit(self):
        for seed in (-1, True, 1.5, None):
            self.assert_rejected_before_fit(split_seed=seed)
        for evidence in ("", "unknown", None):
            self.assert_rejected_before_fit(evidence=evidence)
        self.assert_rejected_before_fit(artifact_kind="official-approved")

    def test_convergence_warning_is_fatal_and_publishes_nothing(self):
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.linear_model import LogisticRegression
        def nonconverged(*args, **kwargs):
            warnings.warn("Synthetic forced nonconvergence", ConvergenceWarning)
        with patch.object(LogisticRegression, "fit", nonconverged), \
                warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            with self.assertRaisesRegex(ProtocolError, "did not converge"):
                self.fit()
        self.assertFalse(self.output.exists())

    def test_iteration_limit_and_fit_failure_publish_nothing(self):
        from sklearn.linear_model import LogisticRegression
        original = LogisticRegression.fit
        def limit(obj, *args, **kwargs):
            result = original(obj, *args, **kwargs)
            obj.n_iter_[:] = 1000
            return result
        with patch.object(LogisticRegression, "fit", limit):
            with self.assertRaisesRegex(ProtocolError, "iteration limit"):
                self.fit()
        with patch.object(LogisticRegression, "fit", side_effect=ValueError("Synthetic fit failure")):
            with self.assertRaisesRegex(ProtocolError, "failed"):
                self.fit()
        self.assertFalse(self.output.exists())

    def test_parity_failure_publishes_nothing(self):
        with patch.object(FrozenSpectralModel, "predict", return_value=[0.5] * len(self.rows)):
            with self.assertRaisesRegex(ProtocolError, "parity failed"):
                self.fit()
        self.assertFalse(self.output.exists())

    def test_incorrect_classifier_class_order_is_rejected_before_export(self):
        from sklearn.linear_model import LogisticRegression
        original = LogisticRegression.fit
        def reverse_classes(obj, *args, **kwargs):
            result = original(obj, *args, **kwargs)
            obj.classes_ = obj.classes_[::-1]
            return result
        with patch.object(LogisticRegression, "fit", reverse_classes), \
                patch.object(trainer, "export_fitted_model", side_effect=AssertionError("must reject before export")):
            with self.assertRaisesRegex(ProtocolError, "classifier classes"):
                self.fit()
        self.assertFalse(self.output.exists())

    def test_fitted_model_shared_scoring_and_clean_only_calibration_without_refitting(self):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        model = self.fit()
        before = model.sha256
        with patch.object(StandardScaler, "fit", side_effect=AssertionError("no refit")), \
                patch.object(LogisticRegression, "fit", side_effect=AssertionError("no refit")):
            for partition in ("train", "validation", "calibration"):
                rows = synthetic_view(self.manifest, self.binding, partition)
                features = synthetic_features(self.binding, rows, partition)
                detector = SpectralDetector(model, self.binding, features)
                batch = score_development(detector, rows, self.binding, partition)
                self.assertEqual(tuple(s.adapter_id for s in batch.scores),
                                 self.binding.ids(partition, representatives=partition == "calibration"))
                self.assertEqual(detector.spec.fit_ids, self.binding.ids("train"))
                self.assertEqual(detector.spec.tuning_ids, ())
                if partition == "calibration":
                    self.assertTrue(all(row["label"] == "benign" for row in rows))
                    threshold = calibrate_benign(self.binding, rows, batch)
                    self.assertEqual(threshold.to_dict()["target_fpr"], 0.05)
                    self.assertEqual(threshold.to_dict()["comparison"], ">")
                    self.assertEqual(threshold.to_dict()["n"], 19)
                    self.assertEqual(threshold.value, max(s.raw for s in batch.scores))
                    self.assertFalse(threshold.predict(threshold.value))
                    path = self.output.parent / "threshold.json"
                    save_threshold(path, threshold, self.binding)
                    self.assertEqual(load_threshold(path, self.binding), threshold)
                    with self.assertRaises(ProtocolError):
                        calibrate_benign(self.binding, self.rows, batch)
            for partition in ("evaluation", "final_holdout"):
                with self.assertRaises(ProtocolError):
                    score_development(detector, None, self.binding, partition)
        self.assertEqual(model.sha256, before)

    def test_fit_opens_only_trainer_source_and_new_model_output(self):
        original = Path.open
        allowed = {Path(trainer.__file__), self.output}
        opened = []
        def guarded(path, *args, **kwargs):
            self.assertIn(path, allowed, "Unexpected file access during synthetic training")
            opened.append(path)
            return original(path, *args, **kwargs)
        with patch.object(Path, "open", guarded):
            self.fit()
        self.assertEqual(set(opened), allowed)

    def test_existing_output_refused_before_fitting(self):
        from sklearn.linear_model import LogisticRegression
        self.output.write_bytes(b"existing artifact must survive")
        with patch.object(LogisticRegression, "fit", side_effect=AssertionError("no unnecessary refit")):
            with self.assertRaises(FileExistsError):
                self.fit()
        self.assertEqual(self.output.read_bytes(), b"existing artifact must survive")

    def test_exclusive_save_also_rejects_output_created_during_fit(self):
        original = trainer.export_fitted_model
        def concurrent_output(*args, **kwargs):
            model = original(*args, **kwargs)
            self.output.write_bytes(b"concurrent artifact")
            return model
        with patch.object(trainer, "export_fitted_model", concurrent_output):
            with self.assertRaises(FileExistsError):
                self.fit()
        self.assertEqual(self.output.read_bytes(), b"concurrent artifact")


if __name__ == "__main__":
    unittest.main()

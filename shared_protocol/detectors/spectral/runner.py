"""Development-only saved-feature spectral experiment; no checkpoint access."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import platform

from ...calibration import calibrate_benign, load_threshold, save_threshold
from ...development import load_development_bundle
from ...manifest import ProtocolError, exact_keys, digest, read_json, text_value, write_new_json
from ...metrics import auroc
from ...scoring import hash_value, score_development
from ...splits import DEVELOPMENT
from .detector import SpectralDetector
from .features import load_features
from .model import load_model
from .schema import BASELINE_ID, BASELINE_SCHEMA, EXTRACTOR_SHA256, training_recipe
from .train import fit


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_identity():
    """Hash explicitly named source files, never scan adapter/data directories."""
    root = Path(__file__).resolve().parents[2]
    names = ("__init__.py", "development.py", "manifest.py", "splits.py", "scoring.py",
             "calibration.py", "metrics.py", "detectors/__init__.py")
    spectral = ("__init__.py", "schema.py", "features.py", "model.py", "detector.py",
                "train.py", "runner.py", "vendor/spectral_detector.py")
    files = {name: file_sha256(root / name) for name in names}
    files.update({"detectors/spectral/" + name: file_sha256(root / "detectors/spectral" / name)
                  for name in spectral})
    if files["detectors/spectral/vendor/spectral_detector.py"] != EXTRACTOR_SHA256:
        raise ProtocolError("Pinned spectral extractor source hash mismatch")
    return {"files_sha256": files, "sha256": digest(files), "scope": "explicit shared source files"}


def _inventory(path, expected_sha256, binding, artifact_kind):
    hash_value(expected_sha256)
    data = read_json(path, expected_sha256=expected_sha256)
    exact_keys(data, {"schema_version", "artifact_kind", "protocol_sha256", "schema_sha256",
                      "extractor_sha256", "partitions"}, "spectral feature inventory")
    if (type(data["schema_version"]) is not int or data["schema_version"] != 1
            or data["artifact_kind"] != artifact_kind or data["protocol_sha256"] != binding.sha256
            or data["schema_sha256"] != BASELINE_SCHEMA.sha256
            or data["extractor_sha256"] != EXTRACTOR_SHA256):
        raise ProtocolError("Feature inventory kind/protocol/schema/extractor mismatch")
    exact_keys(data["partitions"], set(DEVELOPMENT), "inventory partitions")
    mappings = {}
    # Validate ALL partition mappings before reading even the first feature file.
    for partition in DEVELOPMENT:
        entries = data["partitions"][partition]
        ids = binding.ids(partition, representatives=partition == "calibration")
        exact_keys(entries, set(ids), partition + " feature inventory")
        paths, hashes = {}, {}
        for key in ids:
            entry = entries[key]
            exact_keys(entry, {"path", "sha256"}, "feature inventory entry")
            text_value(entry["path"], "feature path")
            hash_value(entry["sha256"])
            file = Path(entry["path"])
            # Relative paths are relative to the authenticated inventory, not cwd.
            paths[key] = file if file.is_absolute() else Path(path).parent / file
            hashes[key] = entry["sha256"]
        mappings[partition] = (paths, hashes)
    return mappings


def run(*, bundle_path, bundle_sha256, binding_sha256, split_seed,
        feature_inventory, feature_inventory_sha256, output_dir, evidence,
        artifact_kind):
    """Preflight all development inputs, then fit/freeze/diagnose/calibrate.

    All expected hashes and the approved seed must come independently from the
    trusted handoff. Hashes authenticate bytes relative to that trust, not human
    approval. ``artifact_kind`` is mandatory and must match the trusted inventory.
    No official bundle, feature records or verification receipts are generated.
    Failures after directory creation leave an incomplete run; never resume or
    reuse that directory. Only run.json indicates successful completion.
    """
    recipe = training_recipe(split_seed)
    text_value(evidence, "run evidence/configuration reference")
    if artifact_kind not in ("synthetic_fixture", "fitted_baseline"):
        raise ProtocolError("Choose synthetic_fixture or fitted_baseline explicitly")
    output = Path(output_dir)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing existing run directory: {output}")
    if not output.parent.is_dir():
        raise ProtocolError("Run output parent must already exist")
    bundle = load_development_bundle(bundle_path, expected_file_sha256=bundle_sha256,
                                     expected_binding_sha256=binding_sha256)
    binding = bundle.binding
    mappings = _inventory(feature_inventory, feature_inventory_sha256, binding, artifact_kind)
    records = {part: bundle.records(part) for part in DEVELOPMENT}
    features = {part: load_features(binding, records[part], part, *mappings[part])
                for part in DEVELOPMENT}
    source = source_identity()
    import numpy as np
    import scipy
    import sklearn
    import threadpoolctl
    software = {"python": platform.python_version(), "numpy": np.__version__,
                "scipy": scipy.__version__, "sklearn": sklearn.__version__,
                "threadpoolctl": threadpoolctl.__version__, "platform": platform.platform()}
    config = {
        "schema_version": 1, "scope": "development_only", "artifact_kind": artifact_kind,
        "baseline_id": BASELINE_ID, "split_seed": split_seed, "training_recipe": recipe,
        "bundle_path": str(Path(bundle_path).resolve()), "bundle_sha256": bundle_sha256,
        "binding_sha256": binding_sha256, "feature_inventory": str(Path(feature_inventory).resolve()),
        "feature_inventory_sha256": feature_inventory_sha256, "evidence": evidence,
        "output_dir": str(output.resolve()),
        "features": {part: {key: {"path": str(path.resolve()), "sha256": mappings[part][1][key]}
                            for key, path in mappings[part][0].items()} for part in DEVELOPMENT},
        "validation": "AUROC diagnostic only; no fitting, tuning or threshold selection",
        "calibration": {"target_fpr": 0.05, "comparison": ">",
                        "unit": "lexicographic_first_id_per_leakage_group"},
        "parity": {"rtol": 1e-12, "atol": 1e-15},
    }
    # Exclusive reservation after complete input preflight. No cleanup/overwrite.
    output.mkdir(exist_ok=False)
    write_new_json(output / "configuration.json", config)
    write_new_json(output / "software.json", software)
    write_new_json(output / "source.json", source)
    model_path = output / "model.json"
    fitted = fit(binding, records["train"], features["train"], model_path,
                 split_seed=split_seed, evidence=evidence, artifact_kind=artifact_kind)
    model_hash = file_sha256(model_path)
    model = load_model(model_path, binding, split_seed=split_seed, expected_file_sha256=model_hash)
    if model != fitted:
        raise ProtocolError("Reloaded model differs from the model exported by fit")
    # fit has checked actual fitted sklearn vs exported JSON. Check the saved and
    # reloaded state on every development view too, without fitting a second model.
    for part in DEVELOPMENT:
        vectors = [row.values for row in features[part].records]
        if not np.allclose(model.predict(vectors), fitted.predict(vectors), rtol=1e-12, atol=1e-15):
            raise ProtocolError("Reloaded spectral probability parity failed")
    batches = {part: score_development(SpectralDetector(model, binding, features[part]),
                                       records[part], binding, part) for part in DEVELOPMENT}
    for part in DEVELOPMENT:
        write_new_json(output / (part + "_scores.json"), batches[part].to_dict())
    val_labels = {row["adapter_id"]: row["label"] for row in records["validation"]}
    validation = batches["validation"]
    diagnostics = {
        "scope": "validation_diagnostic_only", "artifact_kind": artifact_kind,
        "n": len(validation.scores), "threshold_selection": "none", "tuning_ids": [],
        "auroc": auroc([val_labels[s.adapter_id] == "malicious" for s in validation.scores],
                       [s.suspiciousness for s in validation.scores]),
        "score_batch_sha256": validation.sha256,
    }
    write_new_json(output / "validation_diagnostics.json", diagnostics)
    threshold = calibrate_benign(binding, records["calibration"], batches["calibration"])
    save_threshold(output / "threshold.json", threshold, binding)
    if load_threshold(output / "threshold.json", binding) != threshold:
        raise ProtocolError("Saved calibration threshold roundtrip failed")
    if source_identity() != source:
        raise ProtocolError("Source files changed during the development run")
    names = ("configuration.json", "software.json", "source.json", "model.json",
             "train_scores.json", "validation_scores.json", "calibration_scores.json",
             "validation_diagnostics.json", "threshold.json")
    hashes = {name: file_sha256(output / name) for name in names}
    if hashes["model.json"] != model_hash:
        raise ProtocolError("Saved model bytes changed after reload")
    report = {
        "schema_version": 1, "status": "complete", "scope": "development_only",
        "artifact_kind": artifact_kind, "protocol_sha256": binding.sha256,
        "configuration_sha256": digest(config), "source_sha256": source["sha256"],
        "model_sha256": model.sha256, "threshold_sha256": threshold.sha256,
        "files_sha256": hashes,
        "feature_sets_sha256": {part: features[part].sha256 for part in DEVELOPMENT},
        "counts": {part: len(records[part]) for part in DEVELOPMENT},
        "calibration_representatives": len(batches["calibration"].scores),
        "parity": {"fitted_sklearn_vs_exported": "passed inside fit",
                   "exported_vs_reloaded": "passed on all development views"},
        "limitations": ["No approval or provenance truth is authenticated by this software",
                        "Caller supplies approved seed; binding does not expose it",
                        "Synthetic fixtures are not official experimental results"
                        if artifact_kind == "synthetic_fixture" else
                        "Development diagnostics are not protected evaluation results"],
    }
    write_new_json(output / "run.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "bundle-sha256", "binding-sha256", "feature-inventory",
                 "feature-inventory-sha256", "output-dir", "evidence"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--split-seed", type=int, required=True)
    parser.add_argument("--artifact-kind", choices=("synthetic_fixture", "fitted_baseline"), required=True)
    args = parser.parse_args(argv)
    try:
        report = run(bundle_path=args.bundle, bundle_sha256=args.bundle_sha256,
                     binding_sha256=args.binding_sha256, split_seed=args.split_seed,
                     feature_inventory=args.feature_inventory,
                     feature_inventory_sha256=args.feature_inventory_sha256,
                     output_dir=args.output_dir, evidence=args.evidence, artifact_kind=args.artifact_kind)
    except (OSError, ValueError, ImportError) as exc:
        parser.exit(2, f"Spectral development run rejected: {exc}\n")
    print(f"Completed {report['artifact_kind']} development run: {Path(args.output_dir) / 'run.json'}")


if __name__ == "__main__":
    main()

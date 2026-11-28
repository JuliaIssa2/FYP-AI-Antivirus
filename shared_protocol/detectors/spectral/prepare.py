"""Prepare development-only 10D saved features from explicitly staged adapters."""

from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import platform

from exploratory import natour_spectral_smoke as checked
from ...development import load_development_bundle
from ...manifest import ProtocolError, canonical_json, write_new_json
from ...scoring import AdapterInput
from ...splits import DEVELOPMENT
from ..peftguard.converter import root_resolver
from .features import FeatureRecord, load_features, prepare_features
from .schema import BASELINE_SCHEMA, EXTRACTOR_SHA256, LEGACY_FEATURE_NAMES


def software_versions():
    result = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("numpy", "torch", "safetensors"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def source_hashes():
    extractor = Path(__file__).parent / "vendor/spectral_detector.py"
    result = {"prepare_sha256": checked.sha256_file(__file__),
              "checked_extraction_sha256": checked.sha256_file(checked.__file__),
              "extractor_sha256": checked.sha256_file(extractor)}
    if result["extractor_sha256"] != EXTRACTOR_SHA256:
        raise ProtocolError("Pinned spectral extractor source hash mismatch")
    return result


def run(*, bundle_path, bundle_sha256, binding_sha256, adapter_root, output_dir,
        artifact_kind):
    """Publish inventory.json last, after all extraction and saved-file checks.

    Expected bundle/binding hashes require an independently trusted handoff.
    Only explicit neutral-ID checkpoint paths are resolved; unrelated staging
    files are neither scanned nor read. A failed run may leave partial receipts
    and features, but never a completed inventory. Use a new directory to retry.
    Run in a fresh CPU process; no downloads, casting, fitting or approvals occur.
    """
    if artifact_kind not in ("fitted_baseline", "synthetic_fixture"):
        raise ProtocolError("Choose fitted_baseline or synthetic_fixture explicitly")
    output = Path(output_dir)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing existing preparation directory: {output}")
    if not output.parent.is_dir():
        raise ProtocolError("Preparation output parent must already exist")
    bundle = load_development_bundle(bundle_path, expected_file_sha256=bundle_sha256,
                                     expected_binding_sha256=binding_sha256)
    binding = bundle.binding
    records = {part: bundle.records(part) for part in DEVELOPMENT}
    resolver = root_resolver(adapter_root, restricted=True)
    selected = {}
    # Complete membership/path/hash preflight before importing the extractor or
    # creating outputs. In particular, do not require nonrepresentative files.
    for part in DEVELOPMENT:
        ids = binding.ids(part, representatives=part == "calibration")
        by_id = {row["adapter_id"]: row for row in records[part]}
        selected[part] = []
        for key in ids:
            row = by_id[key]
            adapter = AdapterInput(key, row["path_or_source"], row["source_revision"], row["sha256"],
                                   row["base_model"], row["lora_rank"], row["lora_alpha"],
                                   tuple(sorted(row["target_modules"])))
            path = resolver(adapter)
            if not path.is_file():
                raise ProtocolError(f"{key}: missing staged regular checkpoint")
            if checked.sha256_file(path) != row["sha256"]:
                raise ProtocolError(f"{key}: checkpoint SHA256 mismatch before extraction")
            selected[part].append((row, path))
    source = source_hashes()
    checked.prepare_cpu()
    checked.checked_extractor()
    software = software_versions()
    output.mkdir(exist_ok=False)
    (output / "receipts").mkdir()
    inventory = {"schema_version": 1, "artifact_kind": artifact_kind,
                 "protocol_sha256": binding.sha256, "schema_sha256": BASELINE_SCHEMA.sha256,
                 "extractor_sha256": EXTRACTOR_SHA256, "partitions": {}}
    receipts = {}
    for part in DEVELOPMENT:
        (output / part).mkdir()
        feature_records, entries = [], {}
        for row, path in selected[part]:
            validation, values = checked.extract_checked(path, row["sha256"])
            # The checked implementation validates F32/F64 factors and hashes
            # before parsing and after extraction. Retain its actual findings.
            if (validation.get("sha256") != row["sha256"]
                    or validation.get("hash_matches_manifest") is not True
                    or validation.get("keys_dimensions_dtypes_finite_passed") is not True
                    or not validation.get("tensors")
                    or any(t.get("dtype") not in ("F32", "F64") for t in validation["tensors"])):
                raise ProtocolError("Extraction lacks supported, verified floating-point factors")
            if len(values) != 10 or checked.sha256_file(path) != row["sha256"]:
                raise ProtocolError("Invalid feature count or checkpoint changed after extraction")
            receipt = {
                "schema_version": 1, "artifact_kind": artifact_kind, "scope": "development_only",
                "adapter_id": row["adapter_id"], "partition": part,
                "checkpoint_sha256": row["sha256"], "source_revision": row["source_revision"],
                "source_locator": row["path_or_source"], "staged_path": str(path.resolve()),
                "bundle_sha256": bundle_sha256, "protocol_sha256": binding.sha256,
                "layer": 20, "projections": ["q_proj", "v_proj"],
                "feature_names": list(LEGACY_FEATURE_NAMES), "schema_sha256": BASELINE_SCHEMA.sha256,
                "extractor_sha256": EXTRACTOR_SHA256, "scaling": "unscaled B @ A",
                "values": values, "checkpoint_validation": validation, "software": software,
                "source": source, "execution": {"device": "cpu", "torch_threads": 1,
                                                "deterministic_algorithms": True},
                "verification": "Automated in-run extraction checks; no human approval asserted",
                "limitations": "Does not establish provenance truth, base identity, label validity or approval",
            }
            receipt_path = output / "receipts" / (row["adapter_id"] + ".json")
            write_new_json(receipt_path, receipt)
            receipt_hash = checked.sha256_file(receipt_path)
            receipts[receipt_path] = receipt_hash
            feature = FeatureRecord(
                row["adapter_id"], row["sha256"], row["source_revision"], BASELINE_SCHEMA.sha256,
                EXTRACTOR_SHA256, tuple(values), receipt_hash,
                "Automated checked spectral extraction (no human verification)",
                f"receipts/{receipt_path.name}; SHA256={receipt_hash}; automated checks only",
            )
            feature_records.append(feature)
            feature_path = output / part / (row["adapter_id"] + ".json")
            write_new_json(feature_path, feature.to_dict())
            entries[row["adapter_id"]] = {"path": feature_path.relative_to(output).as_posix(),
                                           "sha256": checked.sha256_file(feature_path)}
        prepare_features(binding, records[part], part, feature_records)
        inventory["partitions"][part] = entries
    for part in DEVELOPMENT:
        entries = inventory["partitions"][part]
        load_features(binding, records[part], part,
                      {key: output / entry["path"] for key, entry in entries.items()},
                      {key: entry["sha256"] for key, entry in entries.items()})
    if source_hashes() != source or any(checked.sha256_file(p) != h for p, h in receipts.items()):
        raise ProtocolError("Extraction source or receipt bytes changed before publication")
    inventory_path = output / "inventory.json"
    write_new_json(inventory_path, inventory)
    return {"inventory_path": str(inventory_path.resolve()),
            "inventory_sha256": checked.sha256_file(inventory_path), "artifact_kind": artifact_kind,
            "counts": {part: len(selected[part]) for part in DEVELOPMENT}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "bundle-sha256", "binding-sha256", "adapter-root", "output-dir"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--artifact-kind", choices=("fitted_baseline", "synthetic_fixture"), required=True)
    args = parser.parse_args(argv)
    try:
        receipt = run(bundle_path=args.bundle, bundle_sha256=args.bundle_sha256,
                      binding_sha256=args.binding_sha256, adapter_root=args.adapter_root,
                      output_dir=args.output_dir, artifact_kind=args.artifact_kind)
    except (OSError, ValueError, ImportError) as exc:
        parser.exit(2, f"Spectral feature preparation rejected: {exc}\n")
    print(canonical_json(receipt))


if __name__ == "__main__":
    main()

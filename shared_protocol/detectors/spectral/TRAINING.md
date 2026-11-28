# Fixed 10D shared training

`train.fit` fits the original layer-20 Q/V recipe on complete, verified shared
train records and an existing train `FeatureSet`. It does not read checkpoints,
create splits, tune settings, calibrate thresholds, or load protected records.

```python
from shared_protocol.detectors.spectral import fit, load_model

# Supplied separately through the trusted development handoff:
# binding, train_records, train_features, approved_split_seed, run_reference.
# train_features comes from the existing prepare_features/load_features API.
model = fit(
    binding, train_records, train_features, "new_run/spectral_model.json",
    split_seed=approved_split_seed,
    evidence=run_reference,
    artifact_kind="fitted_baseline",
)
```

Create the output parent beforehand. A successful call returns a
`FrozenSpectralModel` and saves it through the existing exclusive-write API.
Existing files, including identical artifacts, are refused. Retain the actual
saved file SHA256 independently; `load_model` requires that trusted checksum,
the binding, and the explicit split seed. `model.sha256` is the internal model
digest, not the saved file checksum.

The binding does not expose its committed policy seed. The caller must obtain
the correct seed from the approved configuration; this API cannot independently
recover it or authenticate approval. `evidence` identifies the caller's actual
run/configuration reference. Saved provenance explicitly describes automated
in-run checks, includes the trainer source hash, and claims no human verification.
Use `artifact_kind="synthetic_fixture"` for synthetic data. Synthetic outputs do
not establish official performance or verify the real development population.

Both labels must occur in train. Records are canonicalized by ID; features must
match the complete canonical view, checkpoint identities, schema and extractor.
The fixed scaler and classifier see train only. Nonconvergence, invalid state,
or failed sklearn/exported-model probability parity prevent successful saving.
No fitted estimators are returned for later mutation.

After fitting, use the existing `SpectralDetector` and `score_development` APIs
with a separate verified feature view for each permitted partition. Freeze the
model before `calibrate_benign` on the benign-only calibration view. Validation
is diagnostic for this fixed recipe. Calibration is never a fitting input.

Synthetic verification (from the repository root in the existing environment):

```text
/home/julia/fyp-oneclass-venv/bin/python -B -m unittest shared_protocol.tests.test_spectral shared_protocol.tests.test_spectral_training -v
/home/julia/fyp-oneclass-venv/bin/python -B -m unittest discover -s shared_protocol/tests -v
```

Official execution still needs the custodian's verified development handoff,
approved seed/configuration, and authorized saved features. This module does not
create a bundle or resolve the outstanding population/provenance decisions.

## Development experiment runner

The runner consumes a custodian-approved development bundle and an independently
authenticated saved-feature inventory. It never builds a bundle, downloads
artifacts, reads checkpoints, or loads protected records. Review the source and
obtain all trusted hashes and the approved split seed independently before a real
run. Matching checksums alone do not prove approval or the truth of provenance.

```text
/home/julia/fyp-oneclass-venv/bin/python -B -m shared_protocol.detectors.spectral.runner \
  --bundle /approved/development.json \
  --bundle-sha256 <independently-trusted-bundle-file-sha256> \
  --binding-sha256 <independently-trusted-binding-sha256> \
  --split-seed <approved-split-seed> \
  --feature-inventory /approved/spectral_inventory.json \
  --feature-inventory-sha256 <independently-trusted-inventory-file-sha256> \
  --output-dir /runs/new-spectral-run \
  --evidence <actual-approved-configuration-or-run-reference> \
  --artifact-kind fitted_baseline
```

Use `--artifact-kind synthetic_fixture` for synthetic inputs. The kind must match
the authenticated inventory; no automatic inference or promotion is performed.
The approved split seed is a separate required input because the development
binding does not expose it. No real run is authorized by the example command.

The inventory JSON has exactly these fields (the paths/IDs below are explanatory
placeholders, not an official inventory):

```text
{
  "schema_version": 1,
  "artifact_kind": "synthetic_fixture" OR "fitted_baseline",
  "protocol_sha256": <trusted binding fingerprint>,
  "schema_sha256": <BASELINE_SCHEMA.sha256>,
  "extractor_sha256": <EXTRACTOR_SHA256>,
  "partitions": {
    "train": {<each train ID>: {"path": <feature JSON path>, "sha256": <trusted file SHA256>}},
    "validation": {<each validation ID>: {"path": <feature JSON path>, "sha256": <trusted file SHA256>}},
    "calibration": {<each representative ID>: {"path": <feature JSON path>, "sha256": <trusted file SHA256>}}
  }
}
```

Each feature JSON must use the existing `FeatureRecord` schema. Calibration maps
exactly the lexicographically first ID per leakage group; the bundle still holds
the complete benign calibration view. Missing/extra IDs, other partition keys,
incorrect hashes, unknown schemas, and kind mismatches fail before fitting.
Paths are explicit; relative paths resolve against the inventory's directory.
No directory scans, reconstruction of missing features, or checkpoint fallback
are provided. Keep all inputs in trusted, immutable storage during execution.

Output parents must exist and the run directory must not exist, even if empty.
All JSON writes use exclusive creation. Outputs are:

- `configuration.json`: exact input paths/trust hashes, recipe, seed, kind and settings.
- `software.json`, `source.json`: actual versions and hashes of explicitly named source files.
- `model.json`: the existing frozen-model format, reloaded with its file SHA256.
- `train_scores.json`, `validation_scores.json`, `calibration_scores.json`: shared score batches.
- `validation_diagnostics.json`: diagnostic AUROC only, with no model/threshold selection.
- `threshold.json`: existing benign-only 5% conformal threshold, roundtrip verified.
- `run.json`: completion report and SHA256 inventory of all other outputs.

The unchanged fitter verifies actual fitted sklearn probabilities against the
exported state. The runner additionally checks exported/reloaded probabilities
on all three development views. Validation and calibration never reach fitting.
The success report records those distinct checks. Calibration follows model
freeze and the existing strict `score > threshold` decision rule, including its
infinite threshold for fewer than 19 independent calibration representatives.

`run.json` is written last; an exception can leave an incomplete directory with
earlier artifacts. Do not resume, repair or reuse it. Retain successful run.json's
file hash independently; a report cannot include its own file hash. Synthetic
results demonstrate pipeline operation and do not establish official performance.

Additional synthetic end-to-end verification:

```text
/home/julia/fyp-oneclass-venv/bin/python -B -m unittest shared_protocol.tests.test_spectral_runner -v
```

## Prepare features from authorized staged checkpoints

Run in a fresh WSL/CPU process from the repository root. The example is for a
later authorized handoff; it does not authorize real extraction now. All paths
must be usable inside WSL. No network access or dependency installation occurs.

```bash
/home/julia/fyp-oneclass-venv/bin/python -B -m shared_protocol.detectors.spectral.prepare \
  --bundle "$BUNDLE" --bundle-sha256 "$BUNDLE_SHA256" \
  --binding-sha256 "$BINDING_SHA256" --adapter-root "$ADAPTER_ROOT" \
  --output-dir "$NEW_FEATURE_DIRECTORY" --artifact-kind fitted_baseline
```

Required inputs are the custodian-approved development bundle, independently
trusted bundle file and binding SHA256 values, authorized staged adapter root,
and a new output directory whose parent exists. The artifact kind is explicit:
use `synthetic_fixture` for synthetic data. There is no mock-extraction CLI mode,
no automatic eligibility promotion and no download fallback.

Staging uses `<ADAPTER_ROOT>/<adapter_id>/adapter_model.safetensors`. The command
selects every train and validation adapter and only the binding's calibration
representatives. Nonrepresentative calibration files are not required. Restricted
resolution rejects symlinks, path escapes and unsafe IDs. Missing selected files
fail. Unmapped extra files are ignored without scanning or opening them; extra or
unsupported tensors inside a selected checkpoint are rejected by the inspector.

All selected checkpoint byte hashes are checked before extractor startup. The
existing checked extractor hashes again before parsing and after extraction; the
preparation command also checks after its return. It preserves layer 20, Q/V,
the pinned source hash, feature order and original unscaled equations. Only
F32/F64 factors are supported. F16/BF16 and integer factors fail without casting.
Torch, NumPy and safetensors must already be installed in the extraction runtime.

```text
NEW_FEATURE_DIRECTORY/
  receipts/<adapter_id>.json
  train/<train_id>.json
  validation/<validation_id>.json
  calibration/<representative_id>.json
  inventory.json
```

Receipts record authorized identities, source revision, actual checkpoint
verification results/tensor dtypes, extraction settings, values, software package
versions and preparation/checked-extraction/extractor source hashes. They describe
automated checks, not a human verification or approval. They do not establish
historical provenance, base-model equivalence, label validity, poisoning success,
or independent population separation. Those remain custodian responsibilities.

Each strict FeatureRecord points to its receipt's actual file SHA256. The command
reloads the saved feature files through the existing strict loader and checks
receipt/source stability before exclusively writing `inventory.json` last. Its
schema is the runner inventory documented above, with relative feature paths and
actual feature file checksums. A failed run can leave partial files, but no
completed inventory. Never resume or reuse a failed directory.

The command prints the inventory path, file SHA256, kind and partition counts.
That checksum is a generated integrity receipt, not independent authorization.
The custodian must review the input authorization and extraction evidence, verify
the receipts/features/inventory, retain the final inventory checksum independently,
and supply it through a trusted channel. Do not compute an expected hash from an
unreviewed received inventory and call it trusted. Keep staged inputs and released
features immutable. No official bundle or approval is generated by preparation.

After that release, launch the existing runner with the independently retained
inventory checksum, approved seed and actual run/configuration reference:

```bash
/home/julia/fyp-oneclass-venv/bin/python -B -m shared_protocol.detectors.spectral.runner \
  --bundle "$BUNDLE" --bundle-sha256 "$BUNDLE_SHA256" \
  --binding-sha256 "$BINDING_SHA256" --split-seed "$APPROVED_SPLIT_SEED" \
  --feature-inventory "$NEW_FEATURE_DIRECTORY/inventory.json" \
  --feature-inventory-sha256 "$TRUSTED_INVENTORY_SHA256" \
  --output-dir "$NEW_RUN_DIRECTORY" --evidence "$RUN_CONFIGURATION_REFERENCE" \
  --artifact-kind fitted_baseline
```

Synthetic bridge tests use controlled extraction mocks when Torch is absent and
still exercise real bundle/hash/path checks and actual sklearn training. They
do not verify the spectral mathematics or real Torch execution. A separate
conditional test invokes the unchanged vendor extractor on small synthetic
safetensors in an isolated process; it is skipped explicitly without Torch.
The tensor-inspection tests reject actual F16/BF16 safetensors without Torch.

```text
/home/julia/fyp-oneclass-venv/bin/python -B -m unittest shared_protocol.tests.test_spectral_prepare -v
```

"""Train the fixed layer-20 Q/V baseline on an authorized saved-feature view.

No checkpoint loading, split creation, tuning, calibration or assessment occurs
here. The caller supplies the approved split seed: ProtocolBinding commits to
the policy but does not expose its seed or authenticate an approval.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Sequence
import warnings

from ...manifest import ProtocolError, canonical_json, text_value
from ...scoring import ProtocolBinding, verify_records
from .features import FeatureRecord, FeatureSet, prepare_features
from .model import FrozenSpectralModel, export_fitted_model, save_model
from .schema import training_recipe


def fit(binding: ProtocolBinding, train_records: Sequence[dict], train_features: FeatureSet,
        output_path: str | Path, *, split_seed: int, evidence: str,
        artifact_kind: str = "fitted_baseline") -> FrozenSpectralModel:
    """Fit, verify JSON inference parity, exclusively save, and return the model.

    ``evidence`` is a caller-supplied run/configuration reference, not a human
    verification receipt. The saved verification describes automated checks in
    this invocation and pins this trainer's source. Use ``synthetic_fixture``
    for synthetic inputs; a successful run never grants official data eligibility.
    Estimators and labels see only the complete verified train partition. Input
    record order is canonicalized by ID; the FeatureSet must already be canonical.
    Output parent directories must exist. Existing outputs are never replaced.
    """
    if not isinstance(binding, ProtocolBinding):
        raise ProtocolError("Expected a verified ProtocolBinding")
    recipe = training_recipe(split_seed)
    text_value(evidence, "fitting evidence/run reference")
    if artifact_kind not in ("fitted_baseline", "synthetic_fixture"):
        raise ProtocolError("Explicit fitted_baseline or synthetic_fixture required")
    if not isinstance(train_features, FeatureSet) or train_features.partition != "train":
        raise ProtocolError("Fitting accepts train features only")
    rows = verify_records(binding, train_records, "train")
    # Rebuild against verified records, not just the feature view's own hashes.
    # This also checks every allowed input locator/config and the exact ID order.
    checked = prepare_features(binding, rows, "train", [
        FeatureRecord.from_dict(row.to_dict()) for row in train_features.records
    ])
    if checked != train_features:
        raise ProtocolError("Training FeatureSet differs from the complete verified train view")
    if {row["label"] for row in rows} != {"benign", "malicious"}:
        raise ProtocolError("Spectral training requires both benign and malicious classes")
    output_path = Path(output_path)
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"Refusing existing model output: {output_path}")
    if not output_path.parent.is_dir():
        raise ProtocolError("Model output parent directory must already exist")

    # Keep importing the spectral package dependency-light for saved-state users.
    import numpy as np
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    x = np.asarray([row.values for row in checked.records], dtype=np.float64)
    y = np.asarray([int(row["label"] == "malicious") for row in rows], dtype=np.int64)
    scaler = StandardScaler(**recipe["scaler"])
    classifier = LogisticRegression(**recipe["classifier"])
    try:
        with warnings.catch_warnings(), threadpool_limits(limits=1):
            warnings.simplefilter("error", ConvergenceWarning)
            classifier.fit(scaler.fit_transform(x), y)
            if classifier.classes_.tolist() != [0, 1]:
                raise ProtocolError("Expected classifier classes [0=benign, 1=malicious]")
            if np.any(classifier.n_iter_ >= recipe["classifier"]["max_iter"]):
                raise ProtocolError("Spectral classifier reached its iteration limit")
            expected = classifier.predict_proba(scaler.transform(x))[:, 1]
            run_evidence = canonical_json({
                "caller_run_reference": evidence,
                "checks": "Actual train-only fit in this invocation; fixed recipe; classes [0,1]; "
                          "convergence checked; JSON inference parity required before saving",
                "trainer_sha256": hashlib.sha256(
                    Path(__file__).read_text(encoding="utf-8").encode("utf-8")).hexdigest(),
                "protocol_sha256": binding.sha256,
                "train_features_sha256": checked.sha256,
            })
            model = export_fitted_model(
                scaler, classifier, binding, rows, checked, split_seed=split_seed,
                verified_by="Automated in-run spectral fitting checks (no human verification)",
                evidence=run_evidence, artifact_kind=artifact_kind,
            )
            actual = np.asarray(model.predict(x.tolist()), dtype=np.float64)
            if (actual.shape != expected.shape or not np.isfinite(expected).all()
                    or not np.isfinite(actual).all() or np.any(expected < 0) or np.any(expected > 1)
                    or np.any(actual < 0) or np.any(actual > 1)
                    or not np.allclose(actual, expected, rtol=1e-12, atol=1e-15)):
                raise ProtocolError("Exported spectral model probability parity failed")
    except ConvergenceWarning as exc:
        raise ProtocolError("Spectral classifier did not converge; model not saved") from exc
    except ProtocolError:
        raise
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        raise ProtocolError("Spectral fitting/export failed; model not saved") from exc
    save_model(output_path, model, binding)
    return model

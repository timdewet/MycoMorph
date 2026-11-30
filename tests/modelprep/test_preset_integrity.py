"""Integrity and loadability of the bundled classifier presets.

Each June preset's sidecar (``<name>_best_model.json``) records the sha256 of
the checked-in weights, so a corrupted or accidentally replaced ``.pth`` fails
CI. The sidecar also carries the description of what the model was trained on.

The 2026-11 presets are manifests (``<name>.json``, see
``mycomorph.core.quality_model``) of 3 ResNet18 members whose weights are not
in the repository. Their manifests are checked here; the weights only when
they can be found (``$MYCOMORPH_MODELS_DIR``), and then against the SHA-256 the
manifest records.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

PRESETS = ("mtb-2026-06", "msm-2026-06")
ENSEMBLE_PRESETS = {"mtb-2026-11": 64, "msm-2026-11": 128}  # name: crop size
DESCRIPTION_FIELDS = ("organism", "summary", "training_data", "imaging", "labels",
                      "training", "performance", "intended_use", "label_criteria")


def _models_dir() -> Path:
    import mycomorph.core.cell_quality_classifier as m
    return Path(m.__file__).parent / "models"


def test_bundled_presets_are_exactly_the_expected_set():
    from mycomorph.core.api import PRESET_MODELS
    from mycomorph.modelprep.core.cli import list_preset_models

    assert set(PRESET_MODELS) == set(PRESETS) | set(ENSEMBLE_PRESETS)
    assert set(list_preset_models()) == set(PRESETS) | set(ENSEMBLE_PRESETS)
    assert sorted(p.name for p in _models_dir().glob("*.pth")) == sorted(
        f"{n}_best_model.pth" for n in PRESETS)


@pytest.mark.parametrize("name", PRESETS)
def test_sidecar_sha_matches(name):
    models = _models_dir()
    pth = models / f"{name}_best_model.pth"
    sidecar = models / f"{name}_best_model.json"
    assert pth.exists(), f"missing bundled preset: {pth}"
    assert sidecar.exists(), f"missing preset sidecar: {sidecar}"
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    assert meta["name"] == name and meta["file"] == pth.name
    sha = hashlib.sha256(pth.read_bytes()).hexdigest()
    assert sha == meta["sha256"], (
        f"bundled {pth.name} no longer matches its recorded sha256: "
        "the preset was replaced or corrupted, or the sidecar is stale."
    )


@pytest.mark.parametrize("name", PRESETS)
def test_sidecar_describes_training(name):
    meta = json.loads((_models_dir() / f"{name}_best_model.json").read_text(encoding="utf-8"))
    missing = [f for f in DESCRIPTION_FIELDS if not str(meta.get(f, "")).strip()]
    assert not missing, f"{name} sidecar lacks: {missing}"


@pytest.mark.parametrize("name", PRESETS)
def test_preset_loads_and_runs(name):
    import numpy as np

    from mycomorph.core.cell_quality_classifier import (
        CROP_SIZE, NUM_CLASSES, CellQualityClassifier,
    )
    from mycomorph.modelprep.core.cli import resolve_classifier_preset

    p = resolve_classifier_preset(name)
    clf = CellQualityClassifier(str(p), in_channels=3, device="cpu")
    _idx, probs = clf.predict_batch(
        np.zeros((2, 3, CROP_SIZE, CROP_SIZE), dtype=np.float32)
    )
    assert probs.shape == (2, NUM_CLASSES)


@pytest.mark.parametrize("name,crop_size", sorted(ENSEMBLE_PRESETS.items()))
def test_ensemble_manifest(name, crop_size):
    from mycomorph.core.api import PRESET_MODELS
    from mycomorph.core.quality_model import MANIFEST_FORMAT, is_manifest

    path = _models_dir() / f"{name}.json"
    assert PRESET_MODELS[name] == path and is_manifest(path)
    meta = json.loads(path.read_text(encoding="utf-8"))
    assert meta["format"] == MANIFEST_FORMAT and meta["name"] == name
    assert (meta["architecture"], meta["crop_size"], meta["input_size"], meta["tta"]) == (
        "resnet18", crop_size, 128, "dihedral8")
    assert [m["seed"] for m in meta["members"]] == [42, 43, 44]
    assert [m["file"] for m in meta["members"]] == [f"{name}_seed{s}.pth" for s in (42, 43, 44)]
    assert all(len(m["sha256"]) == 64 for m in meta["members"])
    release = "https://github.com/timdewet/MycoMorph/releases/download/models-2026-11/"
    assert [m["url"] for m in meta["members"]] == [release + m["file"] for m in meta["members"]]
    assert meta["weights_url"].endswith("/releases/tag/models-2026-11")
    assert "decision_threshold" not in meta   # removed at P(bad) >= 0.5
    missing = [f for f in DESCRIPTION_FIELDS if not str(meta.get(f, "")).strip()]
    assert not missing, f"{name} manifest lacks: {missing}"


@pytest.mark.parametrize("name", sorted(ENSEMBLE_PRESETS))
def test_ensemble_preset_loads_and_runs(name):
    import numpy as np

    from mycomorph.core.api import resolve_classifier_preset
    from mycomorph.core.quality_model import MissingModelWeights, QualityModel

    # Downloads are off in tests (tests/conftest.py), so this runs only where
    # the weights already are, e.g. with MYCOMORPH_MODELS_DIR set.
    try:
        model = QualityModel(resolve_classifier_preset(name), device="cpu")
    except MissingModelWeights:
        pytest.skip(f"{name} weights not available here (set MYCOMORPH_MODELS_DIR)")
    assert len(model.models) == 3
    _idx, probs = model.predict_batch(np.zeros((2, 3, 128, 128), dtype=np.float32))
    assert probs.shape == (2, 2)


def test_models_and_doctor_report_missing_weights():
    from typer.testing import CliRunner

    from mycomorph.modelprep.core.cli import app

    out = CliRunner().invoke(app, ["models"]).output
    assert "msm-2026-11" in out and "not downloaded yet" in out
    assert "download on first use" in out
    out = CliRunner().invoke(app, ["doctor"]).output
    assert "msm-2026-11: integrity weights not downloaded yet" in out
    assert "msm-2026-06: integrity OK" in out

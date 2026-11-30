"""Quality models beyond the frozen June CNN (``mycomorph.core.quality_model``).

Covers the frozen ResNet18 definition, model specs and manifests, the
ensemble + flip/rotation prediction, and that Classify's crops for these models
are the HDF5 crops they were trained on.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from mycomorph.core import quality_model as qm  # noqa: E402
from mycomorph.core.cell_quality_classifier import CellQualityClassifier  # noqa: E402

RESNET18_GOLDEN_SHA = "a2777e7d15818307ea9da73097ba37f0dbdaaacbd3a43aa9fbf1cea809c6b272"


@pytest.fixture(autouse=True)
def no_imagenet_download(monkeypatch):
    """Training builds start from ImageNet weights; tests use a random ResNet18
    instead of reading (or downloading) the real ones."""
    import torchvision

    monkeypatch.setattr(qm, "_imagenet_resnet18_state",
                        lambda: torchvision.models.resnet18(weights=None).state_dict())


@pytest.fixture(autouse=True)
def isolated_models_dir(tmp_path_factory, monkeypatch):
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv(qm.MODELS_DIR_ENV, raising=False)
    return home


def _save_resnet(path: Path, seed: int, **cfg) -> Path:
    torch.manual_seed(seed)
    net = qm.build_resnet18()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), path)
    if cfg:
        (path.parent / "training_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return path


def _crops(n=5, size=128, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.random((n, 3, size, size), dtype=np.float32)
    x[:, 1] = (x[:, 1] > 0.5).astype(np.float32)
    x[:, 2] = rng.random((n, 1, 1), dtype=np.float32)
    return x


# ── frozen definition ────────────────────────────────────────────────────────

def test_frozen_resnet18_definition_matches_golden():
    text = Path(qm.__file__).read_text(encoding="utf-8")
    i = text.index("# ── BEGIN SHARED RESNET18 DEFINITION ─")
    j = text.index("# ── END SHARED RESNET18 DEFINITION ─", i)
    sha = hashlib.sha256(text[i:j].encode("utf-8")).hexdigest()
    assert sha == RESNET18_GOLDEN_SHA, (
        f"The frozen ResNet18 definition changed (now {sha}). Every saved ResNet18 "
        f".pth, including the 2026-11 presets, depends on it. Revert it, or for a "
        f"deliberate format change update RESNET18_GOLDEN_SHA."
    )


def test_resnet18_state_dict_layout():
    sd = qm.build_resnet18().state_dict()
    assert sd["net.conv1.weight"].shape == (64, 5, 7, 7)
    assert sd["net.fc.1.weight"].shape == (2, 512)
    assert torch.equal(sd["mean"].flatten(), torch.tensor([0.485, 0.456, 0.406]))
    # Extra conv1 channels (mask, area) start at zero when built for training.
    w = qm.build_resnet18(imagenet_weights=True).net.conv1.weight
    assert torch.count_nonzero(w[:, 3:]) == 0


# ── specs ────────────────────────────────────────────────────────────────────

def test_plain_pth_is_the_legacy_cnn(tmp_path):
    pth = tmp_path / "m.pth"
    torch.save(qm.build_network("cnn").state_dict(), pth)
    spec = qm.load_model_spec(pth)
    assert spec.is_legacy and spec.architecture == "cnn"
    assert (spec.crop_size, spec.input_size, spec.tta) == (64, 64, "none")


def test_legacy_predictions_unchanged():
    from mycomorph.core.api import resolve_classifier_preset

    pth = resolve_classifier_preset("msm-2026-06")
    x = _crops(6, 64)
    want = CellQualityClassifier(str(pth), 3, device="cpu").predict_batch(x)
    got = qm.QualityModel(pth, device="cpu").predict_batch(x)
    assert np.array_equal(want[0], got[0]) and np.array_equal(want[1], got[1])


def test_resnet_run_folder_spec(tmp_path):
    _save_resnet(tmp_path / "run" / "best_model.pth", 0,
                 architecture="resnet18", input_size=128, crop_size=64, decision_threshold=0.4)
    spec = qm.load_model_spec(tmp_path / "run")
    assert not spec.is_legacy
    assert (spec.architecture, spec.crop_size, spec.input_size) == ("resnet18", 64, 128)
    assert spec.decision_threshold == pytest.approx(0.4)


def test_manifest_members_found_and_checked(tmp_path, isolated_models_dir, monkeypatch):
    run = tmp_path / "ens"
    members = [_save_resnet(run / f"seed{s}" / "best_model.pth", s) for s in (1, 2)]
    man = qm.write_manifest(run / "model.json", name="ens", architecture="resnet18",
                            members=members, crop_size=64, input_size=128)
    data = json.loads(man.read_text())
    assert [m["file"] for m in data["members"]] == ["seed1/best_model.pth", "seed2/best_model.pth"]
    assert qm.is_manifest(man) and qm.is_manifest(run)
    spec = qm.load_model_spec(run)
    assert spec.members == tuple(members) and spec.tta == "dihedral8"

    # A tampered member is refused.
    _save_resnet(members[1], 99)
    with pytest.raises(ValueError, match="SHA-256"):
        qm.QualityModel(spec, device="cpu")

    # Members missing next to the manifest are looked up in the search folders.
    lone = tmp_path / "lone" / "m.json"
    lone.parent.mkdir()
    lone.write_text(json.dumps({**data, "members": [{"file": "w.pth"}],
                                "weights_url": "https://example.org/w"}))
    with pytest.raises(qm.MissingModelWeights, match="w.pth.*example.org"):
        qm.load_model_spec(lone)
    extra = tmp_path / "extra"
    _save_resnet(extra / "w.pth", 3)
    monkeypatch.setenv(qm.MODELS_DIR_ENV, str(extra))
    assert qm.load_model_spec(lone).members == (extra / "w.pth",)
    monkeypatch.delenv(qm.MODELS_DIR_ENV)
    _save_resnet(isolated_models_dir / ".mycomorph" / "models" / "w.pth", 3)
    assert qm.load_model_spec(lone).members[0].parent.name == "models"


def test_bad_manifests_rejected(tmp_path):
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"name": "x"}))
    with pytest.raises(ValueError, match="manifest"):
        qm.load_model_spec(p)
    p.write_text(json.dumps({"format": qm.MANIFEST_FORMAT, "architecture": "vgg", "members": ["a"]}))
    with pytest.raises(ValueError, match="architecture"):
        qm.load_model_spec(p)


# ── prediction ───────────────────────────────────────────────────────────────

def test_ensemble_averages_members_and_flips(tmp_path):
    members = [_save_resnet(tmp_path / f"m{s}.pth", s) for s in (1, 2)]
    man = qm.write_manifest(tmp_path / "e.json", name="e", architecture="resnet18",
                            members=members, crop_size=128, input_size=128)
    model = qm.QualityModel(man, device="cpu")
    x = _crops(4)
    x[:, 0] *= 0.5  # predictions re-normalise phase to [0, 1], as in training

    nets = []
    for m in members:
        net = qm.build_resnet18()
        net.load_state_dict(torch.load(m, weights_only=True))
        nets.append(net.eval())
    xt = torch.from_numpy(x.copy())
    xt[:, 0] = (xt[:, 0] - xt[:, 0].amin((1, 2), keepdim=True)) / (
        xt[:, 0].amax((1, 2), keepdim=True) - xt[:, 0].amin((1, 2), keepdim=True))
    with torch.no_grad():
        want = np.mean([torch.softmax(net(torch.flip(torch.rot90(xt, k, (2, 3)), (3,)) if f
                                          else torch.rot90(xt, k, (2, 3))), 1)[:, 1].numpy()
                        for net in nets for k in range(4) for f in (False, True)], axis=0)
    p_bad = model.predict_p_bad(x)
    np.testing.assert_allclose(p_bad, want, rtol=0, atol=1e-6)
    idx, probs = model.predict_batch(x)
    np.testing.assert_allclose(probs.sum(1), 1.0, atol=1e-6)
    assert np.array_equal(idx, (p_bad > 0.5).astype(int))
    with pytest.raises(ValueError, match="128"):
        model.predict_p_bad(_crops(2, 64))


def test_cached_model_reused_and_invalidated(tmp_path):
    pth = _save_resnet(tmp_path / "r" / "best_model.pth", 0, architecture="resnet18")
    a, lock_a = qm.cached_quality_model(pth, device="cpu")
    b, _ = qm.cached_quality_model(pth, device="cpu")
    assert a is b
    import os
    st = pth.stat()
    os.utime(pth, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    c, _ = qm.cached_quality_model(pth, device="cpu")
    assert c is not a


# ── crops ────────────────────────────────────────────────────────────────────

def _segmented_tiff(path: Path) -> Path:
    from mycomorph.core.cellpose_pipeline import save_hyperstack

    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.zeros((1, 2, 96, 96), dtype=np.uint16)
    rng = np.random.default_rng(1)
    data[0, 0] = rng.integers(50, 4000, size=(96, 96), dtype=np.uint16)
    data[0, 1, 12:22, 10:40] = 1      # a rod
    data[0, 1, 50:70, 50:58] = 1      # an upright rod
    data[0, 1, 30:44, 70:84] = 1      # a blob
    save_hyperstack(data, path, "WT_GFP_rep1", ["fov_000"], ["Phase", "BinaryMask"], 13.8767)
    return path


@pytest.mark.parametrize("crop_size,input_size", [(128, 128), (64, 128), (32, 64)])
def test_classify_crops_equal_hdf5_crops(tmp_path, crop_size, input_size):
    """Classify cuts each cell exactly as Extract stores it and ModelPrep reads it."""
    from skimage.measure import label as sk_label

    from mycomorph.core.extract.api import ExtractOpts, extract_features_tiff
    from mycomorph.core.hyperstack import load_hyperstack
    from mycomorph.core.mask_index import label_index
    from mycomorph.modelprep.core.crops_h5 import HDF5CropsReader

    tiff = _segmented_tiff(tmp_path / "02_segment" / "A01.tif")
    out = tmp_path / "04_features" / "A01.parquet"
    extract_features_tiff(tiff, out, ExtractOpts(
        midline_features=False, refine_contour=False, save_csv=False, make_qc_plots=False,
        save_crops=True, crop_size=crop_size, crop_pad=10, mask_background=False,
        normalise_per_crop=True))
    h5 = out.with_name(out.stem + "__crops.h5")

    data = load_hyperstack(tiff)[0]
    fov = np.asarray(data)[0]
    mask = sk_label(fov[-1] > 0, connectivity=1).astype(np.int32)
    labels, areas, slices = label_index(mask)
    spec = qm.ModelSpec(source=tiff, architecture="resnet18", crop_size=crop_size,
                        input_size=input_size)
    ours = qm.model_crops(fov[:-1], mask, list(labels), 0, spec,
                          slices=list(slices), areas_px=list(areas))

    with HDF5CropsReader(h5) as reader:
        order = [list(reader._cell_labels).index(int(lbl)) for lbl in labels]
        theirs = reader.get_classifier_batch(order, size=input_size)
    assert ours.shape == theirs.shape == (3, 3, input_size, input_size)
    np.testing.assert_array_equal(ours, theirs)


def test_classify_and_filter_mask_with_manifest(tmp_path):
    from skimage.measure import label as sk_label

    from mycomorph.core.cell_quality_classifier import classify_and_filter_mask
    from mycomorph.core.hyperstack import load_hyperstack

    members = [_save_resnet(tmp_path / f"m{s}.pth", s) for s in (1, 2)]
    man = qm.write_manifest(tmp_path / "e.json", name="e", architecture="resnet18",
                            members=members, crop_size=64, input_size=128)
    fov = np.asarray(load_hyperstack(_segmented_tiff(tmp_path / "s.tif"))[0])[0]
    mask = sk_label(fov[-1] > 0, connectivity=1).astype(np.int32)

    filtered, report = classify_and_filter_mask(
        mask, fov[:-1], phase_channel=0, model_path=man, device="cpu", verbose=False)
    assert report["total_cells"] == 3
    assert report["kept"] + report["removed_cnn"] + report["removed_edge"] + report["removed_debris"] == 3
    assert set(report["details"]) == {1, 2, 3}
    assert all(cls in ("good", "bad") for cls, _ in report["details"].values())
    kept = set(np.unique(filtered[filtered > 0]).tolist())
    assert kept == {lbl for lbl, (cls, _) in report["details"].items() if cls == "good"}


# ── downloading weights ──────────────────────────────────────────────────────

def _remote_manifest(tmp_path, sha=None):
    """A manifest whose one member is only reachable by URL (file://)."""
    remote = _save_resnet(tmp_path / "remote" / "w.pth", 7)
    man = tmp_path / "pkg" / "m.json"
    man.parent.mkdir()
    man.write_text(json.dumps({
        "format": qm.MANIFEST_FORMAT, "name": "m", "architecture": "resnet18",
        "crop_size": 128, "input_size": 128, "tta": "none",
        "members": [{"file": "m_seed7.pth", "sha256": sha or qm.sha256_file(remote),
                     "url": remote.as_uri()}],
        "weights_url": "https://example.org/release",
    }))
    return man, remote


def test_missing_weights_download_on_first_use(tmp_path, isolated_models_dir, monkeypatch):
    from mycomorph.core.api import fetch_model_weights

    man, remote = _remote_manifest(tmp_path)
    assert qm.missing_weights(man) == ["m_seed7.pth"]

    monkeypatch.setenv(qm.NO_DOWNLOAD_ENV, "1")        # downloads off: nothing fetched
    with pytest.raises(qm.MissingModelWeights, match="example.org/release"):
        qm.load_model_spec(man)

    monkeypatch.delenv(qm.NO_DOWNLOAD_ENV)
    messages = []
    fetch_model_weights(man, lambda _f, msg: messages.append(msg))
    dest = isolated_models_dir / ".mycomorph" / "models" / "m_seed7.pth"
    assert dest.read_bytes() == remote.read_bytes()
    assert qm.missing_weights(man) == []
    assert "Downloading 1 weight file(s) for m" in messages[0]
    assert any("m_seed7.pth:" in m and "MB" in m for m in messages[1:])
    assert not list(dest.parent.glob("*.part-*"))
    assert qm.load_model_spec(man).members == (dest,)


def test_download_with_wrong_checksum_is_not_kept(tmp_path, isolated_models_dir, monkeypatch):
    monkeypatch.delenv(qm.NO_DOWNLOAD_ENV, raising=False)
    man, _ = _remote_manifest(tmp_path, sha="0" * 64)
    with pytest.raises(qm.MissingModelWeights, match="Download failed.*SHA-256"):
        qm.load_model_spec(man)
    models = isolated_models_dir / ".mycomorph" / "models"
    assert not (models / "m_seed7.pth").exists()
    assert not list(models.glob("*.part-*"))


def test_download_goes_to_models_dir_env(tmp_path, monkeypatch):
    monkeypatch.delenv(qm.NO_DOWNLOAD_ENV, raising=False)
    target = tmp_path / "shared_models"
    monkeypatch.setenv(qm.MODELS_DIR_ENV, str(target))
    man, _ = _remote_manifest(tmp_path)
    assert qm.load_model_spec(man).members == (target / "m_seed7.pth",)


def test_only_https_or_file_urls(tmp_path):
    with pytest.raises(ValueError, match="http"):
        qm.download_file("http://example.org/w.pth", tmp_path / "w.pth", None)


def test_certificate_fallback_only_for_pinned_files(monkeypatch):
    import ssl
    import urllib.error
    import urllib.request

    calls = []

    def fake_urlopen(req, timeout=None, context=None):
        calls.append(context)
        if context is None:
            raise urllib.error.URLError(ssl.SSLCertVerificationError("no CA store"))
        return "response"

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert qm._open_url("https://example.org/w", pinned=True) == "response"
    assert calls[0] is None and calls[1] is not None
    with pytest.raises(urllib.error.URLError):
        qm._open_url("https://example.org/w", pinned=False)

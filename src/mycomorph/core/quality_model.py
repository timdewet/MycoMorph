"""Cell-quality models: the June small CNN and the ResNet18 ensembles.

A quality model is given to MycoMorph as one of:

- **a single ``.pth``**. With no recorded architecture it is the frozen small
  CNN in ``cell_quality_classifier`` (64-px crops), as every model before
  November 2026 was. A ``<stem>.json`` or ``training_config.json`` beside it
  can name ``"architecture": "resnet18"`` and the crop sizes (ModelPrep
  writes these).
- **a model manifest** (``.json`` with ``"format": "mycomorph-quality-model"``),
  or a folder holding one as ``model.json``. It lists one or more member
  ``.pth`` files of one architecture with their SHA-256, the crop sizes, and
  whether to average over the 8 flips and rotations of each crop. The
  2026-11 presets are manifests: 3 ResNet18 seeds each, averaged over
  flips and rotations.

A manifest's weight files are looked up beside it, in ``$MYCOMORPH_MODELS_DIR``
and in ``~/.mycomorph/models``. A missing member with a ``url`` is downloaded
once, on first use, into the first ``$MYCOMORPH_MODELS_DIR`` folder or else
``~/.mycomorph/models``, and kept only if its SHA-256 matches the manifest.
``MYCOMORPH_NO_DOWNLOAD=1`` turns downloading off.

Two crop sizes describe the input. ``crop_size`` is the side the crop is cut
at (the HDF5's stored size during training) and ``input_size`` is the side the
network sees. The M. tuberculosis training crops were stored at 64 px, so its
2026-11 model cuts at 64 and upsamples to 128, as in training. M. smegmatis
crops were stored at 128.

The ResNet18 below is frozen like the small CNN: every saved ResNet18 ``.pth``
depends on it, and ``tests/test_quality_model.py`` pins its SHA-256.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from . import cell_quality_classifier as _cqc
from .cell_quality_classifier import (
    CLASS_NAMES,
    NUM_CLASSES,
    _append_area_channel_batch,
)

MANIFEST_FORMAT = "mycomorph-quality-model"
MANIFEST_NAME = "model.json"
ARCHITECTURES = ("cnn", "resnet18")
INPUT_SIZE = {"cnn": 64, "resnet18": 128}
TTA_MODES = ("none", "dihedral8")
CROP_PAD = 10  # px around the bounding box, as in the HDF5 crops
MODELS_DIR_ENV = "MYCOMORPH_MODELS_DIR"
NO_DOWNLOAD_ENV = "MYCOMORPH_NO_DOWNLOAD"

log = logging.getLogger(__name__)


# ── BEGIN SHARED RESNET18 DEFINITION ─────────────────────────────────────────
# Frozen: every ResNet18 .pth (the 2026-11 presets and ModelPrep runs with
# architecture "resnet18") stores this module's state dict. The layout matches
# build_resnet18 in the November 2026 cross-validation scripts that trained the
# presets. tests/test_quality_model.py pins the SHA-256 of this block.

def build_resnet18(in_channels=3, num_classes=NUM_CLASSES, imagenet_weights=False):
    """ResNet18 for [phase, mask, log-area] crops.

    Phase is repeated to RGB and ImageNet-normalised; mask and area enter
    through two extra conv1 input channels initialised at zero, so with
    ``imagenet_weights`` the network starts as the ImageNet one and learns to
    use them. Head: Dropout(0.5) + Linear(512, num_classes).
    """
    import torch
    import torch.nn as nn
    import torchvision

    if in_channels != 3:
        raise ValueError(f"ResNet18 quality model takes 3 channels, got {in_channels}")

    class ResNetQC(nn.Module):
        def __init__(self):
            super().__init__()
            m = torchvision.models.resnet18(weights=None)
            if imagenet_weights:
                m.load_state_dict(_imagenet_resnet18_state())
            w = m.conv1.weight.data
            conv1 = nn.Conv2d(5, 64, kernel_size=7, stride=2, padding=3, bias=False)
            conv1.weight.data.zero_()
            conv1.weight.data[:, :3] = w
            m.conv1 = conv1
            m.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(512, num_classes))
            self.net = m
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        def forward(self, x):
            rgb = (x[:, :1].repeat(1, 3, 1, 1) - self.mean) / self.std
            return self.net(torch.cat([rgb, x[:, 1:3]], dim=1))

    return ResNetQC()


def _imagenet_resnet18_state():
    """torchvision's ImageNet ResNet18 weights (IMAGENET1K_V1, resnet18-f37072fd.pth).

    Read from the torch hub cache; torchvision downloads them there (45 MB)
    the first time. Training only: inference loads the trained weights.
    """
    from torchvision.models import ResNet18_Weights

    return ResNet18_Weights.IMAGENET1K_V1.get_state_dict(progress=False)

# ── END SHARED RESNET18 DEFINITION ───────────────────────────────────────────


def build_network(architecture, in_channels=3, num_classes=NUM_CLASSES, imagenet_weights=False):
    """The untrained network for ``architecture`` ("cnn" or "resnet18")."""
    if architecture == "cnn":
        return _cqc._build_model(in_channels, num_classes)
    if architecture == "resnet18":
        return build_resnet18(in_channels, num_classes, imagenet_weights=imagenet_weights)
    raise ValueError(f"Unknown quality-model architecture {architecture!r}; known: {ARCHITECTURES}")


# ── Model description ─────────────────────────────────────────────────────────

class MissingModelWeights(FileNotFoundError):
    """A manifest's member weights are in none of the searched folders."""


@dataclass(frozen=True)
class ModelSpec:
    """What a quality model is and how to feed it."""

    source: Path                      # the .pth or manifest it was read from
    architecture: str = "cnn"
    crop_size: int = 64               # side the crop is cut at
    input_size: int = 64              # side the network sees
    members: tuple = ()               # resolved .pth paths
    member_sha256: tuple = ()         # expected SHA-256 per member (None = unchecked)
    tta: str = "none"
    decision_threshold: Optional[float] = None
    name: str = ""
    info: dict = field(default_factory=dict, compare=False, hash=False)

    @property
    def is_legacy(self) -> bool:
        """The June small CNN: one member, no flips. Runs on the original
        crop path so its predictions don't change."""
        return self.architecture == "cnn" and len(self.members) == 1 and self.tta == "none"

    @property
    def n_transforms(self) -> int:
        return 8 if self.tta == "dihedral8" else 1


def model_search_dirs() -> list[Path]:
    """Folders searched for a manifest's weight files, after the manifest's own:
    ``$MYCOMORPH_MODELS_DIR`` (``os.pathsep``-separated), then
    ``~/.mycomorph/models``."""
    dirs = [Path(p).expanduser() for p in os.environ.get(MODELS_DIR_ENV, "").split(os.pathsep) if p]
    dirs.append(Path.home() / ".mycomorph" / "models")
    return dirs


def download_dir() -> Path:
    """Where missing weights are downloaded to: the first ``$MYCOMORPH_MODELS_DIR``
    folder, else ``~/.mycomorph/models``."""
    return model_search_dirs()[0]


def downloads_allowed() -> bool:
    return os.environ.get(NO_DOWNLOAD_ENV, "").strip().lower() not in ("1", "true", "yes")


_DOWNLOAD_LOCK = threading.Lock()


def _open_url(req, pinned: bool):
    """``urlopen`` with certificate checks. A frozen app can lack a CA store; then,
    for a file whose SHA-256 is pinned (so a substituted file is still rejected),
    retry once without them."""
    import ssl
    import urllib.error
    import urllib.request

    try:
        return urllib.request.urlopen(req, timeout=60)
    except urllib.error.URLError as e:
        if not (pinned and isinstance(e.reason, ssl.SSLCertVerificationError)):
            raise
        log.warning("No usable certificate store (%s); downloading without TLS "
                    "verification and relying on the SHA-256 check", e.reason)
        return urllib.request.urlopen(req, timeout=60,
                                      context=ssl._create_unverified_context())


def download_file(url: str, dest: Path, sha256: Optional[str], progress=None) -> Path:
    """Download ``url`` to ``dest`` unless it is already there, keeping it only if
    its SHA-256 is ``sha256``. ``progress(done_bytes, total_bytes)`` is called as
    it goes. https and file URLs only."""
    import urllib.parse
    import urllib.request

    scheme = urllib.parse.urlparse(url).scheme
    if scheme not in ("https", "file"):
        raise ValueError(f"Refusing to download model weights over {scheme or 'no scheme'}: {url}")
    dest = Path(dest)
    with _DOWNLOAD_LOCK:
        if dest.is_file():   # another thread got there first
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f"{dest.name}.part-{os.getpid()}")
        h = hashlib.sha256()
        try:
            from .. import __version__ as version
        except ImportError:  # pragma: no cover
            version = "unknown"
        req = urllib.request.Request(url, headers={"User-Agent": f"MycoMorph/{version}"})
        try:
            r = _open_url(req, pinned=bool(sha256))
            with r, open(tmp, "wb") as fh:
                total = int(r.headers.get("Content-Length") or 0)
                done = 0
                for chunk in iter(lambda: r.read(1 << 20), b""):
                    fh.write(chunk)
                    h.update(chunk)
                    done += len(chunk)
                    if progress is not None:
                        progress(done, total)
            if sha256 and h.hexdigest() != sha256:
                raise ValueError(f"{url} does not match the SHA-256 the manifest records; "
                                 f"not kept")
            os.replace(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)
    return dest


def _read_json(path: Path) -> Optional[dict]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def is_manifest(path) -> bool:
    p = Path(path)
    if p.is_dir():
        p = p / MANIFEST_NAME
    if p.suffix.lower() != ".json" or not p.is_file():
        return False
    data = _read_json(p)
    return bool(data) and data.get("format") == MANIFEST_FORMAT


def _check_arch(architecture, where):
    if architecture not in ARCHITECTURES:
        raise ValueError(f"{where}: unknown architecture {architecture!r}; known: {ARCHITECTURES}")


def _check_tta(tta, where):
    if tta not in TTA_MODES:
        raise ValueError(f"{where}: unknown tta {tta!r}; known: {TTA_MODES}")


def _threshold(cfg):
    from .cell_quality_classifier import _valid_decision_threshold

    return _valid_decision_threshold(cfg.get("decision_threshold")) if cfg else None


def _spec_from_pth(pth: Path) -> ModelSpec:
    cfg = None
    for cand in (pth.with_suffix(".json"), pth.parent / "training_config.json"):
        cfg = _read_json(cand)
        if cfg is not None:
            break
    cfg = cfg or {}
    arch = cfg.get("architecture", "cnn")
    _check_arch(arch, pth)
    input_size = int(cfg.get("input_size") or INPUT_SIZE[arch])
    tta = cfg.get("tta", "none")
    _check_tta(tta, pth)
    return ModelSpec(
        source=pth, architecture=arch,
        crop_size=int(cfg.get("crop_size") or input_size), input_size=input_size,
        members=(pth,), member_sha256=(None,), tta=tta,
        decision_threshold=_threshold(cfg), name=pth.stem, info=cfg,
    )


def _resolve_member(file_name: str, manifest: Path) -> Optional[Path]:
    rel = Path(file_name)
    for d in [manifest.parent, *model_search_dirs()]:
        cand = rel if rel.is_absolute() else d / rel
        if cand.is_file():
            return cand
    return None


def _spec_from_manifest(manifest: Path, fetch: bool = True, progress=None) -> ModelSpec:
    data = _read_json(manifest)
    if not data or data.get("format") != MANIFEST_FORMAT:
        raise ValueError(f"{manifest} is not a MycoMorph quality-model manifest "
                         f"(needs \"format\": \"{MANIFEST_FORMAT}\")")
    arch = data.get("architecture", "cnn")
    _check_arch(arch, manifest)
    tta = data.get("tta", "none")
    _check_tta(tta, manifest)
    entries = data.get("members") or []
    if not entries:
        raise ValueError(f"{manifest}: no members")
    name = data.get("name", manifest.stem)
    files, shas, missing, failed = [], [], [], []
    for e in entries:
        e = {"file": e} if isinstance(e, str) else dict(e)
        found = _resolve_member(e["file"], manifest)
        if found is None and fetch and e.get("url") and downloads_allowed():
            dest = download_dir() / Path(e["file"]).name
            log.info("Downloading %s weights %s from %s", name, dest.name, e["url"])
            try:
                found = download_file(
                    e["url"], dest, e.get("sha256"),
                    None if progress is None else (lambda d, t, f=dest.name: progress(f, d, t)))
            except Exception as err:  # noqa: BLE001 — reported with the missing files
                failed.append(f"{e['file']} ({err})")
        if found is None:
            missing.append(e["file"])
        files.append(found)
        shas.append(e.get("sha256"))
    if missing:
        where = ", ".join(str(d) for d in [manifest.parent, *model_search_dirs()])
        raise MissingModelWeights(
            f"Model '{name}' needs weight file(s) {', '.join(missing)}, found in none "
            f"of: {where}. "
            + (f"Download failed: {'; '.join(failed)}. " if failed else "")
            + (f"They can be downloaded from {data['weights_url']}. " if data.get("weights_url") else "")
            + f"Put them in one of those folders (or point ${MODELS_DIR_ENV} at theirs)."
        )
    input_size = int(data.get("input_size") or INPUT_SIZE[arch])
    return ModelSpec(
        source=manifest, architecture=arch,
        crop_size=int(data.get("crop_size") or input_size), input_size=input_size,
        members=tuple(files), member_sha256=tuple(shas), tta=tta,
        decision_threshold=_threshold(data), name=name, info=data,
    )


def load_model_spec(model_path, fetch: bool = True, progress=None) -> ModelSpec:
    """Describe the model at ``model_path`` (a .pth, a manifest, or a folder).

    With ``fetch``, a manifest's missing weights that have a URL are downloaded
    first (see the module docstring); ``progress(file_name, done_bytes,
    total_bytes)`` follows the download."""
    p = Path(model_path)
    if p.is_dir():
        if (p / MANIFEST_NAME).is_file():
            return _spec_from_manifest(p / MANIFEST_NAME, fetch, progress)
        if (p / "best_model.pth").is_file():
            return _spec_from_pth(p / "best_model.pth")
        raise FileNotFoundError(f"No {MANIFEST_NAME} or best_model.pth in {p}")
    if not p.exists():
        raise FileNotFoundError(f"Model not found: {p}")
    if p.suffix.lower() == ".json":
        return _spec_from_manifest(p, fetch, progress)
    return _spec_from_pth(p)


def missing_weights(model_path) -> list[str]:
    """The weight files a manifest still lacks (without downloading them);
    empty for a complete manifest or a plain .pth."""
    p = Path(model_path)
    if p.is_dir():
        p = p / MANIFEST_NAME
    if not is_manifest(p):
        return []
    entries = [{"file": e} if isinstance(e, str) else e for e in _read_json(p).get("members", [])]
    return [e["file"] for e in entries if _resolve_member(e["file"], p) is None]


def write_manifest(path, *, name, architecture, members, crop_size, input_size,
                   tta="dihedral8", **info) -> Path:
    """Write a manifest for ``members`` (paths relative to the manifest's
    folder are stored as such), with each member's SHA-256."""
    path = Path(path)
    _check_arch(architecture, path)
    _check_tta(tta, path)
    entries = []
    for m in members:
        m = Path(m)
        try:
            rel = m.resolve().relative_to(path.parent.resolve())
        except ValueError:
            rel = m.resolve()
        entries.append({"file": rel.as_posix(), "sha256": sha256_file(m)})
    data = {"format": MANIFEST_FORMAT, "format_version": 1, "name": name,
            "architecture": architecture, "crop_size": int(crop_size),
            "input_size": int(input_size), "tta": tta, "members": entries, **info}
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ── Inference ─────────────────────────────────────────────────────────────────

def _auto_device(device=None) -> str:
    if device is not None:
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class QualityModel:
    """Loads a quality model and gives P(good), P(bad) for classifier crops.

    ``predict_batch`` has ``CellQualityClassifier``'s signature and return
    value. The June small CNN is delegated to ``CellQualityClassifier``
    unchanged. Every other model:

    - re-normalises each crop's phase to [0, 1], as ModelPrep's validation
      pass did in training;
    - averages P(bad) over its members and, with ``tta="dihedral8"``, the 8
      flips and rotations;
    - reports P(good) as 1 - P(bad).

    Crops are ``(N, 3, input_size, input_size)``: from
    ``HDF5CropsReader.get_classifier_batch(..., size=model.input_size)`` or
    ``model_crops``.
    """

    batch_size = 128

    def __init__(self, model_path, device=None, verify=True):
        self.spec = model_path if isinstance(model_path, ModelSpec) else load_model_spec(model_path)
        self.device = _auto_device(device)
        self._legacy = None
        self.models = []
        if self.spec.is_legacy:
            self._legacy = _cqc.CellQualityClassifier(str(self.spec.members[0]), 3,
                                                      device=self.device)
            return
        import torch

        for path, sha in zip(self.spec.members, self.spec.member_sha256):
            if verify and sha and sha256_file(path) != sha:
                raise ValueError(f"{path} does not match the SHA-256 in {self.spec.source}")
            net = build_network(self.spec.architecture)
            net.load_state_dict(torch.load(path, map_location=self.device, weights_only=True))
            self.models.append(net.to(self.device).eval())

    @property
    def input_size(self) -> int:
        return self.spec.input_size

    @property
    def crop_size(self) -> int:
        return self.spec.crop_size

    def predict_batch(self, crops, batch_size=None):
        """``(class_indices, probabilities)`` as ``CellQualityClassifier``."""
        if self._legacy is not None:
            if batch_size is None:
                return self._legacy.predict_batch(crops)
            return self._legacy.predict_batch(crops, batch_size=batch_size)
        p_bad = self.predict_p_bad(crops, batch_size)
        probs = np.stack([1.0 - p_bad, p_bad], axis=1).astype(np.float32)
        return probs.argmax(axis=1), probs

    def predict_p_bad(self, crops, batch_size=None) -> np.ndarray:
        if self._legacy is not None:
            return self.predict_batch(crops, batch_size)[1][:, CLASS_NAMES.index("bad")]
        import torch

        n = len(crops)
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        size = self.spec.input_size
        if tuple(np.shape(crops)[1:]) != (3, size, size):
            raise ValueError(f"{self.spec.name}: expected crops (N, 3, {size}, {size}), "
                             f"got {tuple(np.shape(crops))}")
        bs = batch_size or self.batch_size
        flips = [(k, f) for k in range(4) for f in (False, True)] if self.spec.tta == "dihedral8" else [(0, False)]
        out = []
        with torch.no_grad():
            for i in range(0, n, bs):
                xb = torch.stack([_renormalise_phase(torch.from_numpy(np.array(x, dtype=np.float32)))
                                  for x in crops[i:i + bs]]).to(self.device)
                acc = torch.zeros(len(xb), device=self.device)
                for m in self.models:
                    for k, flip in flips:
                        t = torch.rot90(xb, k, dims=(2, 3))
                        if flip:
                            t = torch.flip(t, dims=(3,))
                        acc += torch.softmax(m(t.contiguous()), 1)[:, 1]
                out.append((acc / (len(flips) * len(self.models))).cpu().numpy())
        return np.concatenate(out)


def _renormalise_phase(x):
    """Min-max the phase channel to [0, 1] (ModelPrep's validation transform)."""
    x = x.clone()
    cmin = x[0].min()
    cmax = x[0].max()
    if cmax > cmin:
        x[0] = (x[0] - cmin) / (cmax - cmin)
    return x


_MODEL_CACHE: dict[tuple, tuple] = {}
_MODEL_CACHE_LOCK = threading.Lock()


def _file_id(p: Path) -> tuple:
    st = Path(p).stat()
    return (str(Path(p).resolve()), st.st_mtime_ns, st.st_size)


def cached_quality_model(model_path, device=None):
    """``(QualityModel, inference_lock)`` for ``model_path``, cached on the
    identity (path, mtime, size) of the model file and its members."""
    spec = load_model_spec(model_path)
    try:
        key = (_file_id(spec.source), *(_file_id(m) for m in spec.members), str(device))
    except OSError:
        return QualityModel(spec, device=device), threading.Lock()
    with _MODEL_CACHE_LOCK:
        entry = _MODEL_CACHE.get(key)
        if entry is None:
            entry = (QualityModel(spec, device=device), threading.Lock())
            _MODEL_CACHE[key] = entry
        return entry


# ── Crops ─────────────────────────────────────────────────────────────────────

def project_pairs(pairs, areas_px, input_size):
    """[phase, mask] crops ``(N, 2, s, s)`` → classifier input ``(N, 3, n, n)``.

    Resizes to ``input_size`` if needed (linear, anti-aliased), re-binarises the
    mask, clips phase to [0, 1] and appends the log-area channel. This is the
    projection ``HDF5CropsReader`` applies to stored crops.
    """
    from skimage.transform import resize

    pair = np.asarray(pairs, dtype=np.float32)
    n = pair.shape[0]
    if pair.shape[-1] != input_size:
        resized = np.zeros((n, 2, input_size, input_size), dtype=np.float32)
        for i in range(n):
            for c in range(2):
                resized[i, c] = resize(pair[i, c], (input_size, input_size), order=1,
                                       preserve_range=True, anti_aliasing=True)
        pair = resized
    else:
        pair = pair.copy()
    pair[:, 1] = (pair[:, 1] > 0.5).astype(np.float32)
    pair[:, 0] = np.clip(pair[:, 0], 0.0, 1.0).astype(np.float32)
    return _append_area_channel_batch(pair, true_areas_px=areas_px)


def model_crops(image_channels, labeled_mask, labels: Sequence[int], phase_channel: int,
                spec: ModelSpec, slices: Optional[Sequence] = None, areas_px=None):
    """Classifier crops for ``labels``, cut as the model's training crops were.

    Each cell is cut at ``spec.crop_size`` exactly as MycoMorph's Extract stage
    writes the HDF5 crops (bounding box + 10 px, padded square, resized, phase
    min-max normalised, background not masked), then projected to
    ``spec.input_size`` like ``HDF5CropsReader``.
    """
    from .extract.crops import CropOpts, extract_cell_crop

    opts = CropOpts(crop_size=spec.crop_size, pad=CROP_PAD, mask_background=False,
                    include_mask_channel=True, normalise_per_crop=True)
    n = len(labels)
    pairs = np.zeros((n, 2, spec.crop_size, spec.crop_size), dtype=np.float32)
    areas = np.zeros(n, dtype=np.int64)
    for i, lbl in enumerate(labels):
        crop, area = extract_cell_crop(image_channels, labeled_mask, int(lbl), [phase_channel], opts,
                                       cell_slice=None if slices is None else slices[i])
        if crop is not None:
            pairs[i] = crop
            areas[i] = area if areas_px is None else int(areas_px[i])
    return project_pairs(pairs, areas, spec.input_size)

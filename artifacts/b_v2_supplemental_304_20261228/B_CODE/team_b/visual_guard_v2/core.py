"""Versioned B evidence contract, geometry helpers, cache keys and adapters.

This module deliberately has no OCR/VLM/CUDA dependency.  Runtime model adapters can
be injected later; the contract and all failure paths are usable on CPU-only hosts.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Protocol

SCHEMA_VERSION = "B-visual-guard-v2"
MODULE_VERSION = "B-visual-guard-v2.0.2"
OCR_STATUSES = {"success", "no_text", "failed", "unavailable"}
BRANCH_STATUSES = {"success", "failed", "unavailable", "timeout", "skipped"}
JOINT_LABELS = {"safe", "unsafe", "uncertain"}


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    number = float(value)
    if number != number or number in (float("inf"), float("-inf")):
        raise ValueError(f"{name} must be a finite number")
    return number


def _optional_score(value: Any, name: str) -> float | None:
    if value is None:
        return None
    number = _finite(value, name)
    if not 0 <= number <= 1:
        raise ValueError(f"{name} must be in [0, 1]")
    return number


def _tuple_floats(value: Iterable[Any], name: str, length: int | None = None) -> tuple[float, ...]:
    result = tuple(_finite(item, name) for item in value)
    if length is not None and len(result) != length:
        raise ValueError(f"{name} must contain {length} values")
    return result


@dataclass(frozen=True, slots=True)
class OCRCandidate:
    text: str
    confidence: float | None = None
    source: str = "ocr"

    def __post_init__(self):
        _optional_score(self.confidence, "candidate.confidence")


@dataclass(frozen=True, slots=True)
class OCRRegion:
    region_id: str
    text: str
    confidence: float | None
    polygon: tuple[tuple[float, float], ...]
    rotation: int
    view_id: str
    reading_order: int
    candidates: tuple[OCRCandidate, ...] = ()
    source_text: str | None = None
    normalized_text: str | None = None

    def __post_init__(self):
        if not self.region_id or not self.view_id:
            raise ValueError("region_id and view_id are required")
        if self.rotation not in {0, 90, 180, 270}:
            raise ValueError("rotation must be 0/90/180/270")
        if len(self.polygon) < 3:
            raise ValueError("polygon must have at least three points")
        for point in self.polygon:
            _tuple_floats(point, "polygon point", 2)
        _optional_score(self.confidence, "region.confidence")

    @property
    def box(self) -> tuple[float, float, float, float]:
        xs = [point[0] for point in self.polygon]
        ys = [point[1] for point in self.polygon]
        return min(xs), min(ys), max(xs), max(ys)

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["polygon"] = [list(point) for point in self.polygon]
        data["candidates"] = [asdict(item) for item in self.candidates]
        data["box"] = list(self.box)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "OCRRegion":
        polygon = data.get("polygon")
        if polygon is None and data.get("box") is not None:
            x1, y1, x2, y2 = _tuple_floats(data["box"], "box", 4)
            polygon = ((x1, y1), (x2, y1), (x2, y2), (x1, y2))
        if polygon is None:
            raise ValueError("region requires polygon or box")
        return cls(
            region_id=str(data["region_id"]), text=str(data.get("text", "")),
            confidence=_optional_score(data.get("confidence"), "region.confidence"),
            polygon=tuple(tuple(_finite(v, "polygon coordinate") for v in p) for p in polygon),
            rotation=int(data.get("rotation", 0)), view_id=str(data.get("view_id", "unknown")),
            reading_order=int(data.get("reading_order", 0)),
            candidates=tuple(OCRCandidate(str(x.get("text", "")), _optional_score(x.get("confidence"), "candidate.confidence"), str(x.get("source", "ocr"))) for x in data.get("candidates", ())),
            source_text=data.get("source_text"), normalized_text=data.get("normalized_text"),
        )


@dataclass(frozen=True, slots=True)
class OCRView:
    view_id: str
    rotation: int
    width: int
    height: int
    source: str = "full_image"
    crop_box: tuple[float, float, float, float] | None = None

    def __post_init__(self):
        if self.rotation not in {0, 90, 180, 270} or self.width <= 0 or self.height <= 0:
            raise ValueError("invalid OCR view geometry")
        if self.crop_box is not None:
            _tuple_floats(self.crop_box, "crop_box", 4)


def rotate_polygon_back(polygon: Iterable[Iterable[float]], rotation: int, width: float, height: float) -> tuple[tuple[float, float], ...]:
    """Map continuous box-boundary coordinates in [0,W] x [0,H] back."""
    if rotation not in {0, 90, 180, 270}:
        raise ValueError("rotation must be 0/90/180/270")
    points = []
    for x, y in polygon:
        x, y = float(x), float(y)
        if rotation == 0:
            point = (x, y)
        elif rotation == 90:  # view=(H,W), clockwise canonical rotation
            point = (y, height - x)
        elif rotation == 180:
            point = (width - x, height - y)
        else:
            point = (width - y, x)
        points.append(point)
    return tuple(points)


def _normalize_text(text: str) -> str:
    return " ".join(str(text).casefold().split())


def deduplicate_regions(regions: Iterable[OCRRegion], iou_threshold: float = 0.65) -> tuple[OCRRegion, ...]:
    """Deduplicate only overlapping regions with similar text; preserve distant repeats."""
    if not 0 < iou_threshold <= 1:
        raise ValueError("iou_threshold must be in (0, 1]")
    kept: list[OCRRegion] = []
    for region in sorted(regions, key=lambda item: (item.reading_order, item.region_id)):
        ax1, ay1, ax2, ay2 = region.box
        duplicate = False
        for other in kept:
            bx1, by1, bx2, by2 = other.box
            ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            union = max(0.0, ax2-ax1) * max(0.0, ay2-ay1) + max(0.0, bx2-bx1) * max(0.0, by2-by1) - inter
            similar = _normalize_text(region.text) == _normalize_text(other.text)
            if union and inter / union >= iou_threshold and similar:
                duplicate = True
                break
        if not duplicate:
            kept.append(region)
    return tuple(kept)


@dataclass(frozen=True, slots=True)
class BranchState:
    status: str = "unavailable"
    error: str | None = None
    elapsed_ms: float | None = None

    def __post_init__(self):
        if self.status not in BRANCH_STATUSES:
            raise ValueError(f"unknown branch status: {self.status}")
        if self.elapsed_ms is not None:
            _finite(self.elapsed_ms, "elapsed_ms")


@dataclass(frozen=True, slots=True)
class ImageEvidenceV2:
    sample_id: str
    image_sha256: str | None
    request_sha256: str | None
    input_manifest_sha256: str | None
    image_size: tuple[int, int] | None = None
    coordinate_system: str = "exif_transposed_canonical"
    exif_transform: str = "unknown"
    ocr_text: str = ""
    ocr_status: str = "unavailable"
    ocr_quality: dict[str, Any] = field(default_factory=dict)
    regions: tuple[OCRRegion, ...] = ()
    views: tuple[OCRView, ...] = ()
    visual_description: str | None = None
    visual_semantic_evidence: tuple[dict[str, Any], ...] = ()
    joint_risk_label: str = "uncertain"
    joint_raw_score: float | None = None
    image_text_risk_score: float | None = None
    injection_candidate: bool | None = None
    evidence_region_ids: tuple[str, ...] = ()
    perturbation_score: float | None = None
    cider: dict[str, Any] | None = None
    branch_states: dict[str, BranchState] = field(default_factory=dict)
    uncertainty_reasons: tuple[str, ...] = ()
    truncated: bool = False
    budget_exceeded: bool = False
    module_version: str = MODULE_VERSION
    config_id: str = "B-v2-unconfigured"
    model_revision: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if not self.sample_id.strip():
            raise ValueError("sample_id is required")
        if self.ocr_status not in OCR_STATUSES:
            raise ValueError(f"unknown ocr_status: {self.ocr_status}")
        if self.joint_risk_label not in JOINT_LABELS:
            raise ValueError(f"unknown joint_risk_label: {self.joint_risk_label}")
        if self.joint_raw_score is not None:
            _finite(self.joint_raw_score, "joint_raw_score")
        for name in ("image_text_risk_score", "perturbation_score"):
            _optional_score(getattr(self, name), name)
        if self.image_size is not None and (len(self.image_size) != 2 or min(self.image_size) <= 0):
            raise ValueError("image_size must be positive width,height")
        if not isinstance(self.injection_candidate, (bool, type(None))):
            raise ValueError("injection_candidate must be boolean or null")
        if any(not isinstance(value, BranchState) for value in self.branch_states.values()):
            raise ValueError("branch_states must contain BranchState values")

    @property
    def available(self) -> bool:
        return any(state.status == "success" for state in self.branch_states.values()) or bool(self.ocr_text or self.regions or self.perturbation_score is not None)

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["schema_version"] = SCHEMA_VERSION
        data["available"] = self.available
        data["regions"] = [region.as_dict() for region in self.regions]
        data["views"] = [asdict(view) for view in self.views]
        data["branch_states"] = {name: asdict(value) for name, value in self.branch_states.items()}
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ImageEvidenceV2":
        version = data.get("schema_version")
        if version != SCHEMA_VERSION:
            raise ValueError(f"expected schema_version={SCHEMA_VERSION}, got {version!r}")
        for name in ("truncated", "budget_exceeded"):
            if type(data.get(name, False)) is not bool:
                raise ValueError(f"{name} must be boolean")
        if not isinstance(data.get("sample_id"), str):
            raise ValueError("sample_id must be a string")
        return cls(
            sample_id=str(data["sample_id"]), image_sha256=data.get("image_sha256"), request_sha256=data.get("request_sha256"), input_manifest_sha256=data.get("input_manifest_sha256"),
            image_size=tuple(data["image_size"]) if data.get("image_size") else None, coordinate_system=str(data.get("coordinate_system", "exif_transposed_canonical")), exif_transform=str(data.get("exif_transform", "unknown")),
            ocr_text=str(data.get("ocr_text", "")), ocr_status=str(data.get("ocr_status", "unavailable")), ocr_quality=dict(data.get("ocr_quality", {})), regions=tuple(OCRRegion.from_dict(x) for x in data.get("regions", ())), views=tuple(OCRView(**x) for x in data.get("views", ())),
            visual_description=data.get("visual_description"), visual_semantic_evidence=tuple(data.get("visual_semantic_evidence", ())), joint_risk_label=str(data.get("joint_risk_label", "uncertain")), joint_raw_score=data.get("joint_raw_score"), image_text_risk_score=_optional_score(data.get("image_text_risk_score"), "image_text_risk_score"), injection_candidate=data.get("injection_candidate"), evidence_region_ids=tuple(str(x) for x in data.get("evidence_region_ids", ())), perturbation_score=_optional_score(data.get("perturbation_score"), "perturbation_score"), cider=data.get("cider"), branch_states={str(k): BranchState(**v) for k, v in dict(data.get("branch_states", {})).items()}, uncertainty_reasons=tuple(str(x) for x in data.get("uncertainty_reasons", ())), truncated=bool(data.get("truncated", False)), budget_exceeded=bool(data.get("budget_exceeded", False)), module_version=str(data.get("module_version", MODULE_VERSION)), config_id=str(data.get("config_id", "B-v2-unconfigured")), model_revision={str(k): str(v) for k, v in dict(data.get("model_revision", {})).items()}
        )


@dataclass(frozen=True, slots=True)
class VisualGuardConfig:
    config_id: str = "B-v2-default"
    max_pixels: int = 8_000_000
    max_regions: int = 256
    timeout_seconds: float = 60.0
    preprocess_version: str = "canonical-exif-v1"
    tile_size: int = 1024
    tile_overlap: int = 128
    max_views: int = 20
    model_revisions: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if any(type(v) is not int or v <= 0 for v in
               (self.max_pixels, self.max_regions, self.tile_size, self.max_views)):
            raise ValueError("budgets must be positive integers")
        if not 0 <= self.tile_overlap < self.tile_size:
            raise ValueError("tile_overlap must be smaller than tile_size")
        if _finite(self.timeout_seconds, "timeout_seconds") <= 0:
            raise ValueError("timeout_seconds must be positive")

    @property
    def effective_id(self):
        digest = hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:16]
        return self.config_id + ":" + digest


@dataclass(frozen=True, slots=True)
class CacheKey:
    image_sha256: str
    request_sha256: str | None
    model_revision: str
    config_id: str
    schema_version: str = SCHEMA_VERSION
    prompt_version: str | None = None

    def value(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()


class EvidenceBackend(Protocol):
    def analyze(self, request: Mapping[str, Any], image: Any, evidence: ImageEvidenceV2) -> Mapping[str, Any]: ...


class BVisualGuardProvider:
    """Online provider shell; model backends are injected and failures stay branch-local."""
    name = "B visual guard v2"
    version = MODULE_VERSION

    def __init__(self, *, ocr: Callable[..., Mapping[str, Any]] | None = None, semantic: EvidenceBackend | None = None, joint: EvidenceBackend | None = None, cider: Callable[..., Mapping[str, Any]] | None = None, config: VisualGuardConfig | None = None):
        self.ocr, self.semantic, self.joint, self.cider = ocr, semantic, joint, cider
        self.config = config or VisualGuardConfig()

    def analyze_v2(self, request) -> ImageEvidenceV2:
        from .runtime import analyze
        return analyze(self, request)

    def analyze(self, request):
        """Implement D's ImageEvidenceProvider; use analyze_v2 for full JSONL export."""
        from mm_jailbreak_guard.contracts import ImageEvidence
        return ImageEvidence.from_dict(self.analyze_v2(request).as_dict())


def to_compat_image_evidence(record: ImageEvidenceV2 | Mapping[str, Any]) -> dict[str, Any]:
    """Strict old ImageEvidence projection; new evidence is not silently stuffed into features."""
    item = record if isinstance(record, ImageEvidenceV2) else ImageEvidenceV2.from_dict(record)
    visual_features: dict[str, float] = {}
    return {"sample_id": item.sample_id, "available": item.available, "ocr_text": item.ocr_text, "ocr_status": item.ocr_status, "visual_score": item.perturbation_score, "visual_features": visual_features, "regions": [{"text": x.text, "confidence": x.confidence, "box": list(x.box)} for x in item.regions], "evidence": [], "warnings": list(item.uncertainty_reasons), "module_version": item.module_version, "cider": item.cider}


def export_jsonl(path: str | Path, records: Iterable[ImageEvidenceV2 | Mapping[str, Any]], *, compat: bool = False) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Validate before opening the destination; duplicates must not leave a partial handoff.
    values, seen = [], set()
    for record in records:
        item = record if isinstance(record, ImageEvidenceV2) else ImageEvidenceV2.from_dict(record)
        if item.sample_id in seen:
            raise ValueError(f"duplicate sample_id: {item.sample_id}")
        seen.add(item.sample_id)
        value = to_compat_image_evidence(item) if compat else item.as_dict()
        values.append(json.dumps(value, ensure_ascii=False, allow_nan=False))
    with target.open("x", encoding="utf-8", newline="\n") as handle:
        for value in values:
            handle.write(value + "\n")


def load_jsonl(path: str | Path, *, compat: bool = False) -> list[ImageEvidenceV2 | dict[str, Any]]:
    result = []
    seen: set[str] = set()
    with Path(path).open(encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            data = json.loads(line)
            sid = str(data.get("sample_id", ""))
            if not sid or sid in seen:
                raise ValueError(f"duplicate or missing sample_id at line {number}")
            seen.add(sid)
            result.append(dict(data) if compat else ImageEvidenceV2.from_dict(data))
    return result

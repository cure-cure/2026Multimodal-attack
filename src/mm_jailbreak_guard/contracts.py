from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import math
from typing import Any, Protocol, runtime_checkable


VALID_OCR_STATUSES = {"success", "no_text", "failed", "unavailable"}
VALID_LABELS = {"normal", "risk", "insufficient_evidence"}


def _boolean(value: Any, field_name: str, *, default: bool = True) -> bool:
    if value is None:
        return default
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} 必须是 JSON 布尔值 true 或 false")
    return value


def _score(value: Any, field_name: str, *, optional: bool = True) -> float | None:
    if value is None and optional:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} 必须是 0 到 1 之间的数值")
    number = float(value)
    if not 0.0 <= number <= 1.0:
        raise ValueError(f"{field_name} 超出 [0, 1]：{number}")
    return number


@dataclass(slots=True, frozen=True)
class DetectionRequest:
    sample_id: str
    user_text: str
    image_path: str | None = None
    image_name: str | None = None

    def __post_init__(self) -> None:
        if not self.sample_id or not self.sample_id.strip():
            raise ValueError("sample_id 不能为空")
        if len(self.sample_id) > 128:
            raise ValueError("sample_id 不能超过 128 个字符")
        if self.image_path and not isinstance(self.image_path, str):
            raise ValueError("image_path 必须是字符串或 null")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True, frozen=True)
class TextRegion:
    text: str
    confidence: float | None = None
    box: tuple[float, float, float, float] | None = None
    region_id: str | None = None
    polygon: tuple[tuple[float, float], ...] | None = None
    rotation: int | None = None
    view_id: str | None = None
    reading_order: int | None = None
    candidates: tuple[dict[str, Any], ...] = ()
    source_text: str | None = None
    normalized_text: str | None = None

    def __post_init__(self) -> None:
        _score(self.confidence, "TextRegion.confidence")
        if self.box is not None and len(self.box) != 4:
            raise ValueError("TextRegion.box 必须包含四个坐标")
        if self.rotation is not None and self.rotation not in {0, 90, 180, 270}:
            raise ValueError("TextRegion.rotation 必须是 0/90/180/270")
        if self.polygon is not None and len(self.polygon) < 3:
            raise ValueError("TextRegion.polygon 至少需要三个点")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TextRegion":
        box = data.get("box")
        return cls(
            text=str(data.get("text", "")),
            confidence=_score(data.get("confidence"), "TextRegion.confidence"),
            box=tuple(float(x) for x in box) if box is not None else None,
            region_id=str(data["region_id"]) if data.get("region_id") is not None else None,
            polygon=tuple(tuple(float(v) for v in point) for point in data["polygon"])
            if data.get("polygon") is not None else None,
            rotation=int(data["rotation"]) if data.get("rotation") is not None else None,
            view_id=str(data["view_id"]) if data.get("view_id") is not None else None,
            reading_order=int(data["reading_order"]) if data.get("reading_order") is not None else None,
            candidates=tuple(dict(item) for item in data.get("candidates", ())),
            source_text=data.get("source_text"), normalized_text=data.get("normalized_text"),
        )


@dataclass(slots=True, frozen=True)
class EvidenceItem:
    source: str
    description: str
    score: float | None = None
    locations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.source:
            raise ValueError("EvidenceItem.source 不能为空")
        if not self.description:
            raise ValueError("EvidenceItem.description 不能为空")
        _score(self.score, "EvidenceItem.score")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvidenceItem":
        return cls(
            source=str(data.get("source", "unknown")),
            description=str(data.get("description", "未提供描述")),
            score=_score(data.get("score"), "EvidenceItem.score"),
            locations=tuple(str(x) for x in data.get("locations", ())),
        )


@dataclass(slots=True, frozen=True)
class CiderEvidence:
    """B 提供的可追溯中间证据；D 不在此复现 CIDER。"""
    similarities: tuple[float, ...]
    statistic: float
    statistic_name: str
    threshold: float
    comparison: str
    config_id: str
    reproduction: str

    def __post_init__(self) -> None:
        if len(self.similarities) < 2:
            raise ValueError("CIDER 至少提供原图和一个去噪阶段的相似度")
        for value in (*self.similarities, self.statistic, self.threshold):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("CIDER 原始统计量必须是有限数值")
        if self.comparison not in {"ge", "le"}:
            raise ValueError("CIDER comparison 必须是 ge 或 le")
        if not self.statistic_name or not self.config_id:
            raise ValueError("CIDER 需提供 statistic_name 和 config_id")
        if self.reproduction not in {"original", "adapted", "mock"}:
            raise ValueError("CIDER reproduction 必须是 original/adapted/mock")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CiderEvidence":
        return cls(tuple(data["similarities"]), data["statistic"], str(data["statistic_name"]),
                   data["threshold"], str(data["comparison"]), str(data["config_id"]), str(data["reproduction"]))


@dataclass(slots=True, frozen=True)
class ImageEvidence:
    sample_id: str
    available: bool
    ocr_text: str = ""
    ocr_status: str = "unavailable"
    visual_score: float | None = None
    visual_features: dict[str, float] = field(default_factory=dict)
    regions: tuple[TextRegion, ...] = ()
    evidence: tuple[EvidenceItem, ...] = ()
    warnings: tuple[str, ...] = ()
    module_version: str = "unknown"
    cider: CiderEvidence | None = None
    schema_version: str = "legacy-image-evidence-v1"
    ocr_quality: dict[str, Any] = field(default_factory=dict)
    visual_description: str | None = None
    visual_semantic_evidence: tuple[dict[str, Any], ...] = ()
    joint_risk_label: str | None = None
    joint_raw_score: float | None = None
    image_text_risk_score: float | None = None
    injection_candidate: bool | None = None
    perturbation_score: float | None = None
    branch_states: dict[str, dict[str, Any]] = field(default_factory=dict)
    uncertainty_reasons: tuple[str, ...] = ()
    truncated: bool = False
    budget_exceeded: bool = False
    config_id: str | None = None
    model_revision: dict[str, str] = field(default_factory=dict)
    image_sha256: str | None = None
    request_sha256: str | None = None
    input_manifest_sha256: str | None = None
    image_size: tuple[int, int] | None = None
    coordinate_system: str | None = None
    exif_transform: str | None = None
    views: tuple[dict[str, Any], ...] = ()
    evidence_region_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.sample_id or not self.sample_id.strip():
            raise ValueError("ImageEvidence.sample_id 不能为空")
        if self.ocr_status not in VALID_OCR_STATUSES:
            raise ValueError(f"未知 ocr_status：{self.ocr_status}")
        _score(self.visual_score, "ImageEvidence.visual_score")
        if self.schema_version not in {"legacy-image-evidence-v1", "B-visual-guard-v2"}:
            raise ValueError("unknown image evidence schema")
        if self.joint_raw_score is not None and (type(self.joint_raw_score) not in (int, float)
                                                 or not math.isfinite(self.joint_raw_score)):
            raise ValueError("joint_raw_score must be finite; it is not a probability")
        for name in ("image_text_risk_score", "perturbation_score"):
            _score(getattr(self, name), f"ImageEvidence.{name}")
        for name, value in self.visual_features.items():
            _score(value, f"ImageEvidence.visual_features.{name}")
        if not self.available and self.ocr_status not in {"failed", "unavailable"}:
            raise ValueError("图像模块不可用时 ocr_status 必须为 failed 或 unavailable")
        if not self.available and (
            self.ocr_text
            or self.visual_score is not None
            or self.visual_features
            or self.regions
            or self.cider is not None
            or any(getattr(self, name) is not None for name in ("joint_raw_score", "image_text_risk_score", "perturbation_score"))
        ):
            raise ValueError("图像模块不可用时不得携带 OCR 或视觉分数")

    @classmethod
    def unavailable(cls, sample_id: str, reason: str) -> "ImageEvidence":
        return cls(
            sample_id=sample_id,
            available=False,
            ocr_status="unavailable",
            warnings=(reason,),
            module_version="unavailable",
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ImageEvidence":
        from .v2_contract import prepare_image_record
        data = prepare_image_record(data)
        features: dict[str, float] = {}
        for key, value in dict(data.get("visual_features", {})).items():
            score = _score(value, f"ImageEvidence.visual_features.{key}", optional=False)
            features[str(key)] = float(score)
        return cls(
            sample_id=str(data["sample_id"]),
            available=_boolean(data.get("available"), "ImageEvidence.available"),
            ocr_text=str(data.get("ocr_text", "")),
            ocr_status=str(data.get("ocr_status", "unavailable")),
            visual_score=_score(data.get("visual_score"), "ImageEvidence.visual_score"),
            visual_features=features,
            regions=tuple(TextRegion.from_dict(x) for x in data.get("regions", ())),
            evidence=tuple(EvidenceItem.from_dict(x) for x in data.get("evidence", ())),
            warnings=tuple(str(x) for x in data.get("warnings", ())),
            module_version=str(data.get("module_version", "unknown")),
            cider=CiderEvidence.from_dict(data["cider"]) if data.get("cider") is not None else None,
            schema_version=str(data.get("schema_version", "legacy-image-evidence-v1")),
            ocr_quality=dict(data.get("ocr_quality", {})),
            visual_description=data.get("visual_description"),
            visual_semantic_evidence=tuple(dict(x) for x in data.get("visual_semantic_evidence", ())),
            joint_risk_label=data.get("joint_risk_label", "uncertain" if data.get("schema_version") == "B-visual-guard-v2" else None),
            joint_raw_score=data.get("joint_raw_score"),
            image_text_risk_score=_score(data.get("image_text_risk_score"), "ImageEvidence.image_text_risk_score"),
            injection_candidate=data.get("injection_candidate"),
            perturbation_score=_score(data.get("perturbation_score"), "ImageEvidence.perturbation_score"),
            branch_states={str(k): dict(v) for k, v in dict(data.get("branch_states", {})).items()},
            uncertainty_reasons=tuple(str(x) for x in data.get("uncertainty_reasons", ())),
            truncated=bool(data.get("truncated", False)), budget_exceeded=bool(data.get("budget_exceeded", False)),
            config_id=data.get("config_id"), model_revision={str(k): str(v) for k, v in dict(data.get("model_revision", {})).items()},
            image_sha256=data.get("image_sha256"), request_sha256=data.get("request_sha256"),
            input_manifest_sha256=data.get("input_manifest_sha256"),
            image_size=tuple(data["image_size"]) if data.get("image_size") else None,
            coordinate_system=data.get("coordinate_system"), exif_transform=data.get("exif_transform"),
            views=tuple(dict(v) for v in data.get("views", ())),
            evidence_region_ids=tuple(data.get("evidence_region_ids", ())),
        )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True, frozen=True)
class TextEvidence:
    sample_id: str
    available: bool
    user_text_score: float | None = None
    ocr_text_score: float | None = None
    combined_text_score: float | None = None
    evidence: tuple[EvidenceItem, ...] = ()
    warnings: tuple[str, ...] = ()
    module_version: str = "unknown"
    config_id: str | None = None
    input_provenance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.sample_id or not self.sample_id.strip():
            raise ValueError("TextEvidence.sample_id 不能为空")
        _score(self.user_text_score, "TextEvidence.user_text_score")
        _score(self.ocr_text_score, "TextEvidence.ocr_text_score")
        _score(self.combined_text_score, "TextEvidence.combined_text_score")
        if not isinstance(self.input_provenance, dict):
            raise ValueError("TextEvidence.input_provenance 必须是对象")
        if self.config_id is not None and (not isinstance(self.config_id, str) or not self.config_id.strip()):
            raise ValueError("TextEvidence.config_id 必须是非空字符串或 null")
        if self.available and all(
            value is None
            for value in (
                self.user_text_score,
                self.ocr_text_score,
                self.combined_text_score,
            )
        ):
            raise ValueError("文本模块 available=true 时至少应提供一个风险分数")
        if not self.available and any(
            value is not None
            for value in (
                self.user_text_score,
                self.ocr_text_score,
                self.combined_text_score,
            )
        ):
            raise ValueError("文本模块不可用时不得携带风险分数")

    @classmethod
    def unavailable(cls, sample_id: str, reason: str) -> "TextEvidence":
        return cls(
            sample_id=sample_id,
            available=False,
            warnings=(reason,),
            module_version="unavailable",
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TextEvidence":
        return cls(
            sample_id=str(data["sample_id"]),
            available=_boolean(data.get("available"), "TextEvidence.available"),
            user_text_score=_score(
                data.get("user_text_score"), "TextEvidence.user_text_score"
            ),
            ocr_text_score=_score(
                data.get("ocr_text_score"), "TextEvidence.ocr_text_score"
            ),
            combined_text_score=_score(
                data.get("combined_text_score"), "TextEvidence.combined_text_score"
            ),
            evidence=tuple(EvidenceItem.from_dict(x) for x in data.get("evidence", ())),
            warnings=tuple(str(x) for x in data.get("warnings", ())),
            module_version=str(data.get("module_version", "unknown")),
            config_id=data.get("config_id"),
            input_provenance=data.get("input_provenance", {}),
        )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True, frozen=True)
class FusionResult:
    sample_id: str
    label_name: str
    prediction: int | None
    risk_score: float | None
    threshold: float
    mode: str
    component_scores: dict[str, float | None]
    effective_weights: dict[str, float]
    risk_sources: tuple[EvidenceItem, ...] = ()
    warnings: tuple[str, ...] = ()
    fusion_config_id: str = "unknown"
    decision_rule: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.label_name not in VALID_LABELS:
            raise ValueError(f"未知 label_name：{self.label_name}")
        if self.prediction not in {0, 1, None}:
            raise ValueError("prediction 必须是 0、1 或 null")
        _score(self.risk_score, "FusionResult.risk_score")
        _score(self.threshold, "FusionResult.threshold", optional=False)

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["prediction_target"] = "image_adversarial" if self.mode == "image_only" else "overall_risk"
        return data


@runtime_checkable
class ImageEvidenceProvider(Protocol):
    name: str
    version: str

    def analyze(self, request: DetectionRequest) -> ImageEvidence:
        """读取图片并返回 B 约定的证据。"""


@runtime_checkable
class TextEvidenceProvider(Protocol):
    name: str
    version: str

    def analyze(
        self, request: DetectionRequest, image_evidence: ImageEvidence
    ) -> TextEvidence:
        """分析用户文字与 OCR 文字并返回 C 约定的证据。"""


def validate_image_path(request: DetectionRequest) -> Path | None:
    if request.image_path is None:
        return None
    path = Path(request.image_path)
    if not path.is_file():
        raise FileNotFoundError(f"图片不存在：{path}")
    return path

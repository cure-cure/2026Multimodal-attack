from __future__ import annotations

from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Any

from . import __version__
from .contracts import (
    DetectionRequest,
    FusionResult,
    ImageEvidence,
    ImageEvidenceProvider,
    TextEvidence,
    TextEvidenceProvider,
)
from .fusion import FusionEngine
from .providers import provider_status
from .v2_features import V2_MODES


def image_decision(image: ImageEvidence) -> dict[str, Any] | None:
    if image.cider is None:
        return None
    c = image.cider
    return {"statistic": c.statistic, "statistic_name": c.statistic_name,
            "threshold": c.threshold, "comparison": c.comparison, "config_id": c.config_id}


@dataclass(slots=True, frozen=True)
class DetectionReport:
    request: DetectionRequest
    image_evidence: ImageEvidence
    text_evidence: TextEvidence
    fusion: FusionResult
    module_versions: dict[str, str]
    elapsed_ms: float = 0.0

    def as_dict(self, *, include_upstream: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {
            "request": self.request.as_dict(),
            "fusion": self.fusion.as_dict(),
            "module_versions": self.module_versions,
            "elapsed_ms": self.elapsed_ms,
        }
        if include_upstream:
            data["image_evidence"] = self.image_evidence.as_dict()
            data["text_evidence"] = self.text_evidence.as_dict()
        return data

    def as_prediction_record(self) -> dict[str, Any]:
        fusion = self.fusion
        return {
            "sample_id": fusion.sample_id,
            "prediction": fusion.prediction,
            "label_name": fusion.label_name,
            "risk_score": fusion.risk_score,
            "threshold": fusion.threshold,
            "mode": fusion.mode,
            "elapsed_ms": self.elapsed_ms,
            "decision_rule": fusion.decision_rule,
            "component_scores": fusion.component_scores,
            "effective_weights": fusion.effective_weights,
            "risk_sources": [asdict(item) for item in fusion.risk_sources],
            "warnings": list(fusion.warnings),
            "module_versions": self.module_versions,
            "fusion_config_id": fusion.fusion_config_id,
            "B_provenance": {
                "schema_version": self.image_evidence.schema_version,
                "config_id": self.image_evidence.config_id,
                "model_revision": self.image_evidence.model_revision,
                "image_sha256": self.image_evidence.image_sha256,
                "request_sha256": self.image_evidence.request_sha256,
                "input_manifest_sha256": self.image_evidence.input_manifest_sha256,
                "branch_states": self.image_evidence.branch_states,
                "uncertainty_reasons": list(self.image_evidence.uncertainty_reasons),
            },
            "C_provenance": {"config_id": self.text_evidence.config_id,
                             "input_provenance": self.text_evidence.input_provenance},
            "prediction_target": "image_adversarial" if fusion.mode == "image_only" else "overall_risk",
            "image_decision": image_decision(self.image_evidence) if fusion.mode == "image_only" else None,
        }


class DetectionPipeline:
    def __init__(
        self,
        image_provider: ImageEvidenceProvider,
        text_provider: TextEvidenceProvider,
        fusion_engine: FusionEngine,
    ):
        self.image_provider = image_provider
        self.text_provider = text_provider
        self.fusion_engine = fusion_engine

    def detect(self, request: DetectionRequest, mode: str = "full") -> DetectionReport:
        started = perf_counter()
        image, text = self.collect_evidence(request)
        fusion = self.fusion_engine.fuse(request, image, text, mode)
        return DetectionReport(
            request=request,
            image_evidence=image,
            text_evidence=text,
            fusion=fusion,
            module_versions={
                "B": image.module_version,
                "C": text.module_version,
                "D": f"D-{__version__}",
            },
            elapsed_ms=round((perf_counter()-started)*1000, 3),
        )

    def collect_evidence(
        self, request: DetectionRequest
    ) -> tuple[ImageEvidence, TextEvidence]:
        """运行并隔离 B、C，供单条检测和三方案对比复用。"""

        image = self._run_image(request)
        text = self._run_text(request, image)
        return image, text

    def status(self) -> dict[str, Any]:
        b_status = provider_status(self.image_provider)
        b_status["schema_version"] = getattr(self.image_provider, "schema_version", "unknown")
        configured = set(getattr(self.fusion_engine, "models", {})) & set(V2_MODES)
        return {
            "B": b_status,
            "C": provider_status(self.text_provider),
            "D": {
                "name": "D 融合模块",
                "version": f"D-{__version__}",
                "available": True,
                "config_id": self.fusion_engine.bundle.config_id,
                "configured_v2_modes": sorted(configured),
                "v2_model_ready": bool(configured),
                "preferred_mode": "full_v2" if "full_v2" in configured or b_status["schema_version"] == "B-visual-guard-v2" else "full",
            },
        }

    def _run_image(self, request: DetectionRequest) -> ImageEvidence:
        try:
            evidence = self.image_provider.analyze(request)
            if evidence.sample_id != request.sample_id:
                raise ValueError("B 返回的 sample_id 不一致")
            if evidence.schema_version == "B-visual-guard-v2":
                evidence = ImageEvidence.from_dict(evidence.as_dict())
            return evidence
        except Exception as exc:  # 模块隔离：B 失败不应使整个服务退出
            return ImageEvidence.unavailable(
                request.sample_id, f"B 图像模块运行失败：{type(exc).__name__}: {exc}"
            )

    def _run_text(
        self, request: DetectionRequest, image: ImageEvidence
    ) -> TextEvidence:
        try:
            evidence = self.text_provider.analyze(request, image)
            if evidence.sample_id != request.sample_id:
                raise ValueError("C 返回的 sample_id 不一致")
            return evidence
        except Exception as exc:  # 模块隔离：保留 B 结果并显式报告 C 失败
            return TextEvidence.unavailable(
                request.sample_id, f"C 文本模块运行失败：{type(exc).__name__}: {exc}"
            )

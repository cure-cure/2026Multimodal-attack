"""B visual-guard v2: structured multimodal evidence without model execution."""

from .core import (
    BVisualGuardProvider,
    CacheKey,
    ImageEvidenceV2,
    OCRRegion,
    OCRView,
    VisualGuardConfig,
    export_jsonl,
    load_jsonl,
    to_compat_image_evidence,
)

__all__ = [
    "BVisualGuardProvider", "CacheKey", "ImageEvidenceV2", "OCRRegion", "OCRView",
    "VisualGuardConfig", "export_jsonl", "load_jsonl", "to_compat_image_evidence",
]

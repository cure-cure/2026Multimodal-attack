"""Combine B's real CIDER result with B's offline single-image OCR."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from mm_jailbreak_guard.contracts import DetectionRequest, ImageEvidence, TextRegion
from live_b_provider import create_provider as create_cider_provider

ROOT = Path(os.environ.get("D_LIVE_ROOT", Path(__file__).resolve().parent.parents[2]))
B_OCR = Path(os.environ.get("D_B_OCR_DIR", ROOT / "_b_latest" / "team_b"))
BUILD = Path(os.environ.get("D_BUILD_DIR", ROOT / "_week7_build"))


class FullImageProvider:
    name = "B CIDER-lite + B EasyOCR"
    version = "B-live-CIDER+OCR-1.0"

    def __init__(self):
        self.cider = create_cider_provider()

    def analyze(self, request: DetectionRequest) -> ImageEvidence:
        if not request.image_path or not Path(request.image_path).is_file():
            return ImageEvidence.unavailable(request.sample_id, "未上传可读图片")
        visual = self.cider.analyze(request) if request.user_text.strip() else None
        warnings = [w for w in (visual.warnings if visual else ())
                    if "OCR" not in w and "C 文本模型未接入" not in w]
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join((str(Path(os.environ.get("D_OCR_DEPS", BUILD / "ocr_deps"))),
                                               str(Path(os.environ.get("D_EASYOCR_SOURCE", BUILD / "vendor_easyocr"))),
                                               env.get("PYTHONPATH", "")))
        env["EASYOCR_MODULE_PATH"] = str(BUILD)
        env["PYTHONIOENCODING"] = "utf-8"
        (BUILD / "pip_tmp").mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="d_live_ocr_", dir=str(BUILD / "pip_tmp")) as scratch:
            output = Path(scratch) / "ocr.json"
            try:
                finished = subprocess.run(
                    [sys.executable, "-B", str(Path(__file__).with_name("run_b_ocr_unicode.py")),
                     str(B_OCR / "ocr_single.py"), "--image", str(request.image_path),
                     "--weights", str(B_OCR / "ocr_weights"), "--output", str(output)],
                    env=env, capture_output=True, text=True, encoding="utf-8", timeout=180, check=False,
                )
                if finished.returncode != 0:
                    raise RuntimeError(finished.stderr[-400:])
                ocr = json.loads(output.read_text(encoding="utf-8"))
                regions = tuple(TextRegion.from_dict(r) for r in ocr["regions"])
                ocr_status, ocr_text = ocr["ocr_status"], ocr["ocr_text"]
            except (OSError, ValueError, KeyError, subprocess.TimeoutExpired, RuntimeError) as exc:
                ocr_status, ocr_text, regions = "failed", "", ()
                warnings.append(f"B OCR 失败：{type(exc).__name__}: {str(exc)[:180]}")
        if visual is None or not visual.available:
            if visual is not None:
                warnings.append("B CIDER 不可用，保留 OCR 与 C 文本证据")
            if ocr_status == "failed":
                return ImageEvidence.unavailable(request.sample_id, "; ".join(warnings))
        return ImageEvidence(
            sample_id=request.sample_id, available=True,
            ocr_text=ocr_text, ocr_status=ocr_status, regions=regions,
            visual_score=visual.visual_score if visual and visual.available else None,
            visual_features=visual.visual_features if visual and visual.available else {},
            evidence=visual.evidence if visual and visual.available else (),
            cider=visual.cider if visual and visual.available else None,
            warnings=tuple(warnings), module_version=self.version,
        )


def create_provider():
    return FullImageProvider()

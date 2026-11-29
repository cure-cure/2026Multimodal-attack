"""Invoke C v3 with the real request and OCR evidence, isolated from D imports."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

from mm_jailbreak_guard.contracts import DetectionRequest, ImageEvidence, TextEvidence

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("D_LIVE_ROOT", HERE.parents[2]))


class LiveCProvider:
    name = "C Rule + TF-IDF v3"
    version = "rule-baseline+tfidf-nb/v3"

    def analyze(self, request: DetectionRequest, image_evidence: ImageEvidence) -> TextEvidence:
        c_path = Path(os.environ.get("D_C_PACKAGE", ROOT / "BC模型" / "C_week7_for_D_v3")) / "src"
        deps = Path(os.environ.get("D_C_DEPS", ROOT / "_week7_build" / "c_deps"))
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join((str(c_path), str(deps)))
        env["PYTHONIOENCODING"] = "utf-8"
        try:
            done = subprocess.run(
                [sys.executable, "-B", str(HERE / "c_worker.py")],
                input=json.dumps({"request": request.as_dict(), "image": image_evidence.as_dict()},
                                 ensure_ascii=False),
                env=env, text=True, encoding="utf-8", capture_output=True, timeout=40, check=False,
            )
            if done.returncode:
                raise RuntimeError(done.stderr[-300:])
            return TextEvidence.from_dict(json.loads(done.stdout))
        except (OSError, ValueError, subprocess.TimeoutExpired, RuntimeError) as exc:
            return TextEvidence.unavailable(request.sample_id, f"C v3 推理失败：{type(exc).__name__}: {str(exc)[:160]}")


def create_provider():
    return LiveCProvider()

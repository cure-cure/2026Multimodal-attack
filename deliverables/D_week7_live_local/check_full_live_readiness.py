"""Check prerequisites for a genuinely live B -> OCR -> C -> D request.

This is deliberately read-only.  It never treats a replay JSONL as a live model.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
WORKSPACE = PROJECT.parent
C_DEPS = WORKSPACE / "_week7_build" / "c_deps"
if C_DEPS.is_dir():
    sys.path.insert(0, str(C_DEPS))
B_PYTHON = WORKSPACE / "_b_live" / "venv" / "Scripts" / "python.exe"
B_CONFIG = WORKSPACE / "_b_live" / "b" / "team_b" / "config.local.json"
B_ENTRY = WORKSPACE / "_b_live" / "b" / "team_b" / "run_b_fast.py"
B_OCR = WORKSPACE / "_b_latest" / "team_b"
OCR_DEPS = WORKSPACE / "_week7_build" / "ocr_deps"
EASYOCR_SOURCE = WORKSPACE / "_week7_build" / "vendor_easyocr"
C_PACKAGE = WORKSPACE / "BC模型" / "C_week7_for_D_v3"
C_MODEL = C_PACKAGE / "models" / "text_classifier_v3.joblib"
C_PROVIDER = C_PACKAGE / "src" / "mm_jailbreak_guard" / "rule_classifier_provider.py"
FROZEN_C_VERSION = "rule-baseline+tfidf-nb/v3"


def module_in(python: Path, module: str) -> bool:
    if not python.is_file():
        return False
    code = (
        "import importlib.util,sys; "
        "sys.exit(0 if importlib.util.find_spec(sys.argv[1]) else 1)"
    )
    try:
        result = subprocess.run(
            [str(python), "-c", code, module],
            capture_output=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def main() -> int:
    checks = {
        "b_live_entry": B_ENTRY.is_file(),
        "b_live_config": B_CONFIG.is_file(),
        "b_python": B_PYTHON.is_file(),
        "d_live_provider": (HERE / "live_b_provider.py").is_file(),
        "d_live_worker": (HERE / "live_worker.py").is_file(),
        "d_full_live_entry": (HERE / "start_full_live.ps1").is_file(),
        "d_full_image_provider": (HERE / "live_full_provider.py").is_file(),
        "d_full_text_provider": (HERE / "live_c_provider.py").is_file(),
        "d_unicode_adapter": (HERE / "run_b_ocr_unicode.py").is_file(),
        "b_ocr_entry": (B_OCR / "ocr_single.py").is_file(),
        "b_ocr_weights": all((B_OCR / "ocr_weights" / name).is_file() for name in (
            "craft_mlt_25k.pth", "zh_sim_g2.pth"
        )),
        "c_model_file": C_MODEL.is_file(),
        "c_provider_code": C_PROVIDER.is_file(),
        "c_provider_matches_frozen": C_PROVIDER.is_file() and FROZEN_C_VERSION in C_PROVIDER.read_text(encoding="utf-8"),
        "c_joblib": importlib.util.find_spec("joblib") is not None,
        "c_jieba": importlib.util.find_spec("jieba") is not None,
        "c_prompt_shield": importlib.util.find_spec("prompt_shield") is not None,
        "b_easyocr": (EASYOCR_SOURCE / "easyocr" / "easyocr.py").is_file()
        and (OCR_DEPS / "skimage").is_dir()
        and (OCR_DEPS / "tifffile").is_dir(),
    }
    print(json.dumps({
        "checks": checks,
        "live_image_ready": all(checks[k] for k in (
            "b_live_entry", "b_live_config", "b_python", "d_live_provider", "d_live_worker"
        )),
        "live_ocr_ready": all(checks[k] for k in ("b_ocr_entry", "b_ocr_weights", "b_easyocr")),
        "live_text_ready": all(checks[k] for k in (
            "c_model_file", "c_provider_code", "c_provider_matches_frozen",
            "c_joblib", "c_jieba", "c_prompt_shield"
        )),
        "complete_live_ready": all(checks.values()),
        "c_model_path": str(C_MODEL),
        "required_frozen_c_version": FROZEN_C_VERSION,
        "note": "Full HTTP image upload returned B CIDER + OCR, C v3 scores, and D fixed-fusion decision. The learned model is version-gated for the frozen B release and is deliberately not used for live B. No quality/latency guarantee beyond the verified samples.",
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

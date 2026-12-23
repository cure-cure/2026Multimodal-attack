"""Prepare local paths and check imports without loading any model weights."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PROJECT = REPO.parent
EXTRACTED = PROJECT / "B_deploy_updated_20261109_extracted"
OCR_NAMES = {"det": "PP-OCRv5_server_det", "rec": "PP-OCRv5_server_rec",
             "doc_ori": "PP-LCNet_x1_0_doc_ori", "textline_ori": "PP-LCNet_x1_0_textline_ori"}


def prepare():
    models = PROJECT / "models"
    paths = {}
    for name, stem in OCR_NAMES.items():
        destination = models/"ppocrv5"/(stem+"_infer")
        if not (destination/"inference.pdiparams").is_file():
            archive = models/"ppocrv5"/(stem+"_infer.tar")
            with tarfile.open(archive) as source:
                # Trusted fixed model archive; reject symlinks/path traversal anyway.
                source.extractall(models/"ppocrv5", filter="data")
        if not (destination/"inference.pdiparams").is_file():
            raise FileNotFoundError(destination/"inference.pdiparams")
        paths[name] = str(destination)
    qwen = models/"qwen3-vl-8b-instruct"
    index = json.loads((qwen/"model.safetensors.index.json").read_text())
    required = set(index["weight_map"].values()) | {
        "config.json", "preprocessor_config.json", "tokenizer.json",
        "tokenizer_config.json", "chat_template.json"}
    missing = [name for name in required if not (qwen/name).is_file()]
    if missing:
        raise FileNotFoundError(f"incomplete Qwen runtime snapshot: {missing}")
    legacy = json.loads((EXTRACTED/"team_b/config.actual.json").read_text())
    legacy.update(encoder_path=str(EXTRACTED/"team_b/lite_models_fast/llava-1.5-7b-hf"),
                  diffusion_path=str(EXTRACTED/"team_b/lite_models_fast/256x256_diffusion_uncond.pt"),
                  upstream_code=str(EXTRACTED/"CIDER/code"),
                  config_id=legacy["config_id"]+"-frozen-score-v1")
    cider_path = HERE/"runtime.cider.local.json"
    if cider_path.exists() and json.loads(cider_path.read_text()) != legacy:
        raise FileExistsError(f"preserving edited configuration: {cider_path}")
    cider_path.write_text(json.dumps(legacy, indent=2)+"\n")
    calibration = REPO/"team_b/reports/B_VISUAL_SCORE_CALIBRATION.json"
    revision = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
    vlm = {"python": str(PROJECT/".venv-b-vlm/bin/python"),
           "revision": revision, "model_path": str(qwen),
           "max_input_tokens": 8192, "max_new_tokens": 512}
    config = {"config_id": "B-v2-local-runtime-1",
              "cache_dir": str(PROJECT/"cache/b-visual-guard-v2"),
              "budgets": {"timeout_seconds": 300, "max_pixels": 8000000,
                          "max_regions": 256, "max_views": 20,
                          "tile_size": 1024, "tile_overlap": 128},
              "backends": {
                  "ocr": {"python": str(PROJECT/".venv-b-ocr/bin/python"),
                          "revision": "PP-OCRv5-paddle3.0.0-four-pinned-tars",
                          "models": paths, "device": "cpu"},
                  "semantic": dict(vlm),
                  "joint": dict(vlm),
                  "cider": {"python": "/root/miniconda3/bin/python",
                            "revision": "legacy-CIDER-lite-frozen-score-v1",
                            "config_path": str(cider_path),
                            "calibration_path": str(calibration)}}}
    target = HERE/"runtime.local.json"
    if target.exists() and json.loads(target.read_text()) != config:
        raise FileExistsError(f"preserving edited configuration: {target}")
    target.write_text(json.dumps(config, indent=2)+"\n")
    return target, config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-imports", action="store_true")
    parser.add_argument("--check-gpu", action="store_true")
    args = parser.parse_args()
    target, config = prepare()
    status = {"config": str(target), "model_files": "present_not_full_rehashed",
              "inference_performed": False}
    if args.check_imports:
        checks = {
            "ocr": "from paddleocr import PaddleOCR; import paddle; print(paddle.__version__)",
            "joint": "from transformers import Qwen3VLForConditionalGeneration, AutoProcessor; import torch; print(torch.__version__)",
            "cider": "import torch, transformers, safetensors; print(torch.__version__, transformers.__version__)",
        }
        status["imports"] = {}
        for branch, command in checks.items():
            result = subprocess.run([config["backends"][branch]["python"], "-c", command],
                                    capture_output=True, text=True, timeout=120)
            status["imports"][branch] = {"ok": result.returncode == 0,
                                         "output": result.stdout[-500:],
                                         "error": result.stderr[-1000:] if result.returncode else ""}
        if not all(item["ok"] for item in status["imports"].values()):
            print(json.dumps(status, ensure_ascii=False, indent=2))
            raise SystemExit(1)
    if args.check_gpu:
        command = ("import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; "
                   "print(torch.cuda.get_device_name(0), torch.cuda.mem_get_info())")
        subprocess.run([config["backends"]["joint"]["python"], "-c", command], check=True)
    print(json.dumps(status, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

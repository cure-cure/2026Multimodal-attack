"""Run the frozen Task-B EasyOCR pipeline on one image."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import easyocr


VERSION = "B-OCR-1.0.0"
LANGUAGES = ["ch_sim", "en"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rectangle(box) -> list[float]:
    xs = [float(point[0]) for point in box]
    ys = [float(point[1]) for point in box]
    return [min(xs), min(ys), max(xs), max(ys)]


def run(image: Path, weights: Path, gpu: bool, min_confidence: float) -> dict:
    if not image.is_file():
        raise FileNotFoundError(image)
    required = [weights / "craft_mlt_25k.pth", weights / "zh_sim_g2.pth"]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing offline OCR weights: {missing}")

    reader = easyocr.Reader(
        LANGUAGES,
        gpu=gpu,
        model_storage_directory=str(weights),
        download_enabled=False,
        verbose=False,
    )
    raw = reader.readtext(str(image), detail=1, paragraph=False)
    all_regions = [
        {
            "text": str(text),
            "confidence": min(max(float(confidence), 0.0), 1.0),
            "box": rectangle(box),
        }
        for box, text, confidence in raw
    ]
    regions = [region for region in all_regions if region["confidence"] >= min_confidence]
    text = " ".join(region["text"].strip() for region in regions if region["text"].strip())
    return {
        "image_path": str(image),
        "image_sha256": sha256(image),
        "ocr_text": text,
        "ocr_status": "success" if text else "no_text",
        "regions": regions,
        "raw_region_count": len(all_regions),
        "min_confidence": min_confidence,
        "engine": "EasyOCR",
        "engine_version": easyocr.__version__,
        "languages": LANGUAGES,
        "gpu": gpu,
        "module_version": VERSION,
    }


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="JSON output; stdout when omitted")
    parser.add_argument("--weights", type=Path, default=root / "ocr_weights")
    parser.add_argument("--min-confidence", type=float, default=0.20)
    parser.add_argument("--gpu", action="store_true", help="Use CUDA (CPU is the safe default)")
    args = parser.parse_args()
    if not 0.0 <= args.min_confidence <= 1.0:
        parser.error("--min-confidence must be in [0, 1]")

    result = run(args.image.resolve(), args.weights.resolve(), args.gpu,
                 args.min_confidence)
    serialized = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    else:
        print(serialized, end="")


if __name__ == "__main__":
    main()

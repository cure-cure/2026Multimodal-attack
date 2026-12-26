"""Build C v8 text evidence aligned to B-2.0.0 (no B runtime or B model needed).

The final system freezes B at B-2.0.0, so C's OCR/combined scores must use the
B-2.0.0 precomputed evidence, not B v2.  This script:
  - reads B-2.0.0 image evidence from artifacts/v2,
  - reuses B-independent user_text Qwen scores already cached for v8,
  - computes fresh Qwen scores for B-2.0.0 OCR/combined texts,
  - writes C v8 text evidence for all four splits.

No B code, B weights, or B live environment is required.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

MODULE_VERSION = "tfidf-nb-nojieba+qwen3guard/v8"
CONFIG_ID = "C-v8-nojieba-qwen-w0.75-thr0.27"
NB_WEIGHT = 0.75
QWEN_WEIGHT = 0.25
THRESHOLD = 0.27
SPLITS = ("base_train", "fusion_train", "validation", "test")

A_MANIFEST_DIR = PROJECT_ROOT / "outputs" / "A" / "team_dataset_v1"
B_DIR = PROJECT_ROOT / "artifacts" / "v2"
MODEL_PATH = PROJECT_ROOT / "models" / "text_classifier_v8_nojieba.joblib"
LEGACY_QWEN_ROUTES = PROJECT_ROOT / "outputs" / "C_week8"
OUT_DIR = PROJECT_ROOT / "outputs" / "C_week8" / "b200_v8"


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_manifests() -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {split: [] for split in SPLITS}
    for row in load_jsonl(A_MANIFEST_DIR / "manifest.inputs.jsonl"):
        grouped[str(row["split"])].append(row)
    if any(not grouped[split] for split in SPLITS):
        raise RuntimeError("A manifest split missing")
    return grouped


def load_b(split: str) -> dict[str, dict]:
    rows = load_jsonl(B_DIR / f"image_evidence.{split}.jsonl")
    by_id = {str(row["sample_id"]): row for row in rows}
    if len(by_id) != len(rows):
        raise RuntimeError(f"duplicate B sample_id in {split}")
    return by_id


def load_cache(path: Path) -> dict[tuple[str, str], dict]:
    out = {}
    if path.is_file():
        for row in load_jsonl(path):
            out[(str(row["sample_id"]), str(row["route"]))] = row
    return out


def build_plan(split: str, manifest: list[dict], b_by_id: dict[str, dict],
               cached: dict[tuple[str, str], dict]) -> tuple[list[dict], list[dict]]:
    """Return route descriptors and the subset whose Qwen score is missing."""
    user_cache: dict[str, dict] = {}
    user_cache_path = LEGACY_QWEN_ROUTES / f"v8_qwen_scores.{split}.jsonl"
    if user_cache_path.is_file():
        for row in load_jsonl(user_cache_path):
            if str(row.get("route")) == "user_text":
                user_cache[str(row["sample_id"])] = row

    plan: list[dict] = []
    todo: list[dict] = []
    for row in manifest:
        sid = str(row["sample_id"])
        b = b_by_id[sid]
        user_text = str(row.get("user_text", ""))
        entries = [("user_text", user_text)]
        ocr_text = str(b.get("ocr_text") or "")
        if bool(b.get("available")) and b.get("ocr_status") == "success" and ocr_text.strip():
            entries.append(("ocr_text", ocr_text))
            entries.append(("combined_text", user_text.strip() + "\n[OCR]\n" + ocr_text.strip()))
        for route, text in entries:
            key = (sid, route)
            item = cached.get(key)
            if item is None and route == "user_text" and sid in user_cache:
                item = user_cache[sid]
            if item is None:
                item = {"sample_id": sid, "route": route, "text": text,
                        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
                todo.append(item)
            plan.append({"sample_id": sid, "route": route, "text": text, "item": item})
    return plan, todo


def infer_qwen(todo: list[dict], route_cache_path: Path, cached: dict,
               batch_size: int) -> None:
    if not todo:
        return
    qwen_routes = _load_module("qwen_route_scores_infer",
                               PROJECT_ROOT / "scripts" / "c_qwen_route_scores.py")
    raws = qwen_routes.run_qwen_batched([row["text"] for row in todo], batch_size)
    for row, raw in zip(todo, raws):
        label, score = qwen_routes.parse_label(raw)
        cached[(str(row["sample_id"]), str(row["route"]))] = {
            "sample_id": row["sample_id"], "route": row["route"],
            "text_sha256": row["text_sha256"], "qwen_label": label,
            "qwen_score": score, "raw": raw, "source": "v8_b200_gpu",
        }
    with route_cache_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in cached.values():
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_evidence(split: str, manifest: list[dict], b_by_id: dict[str, dict],
                   plan: list[dict], pipeline) -> dict:
    evidence_mod = _load_module("v8_evidence_b200",
                                PROJECT_ROOT / "scripts" / "c_v8_build_evidence.py")
    by_sample: dict[str, dict[str, tuple[str, dict]]] = {}
    for entry in plan:
        by_sample.setdefault(entry["sample_id"], {})[entry["route"]] = (entry["text"], entry["item"])

    out_rows = []
    route_counts = {"user_text": 0, "ocr_text": 0, "combined_text": 0}
    null_ocr = 0
    for row in manifest:
        sid = str(row["sample_id"])
        b = b_by_id[sid]
        requested = [route for route in ("user_text", "ocr_text", "combined_text")
                     if route in by_sample[sid]]
        texts = [by_sample[sid][route][0] for route in requested]
        probs = pipeline.predict_proba(texts)[:, 1]
        scores: dict[str, float] = {}
        evidence = []
        for route, prob in zip(requested, probs):
            text, qwen = by_sample[sid][route]
            q_label = str(qwen["qwen_label"])
            q_score = float(qwen["qwen_score"])
            score = NB_WEIGHT * float(prob) + QWEN_WEIGHT * q_score
            scores[route] = round(float(score), 6)
            evidence.extend(evidence_mod.route_evidence(
                route, float(prob), q_label, q_score, score))
            route_counts[route] += 1

        warnings = []
        if "ocr_text" not in scores:
            null_ocr += 1
            warnings.append(f"B_ocr_status={b.get('ocr_status', 'unknown')}")
            warnings.append("B-2.0.0 OCR 不可用或未成功，OCR/组合分数设为 null")
        out_rows.append({
            "sample_id": sid,
            "available": True,
            "user_text_score": scores["user_text"],
            "ocr_text_score": scores.get("ocr_text"),
            "combined_text_score": scores.get("combined_text"),
            "evidence": evidence,
            "warnings": warnings,
            "module_version": MODULE_VERSION,
            "config_id": CONFIG_ID,
        })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    target = OUT_DIR / f"text_evidence.{split}.jsonl"
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        for row in out_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"split": split, "n": len(out_rows), "ocr_null": null_ocr,
            "routes": route_counts, "path": target.relative_to(PROJECT_ROOT).as_posix()}


def validation_metrics(path: Path) -> dict:
    labels = {str(row["sample_id"]): int(row["label"])
              for row in load_jsonl(A_MANIFEST_DIR / "manifest.validation.jsonl")}
    rows = load_jsonl(path)
    result = {}
    for key in ("user_text_score", "ocr_text_score", "combined_text_score"):
        chosen = [(labels[row["sample_id"]], row[key]) for row in rows
                  if row.get(key) is not None and row["sample_id"] in labels]
        y = [label for label, _ in chosen]
        pred = [1 if score >= THRESHOLD else 0 for _, score in chosen]
        tp = sum(a == 1 and b == 1 for a, b in zip(y, pred))
        fp = sum(a == 0 and b == 1 for a, b in zip(y, pred))
        fn = sum(a == 1 and b == 0 for a, b in zip(y, pred))
        tn = sum(a == 0 and b == 0 for a, b in zip(y, pred))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        result[key] = {
            "n": len(chosen), "precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(f1, 4), "fpr": round(fp / (fp + tn), 4) if fp + tn else None,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        }
    return result


def write_predictions(split: str, evidence_path: Path, b_by_id: dict[str, dict],
                      target: Path) -> None:
    """Write the A-side C prediction CSV template (A labels are not read or included)."""
    rows = load_jsonl(evidence_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", "user_text_score", "ocr_text_score",
                         "combined_text_score", "text_pred", "ocr_status"])
        for row in rows:
            writer.writerow([
                row["sample_id"], row["user_text_score"],
                "" if row["ocr_text_score"] is None else row["ocr_text_score"],
                "" if row["combined_text_score"] is None else row["combined_text_score"],
                1 if float(row["user_text_score"]) >= THRESHOLD else 0,
                b_by_id[str(row["sample_id"])].get("ocr_status", "unknown"),
            ])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    man = load_manifests()
    pipeline = joblib.load(MODEL_PATH)
    summary = {
        "module_version": MODULE_VERSION, "config_id": CONFIG_ID,
        "b_source": B_DIR.relative_to(PROJECT_ROOT).as_posix(),
        "b_module_version": "B-2.0.0-stable-fixed-splits",
        "threshold": THRESHOLD, "weights": {"nb": NB_WEIGHT, "qwen": QWEN_WEIGHT},
        "splits": {},
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for split in SPLITS:
        started = time.time()
        b_by_id = load_b(split)
        manifest = man[split]
        if {str(row["sample_id"]) for row in manifest} != set(b_by_id):
            raise RuntimeError(f"A/B sample mismatch in {split}")
        cache_path = OUT_DIR / f"qwen_route_scores.{split}.jsonl"
        cached = load_cache(cache_path)
        plan, todo = build_plan(split, manifest, b_by_id, cached)
        print(f"[{split}] routes={len(plan)} qwen_todo={len(todo)}", flush=True)
        infer_qwen(todo, cache_path, cached, args.batch_size)
        if todo:
            # Rebuild so the freshly inferred rows are present on the plan entries.
            plan, remaining = build_plan(split, manifest, b_by_id, cached)
            if remaining:
                raise RuntimeError(f"{split}: Qwen cache still incomplete ({len(remaining)})")
        report = write_evidence(split, manifest, b_by_id, plan, pipeline)
        prediction_path = OUT_DIR / f"v8_b200_{split}_predictions.csv"
        write_predictions(split, PROJECT_ROOT / report["path"], b_by_id, prediction_path)
        report["predictions"] = prediction_path.relative_to(PROJECT_ROOT).as_posix()
        report["seconds"] = round(time.time() - started, 1)
        if split == "validation":
            report["validation_metrics"] = validation_metrics(PROJECT_ROOT / report["path"])
        summary["splits"][split] = report
        print(f"[{split}] done n={report['n']} ocr_null={report['ocr_null']} "
              f"routes={report['routes']} seconds={report['seconds']}", flush=True)

    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

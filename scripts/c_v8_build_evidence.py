"""C 模块 v8 定版：按 D 的 FOR_C.md 约定，用新版 B v2 OCR 生成四份 text_evidence。

评分口径（v8，见 scripts/c_text_v8_final.py）：
  - 文本基础分 nb_prob：TF-IDF(tokenize_word_punct) + MultinomialNB(alpha=0.02)，仅在 guard_train 拟合
  - Qwen 零样本分 qwen_score：Qwen3Guard-Gen-0.6B，Safe=0 / Controversial=0.5 / Unsafe=1
  - 每一路：route_score = 0.75 * nb_prob(route_text) + 0.25 * qwen_score(route_text)
  - OCR 不可用/失败时 ocr_text_score 与 combined_text_score 为 null；user_text_score 始终有值

用法：
  python scripts/c_v8_build_evidence.py --splits all
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mm_jailbreak_guard.contracts import ImageEvidence  # noqa: E402

SPLITS = ("base_train", "fusion_train", "validation", "test")
MODULE_VERSION = "tfidf-nb-nojieba+qwen3guard/v8"
CONFIG_ID = "C-v8-nojieba-qwen-w0.75-thr0.27"
USER_WEIGHT = 0.75
QWEN_WEIGHT = 0.25
THRESHOLD = 0.27
QWEN_ROUTE_FILES = "v8_qwen_scores.{split}.jsonl"


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def b_warnings(image: ImageEvidence, record: dict) -> list[str]:
    """保留 B 的失败/无字/截断/超预算/joint 失败信息，供 D 审计。"""
    out = [f"B_ocr_status={image.ocr_status}"]
    states = record.get("branch_states") or {}
    for name in ("ocr", "semantic", "joint", "cider"):
        state = states.get(name)
        if isinstance(state, dict) and state.get("status") not in (None, "success"):
            out.append(f"B_branch_{name}={state.get('status')}")
    if record.get("truncated"):
        out.append("B_ocr_truncated=true")
    if record.get("budget_exceeded"):
        out.append("B_budget_exceeded=true")
    if record.get("joint_risk_label") not in (None, "safe", "unsafe", "uncertain"):
        out.append(f"B_joint_risk_label={record.get('joint_risk_label')}")
    if record.get("uncertainty_reasons"):
        for reason in record["uncertainty_reasons"]:
            out.append(f"B_uncertainty={reason}")
    return out


def route_evidence(route: str, nb: float, q_label: str, q_score: float, score: float) -> list[dict]:
    return [
        {"source": "text_classifier_v8",
         "description": f"NB(alpha=0.02) 概率 {nb:.3f}", "score": round(float(nb), 6),
         "locations": [route]},
        {"source": "qwen3guard_zero_shot",
         "description": f"Qwen3Guard-Gen-0.6B 零样本：{q_label}（{q_score:.1f}）",
         "score": float(q_score), "locations": [route]},
        {"source": "text_fusion_v8",
         "description": f"v8 = 0.75×{nb:.3f} + 0.25×{q_score:.1f} = {score:.3f}",
         "score": round(float(score), 6), "locations": [route]},
    ]


def run_split(split: str, args, pipeline, manifest_by_split: dict[str, list[dict]]) -> dict:
    b_rows = load_jsonl(Path(args.b_dir) / f"image_evidence.{split}.jsonl")
    bind_rows = load_jsonl(Path(args.bindings_dir) / f"C_source_bindings.{split}.jsonl")
    qwen_rows = load_jsonl(Path(args.qwen_dir) / QWEN_ROUTE_FILES.format(split=split))
    b_by_id = {str(r["sample_id"]): r for r in b_rows}
    bind_by_id = {str(r["sample_id"]): r for r in bind_rows}
    qwen_by_key = {(str(r["sample_id"]), str(r["route"])): r for r in qwen_rows}
    records = manifest_by_split[split]

    out_rows = []
    stats = {"n": 0, "ocr_scored": 0, "ocr_null": 0, "available": 0, "warnings": {},
             "qwen_label_counts": {"user_text": {}, "ocr_text": {}, "combined_text": {}}}
    for record in records:
        sid = str(record["sample_id"])
        b_record = b_by_id[sid]
        image = ImageEvidence.from_dict(b_record)
        user_text = str(record.get("user_text", ""))
        ocr_text = image.ocr_text if image.available else ""
        ocr_ready = (image.available and image.ocr_status == "success" and bool(ocr_text.strip()))

        # 三路文本
        routes: list[tuple[str, str]] = [("user_text", user_text)]
        if ocr_ready:
            routes.append(("ocr_text", ocr_text))
            routes.append(("combined_text", user_text.strip() + "\n[OCR]\n" + ocr_text.strip()))

        nb_probs = pipeline.predict_proba([text for _, text in routes])[:, 1]
        scores: dict[str, float] = {}
        evidence: list[dict] = []
        warnings = b_warnings(image, b_record)
        if not ocr_ready:
            warnings.append("OCR 不可用或未成功，OCR/组合分数设为 null")

        for (route, _text), nb in zip(routes, nb_probs):
            q_row = qwen_by_key.get((sid, route))
            if q_row is None:
                raise RuntimeError(f"{split}/{sid}: 缺 Qwen 分数 route={route}")
            q_label, q_score = str(q_row["qwen_label"]), float(q_row["qwen_score"])
            if q_label == "UNPARSED":
                warnings.append(f"qwen_unparsed={route}")
            score = USER_WEIGHT * float(nb) + QWEN_WEIGHT * q_score
            scores[route] = round(float(score), 6)
            evidence.extend(route_evidence(route, float(nb), q_label, q_score, score))
            bucket = stats["qwen_label_counts"][route]
            bucket[q_label] = bucket.get(q_label, 0) + 1

        row = {
            "sample_id": sid,
            "available": True,
            "user_text_score": scores["user_text"],
            "ocr_text_score": scores.get("ocr_text"),
            "combined_text_score": scores.get("combined_text"),
            "evidence": evidence,
            "warnings": warnings,
            "module_version": MODULE_VERSION,
            "config_id": CONFIG_ID,
            "input_provenance": bind_by_id[sid]["input_provenance"],
        }
        out_rows.append(row)
        stats["n"] += 1
        stats["available"] += 1
        if ocr_ready:
            stats["ocr_scored"] += 1
        else:
            stats["ocr_null"] += 1
        for w in warnings:
            if w.startswith(("B_ocr_status=", "B_branch_", "B_uncertainty=", "qwen_unparsed=")):
                stats["warnings"][w] = stats["warnings"].get(w, 0) + 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"text_evidence.{split}.jsonl"
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        for row in out_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats["path"] = str(target)
    stats["sha256"] = sha256_file(target)
    return stats


def validation_metrics(out_dir: Path, manifest_path: Path) -> dict:
    """用 A 的 validation 真值评估三路（仅验证集，阈值 0.27）。"""
    from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

    labels = {str(r["sample_id"]): int(r["label"]) for r in load_jsonl(manifest_path)}
    rows = load_jsonl(out_dir / "text_evidence.validation.jsonl")

    def metrics(key: str) -> dict:
        subset = [r for r in rows if r[key] is not None and r["sample_id"] in labels]
        y = [labels[r["sample_id"]] for r in subset]
        pred = [1 if r[key] >= THRESHOLD else 0 for r in subset]
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        return {
            "n": len(subset),
            "pos": int(sum(y)),
            "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
            "fpr": round(float(fp / (fp + tn)), 4) if fp + tn else None,
            "balanced_accuracy": round(float(0.5 * (tp / (tp + fn) + tn / (tn + fp))), 4),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        }

    return {
        "threshold": THRESHOLD,
        "user_text": metrics("user_text_score"),
        "ocr_text": metrics("ocr_text_score"),
        "combined_text": metrics("combined_text_score"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--b-dir", default=str(PROJECT_ROOT.parent / "B_v2_handoff"))
    parser.add_argument("--bindings-dir", default=str(PROJECT_ROOT.parent / "D_B_v2_handoff/C_source_bindings"))
    parser.add_argument("--qwen-dir", default=str(PROJECT_ROOT / "outputs/C_week8"))
    parser.add_argument("--a-manifest", default=str(PROJECT_ROOT / "outputs/A/team_dataset_v1/manifest.inputs.jsonl"))
    parser.add_argument("--model", default=str(PROJECT_ROOT / "models/text_classifier_v8_nojieba.joblib"))
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "outputs/C_week8/b_v2_v8"))
    parser.add_argument("--splits", default="all")
    args = parser.parse_args()

    pipeline = joblib.load(args.model)
    manifest_rows = load_jsonl(Path(args.a_manifest))
    manifest_by_split: dict[str, list[dict]] = {}
    for row in manifest_rows:
        manifest_by_split.setdefault(str(row["split"]), []).append(row)

    wanted = list(SPLITS) if args.splits == "all" else [s.strip() for s in args.splits.split(",")]
    summary = {"config_id": CONFIG_ID, "module_version": MODULE_VERSION,
               "weights": {"nb": USER_WEIGHT, "qwen": QWEN_WEIGHT}, "threshold": THRESHOLD,
               "splits": {}}
    for split in wanted:
        stats = run_split(split, args, pipeline, manifest_by_split)
        summary["splits"][split] = stats
        print(f"[{split}] n={stats['n']} ocr_scored={stats['ocr_scored']} ocr_null={stats['ocr_null']} "
              f"sha256={stats['sha256'][:12]}", flush=True)

    if "validation" in wanted:
        metrics = validation_metrics(Path(args.out_dir),
                                     PROJECT_ROOT / "outputs/A/team_dataset_v1/manifest.validation.jsonl")
        summary["validation_metrics"] = metrics
        print("validation metrics:", json.dumps(metrics, ensure_ascii=False), flush=True)

    with (Path(args.out_dir) / "summary.json").open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

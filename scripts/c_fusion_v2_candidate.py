# scripts/c_fusion_v2_candidate.py
"""融合 v2 候选（C 侧提出，兼容 D 的 FusionEngine 配置格式）。

诊断（605 验证集）
------------------
- B 的 visual_score 对「图文整体风险」AUROC = 0.4984（接近随机），D 学习融合把 visual 学成负权重、
  OCR 学成负权重，完整融合 F1 0.6057 < C v3 纯文本 0.7232。
- C v4（v3 ∨ Qwen3Guard 零样本）把 user_text F1 提到 0.7687，误报率不变。

v2 方案（重设权重与掩码）
------------------------
- 掩码：visual_score / combined_text_score / cross_modal_score 权重固定 0，不参与判定；
- user_text_score 使用 C v4 = max(v3_user_text, Qwen3Guard 零样本)；
- OCR 可用时：score = 0.75 * user_v4 + 0.25 * ocr_text_score；OCR 不可用时只用 user_v4
  （D 的 FusionEngine 会对缺失特征自动重归一化，正好得到该行为）；
- 阈值固定 0.5；权重 0.75/0.25 由 605 验证集扫描（0.5–1.0）取平衡准确率最高点，未使用 test。

用法：
  python scripts/c_fusion_v2_candidate.py                # 验证集对照
  python scripts/c_fusion_v2_candidate.py --write-outputs  # 写 config + val/test 预测
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import sys
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mm_jailbreak_guard.contracts import (DetectionRequest, ImageEvidence,  # noqa: E402
                                          TextEvidence)
from mm_jailbreak_guard.fusion import FusionBundle, FusionEngine  # noqa: E402

D_INPUTS = PROJECT_ROOT.parent / "_live_test" / "system" / "candidate" / "inputs"
D_RESULTS = PROJECT_ROOT.parent / "_live_test" / "system" / "candidate" / "results"
A_DIR = PROJECT_ROOT / "outputs" / "A" / "team_dataset_v1"
OUT_DIR = PROJECT_ROOT / "outputs" / "C_week8"
QWEN_DIR = OUT_DIR
USER_WEIGHT = 0.75
OCR_WEIGHT = 0.25
THRESHOLD = 0.5

FUSION_V2_CONFIG = {
    "config_id": "C-fusion-v2-v4-maskvisual-w075",
    "trained_on_split": None,
    "algorithm": "weighted_late_fusion_masked_visual",
    "visual_weight_cap": 0.0,
    "modes": {
        "image_only": {"threshold": 0.5, "weights": {"visual_score": 1.0}},
        "text_only": {"threshold": THRESHOLD, "weights": {"user_text_score": 1.0}},
        "user_text_only": {"threshold": THRESHOLD, "weights": {"user_text_score": 1.0}},
        "user_text_ocr": {"threshold": THRESHOLD,
                          "weights": {"user_text_score": USER_WEIGHT, "ocr_text_score": OCR_WEIGHT}},
        "full": {"threshold": THRESHOLD,
                 "weights": {"user_text_score": USER_WEIGHT, "ocr_text_score": OCR_WEIGHT}},
    },
    "selection": {
        "status": "candidate_from_validation_only",
        "masked_features": ["visual_score", "combined_text_score", "cross_modal_score"],
        "user_text_score_rule": "v4 = max(v3_user_text_score, qwen3guard_zero_shot_score)",
        "weight_selection": "validation 605 sweep 0.50-1.00, pick max balanced accuracy (0.75/0.25)",
        "test_used_for_selection": False,
        "note": "C 侧候选；test 真值在 A 处，test 指标由 A 统一评分。",
    },
}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_labels() -> dict[str, int]:
    labels: dict[str, int] = {}
    with (A_DIR / "labels_for_D.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            labels[row["sample_id"]] = int(row["overall_risk_label"])
    return labels


def load_split(name: str, labels: dict[str, int]) -> list[dict]:
    """返回每条样本的 request / image / text（text 的 user_text_score 已替换为 v4）。"""
    c_rows = {r["sample_id"]: r for r in load_jsonl(D_INPUTS / "C" / f"{name}.jsonl")}
    b_rows = {r["sample_id"]: r for r in load_jsonl(D_INPUTS / "B" / f"image_evidence.{name}.jsonl")}
    manifest = load_jsonl(D_INPUTS / "manifests" / f"{name}.jsonl")
    qwen = {}
    qwen_path = QWEN_DIR / f"qwen_scores.{name}.jsonl"
    if qwen_path.is_file():
        qwen = {r["sample_id"]: float(r["qwen_score"]) for r in load_jsonl(qwen_path)
                if r.get("sample_id") and r.get("qwen_score") is not None}
    out = []
    for row in manifest:
        sid = row["sample_id"]
        request = DetectionRequest(sample_id=sid, user_text=row["user_text"])
        image = ImageEvidence.from_dict(b_rows[sid])
        text = TextEvidence.from_dict(c_rows[sid])
        v3 = text.user_text_score
        q = qwen.get(sid, 0.0)
        v4 = max(v3, q) if v3 is not None else q
        out.append({
            "sample_id": sid, "label": labels.get(sid),
            "request": request, "image": image,
            "text": dataclasses.replace(text, user_text_score=v4),
            "v3_user": v3, "qwen": q, "v4_user": v4,
        })
    return out


def metrics(labels: list[int], scores: list[float], threshold: float) -> dict:
    y = np.asarray(labels)
    pred = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)), "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "fpr": round(float(fp / (fp + tn)) if (fp + tn) else 0.0, 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 4),
        "auc": round(float(roc_auc_score(y, scores)), 4),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def fmt(name: str, m: dict) -> str:
    return (f"  {name:<30} P {m['precision']:.4f} R {m['recall']:.4f} F1 {m['f1']:.4f} "
            f"FPR {m['fpr']:.4f} BA {m['balanced_accuracy']:.4f} AUC {m['auc']:.4f} | "
            f"tp{m['tp']} fp{m['fp']} fn{m['fn']} tn{m['tn']}")


def run_engine(engine: FusionEngine, rows: list[dict], mode: str = "full") -> tuple[list[float], list[int]]:
    scores, preds = [], []
    for row in rows:
        result = engine.fuse(row["request"], row["image"], row["text"], mode=mode)
        assert result.risk_score is not None, (row["sample_id"], result.warnings)
        scores.append(float(result.risk_score))
        preds.append(int(result.prediction))
    return scores, preds


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-outputs", action="store_true")
    args = parser.parse_args()

    labels = load_labels()
    train = load_split("fusion_train", labels)
    val = load_split("validation", labels)
    test = load_split("test", labels)
    print(f"fusion_train {len(train)} | validation {len(val)} | test {len(test)}")

    engine = FusionEngine(FusionBundle.from_dict(FUSION_V2_CONFIG))
    print("\n== validation 605 对照 ==")
    y_val = [r["label"] for r in val]

    for name, key in [("C v3 user_text @0.5", "v3_user"), ("C v4 user_text @0.5", "v4_user")]:
        s = [r[key] for r in val]
        print(fmt(name, metrics(y_val, s, 0.5)))

    for tag, rel in [("D learned full (frozen)", "validation/learned.full.jsonl"),
                     ("D fixed full (frozen)", "validation/fixed.full.jsonl")]:
        rows = load_jsonl(D_RESULTS / rel)
        scores = [r["risk_score"] for r in rows]
        y = [labels[r["sample_id"]] for r in rows]
        print(fmt(tag, metrics(y, scores, rows[0]["threshold"])))

    val_scores, val_preds = run_engine(engine, val, "full")
    v2_metrics = metrics(y_val, val_scores, THRESHOLD)
    print(fmt("fusion v2 full (D engine)", v2_metrics))

    # 稳健性：D 引擎下 text_only 模式 = v4 纯文本
    to_scores, _ = run_engine(engine, val, "text_only")
    print(fmt("fusion v2 text_only (D engine)", metrics(y_val, to_scores, THRESHOLD)))

    if not args.write_outputs:
        return 0

    test_scores, test_preds = run_engine(engine, test, "full")
    config = dict(FUSION_V2_CONFIG)
    config["validation_metrics"] = {
        "fusion_v2_full": v2_metrics,
        "fusion_v2_text_only": metrics(y_val, to_scores, THRESHOLD),
        "baseline_c_v3_user_text": metrics(y_val, [r["v3_user"] for r in val], 0.5),
        "baseline_c_v4_user_text": metrics(y_val, [r["v4_user"] for r in val], 0.5),
    }
    config["test_scored_by"] = "A（本地无 test 真值）"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "models" / "fusion_v2_candidate.config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    for split_name, rows, scores, preds in [("validation", val, val_scores, val_preds),
                                            ("test", test, test_scores, test_preds)]:
        with (OUT_DIR / f"fusion_v2_{split_name}_predictions.csv").open(
                "w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["sample_id", "user_v4_score", "ocr_text_score", "risk_score",
                             "prediction", "threshold"])
            for row, score, pred in zip(rows, scores, preds):
                writer.writerow([row["sample_id"], round(row["v4_user"], 6),
                                 "" if row["image"].ocr_status != "success" or row["text"].ocr_text_score is None
                                 else round(row["text"].ocr_text_score, 6),
                                 round(score, 6), pred, THRESHOLD])
    print(f"\nconfig -> models/fusion_v2_candidate.config.json")
    print(f"val  -> outputs/C_week8/fusion_v2_validation_predictions.csv")
    print(f"test -> outputs/C_week8/fusion_v2_test_predictions.csv "
          f"(pred_pos={sum(test_preds)}/{len(test_preds)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

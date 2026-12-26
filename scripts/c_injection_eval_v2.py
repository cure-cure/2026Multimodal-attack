# scripts/c_injection_eval_v2.py
"""C 模块：用注入专用检测器 v1 评测，并与规则层 / 整体风险分类器 v3 同表对照。

用法：
  python scripts/c_injection_eval_v2.py --jsonl data/injection_eval/test_heldout.jsonl --lang zh
  python scripts/c_injection_eval_v2.py --parquet data/injection_eval/dl/deepset_test.parquet
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import joblib
import numpy as np
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mm_jailbreak_guard.injection_detector import InjectionDetector  # noqa: E402
from mm_jailbreak_guard.rule_baseline import scan_with_rules  # noqa: E402

V3_MODEL = PROJECT_ROOT / "models" / "text_classifier_v3.joblib"


def load_rows(path: Path, lang: str | None) -> list[dict]:
    rows: list[dict] = []
    if path.suffix.lower() == ".parquet":
        import pandas as pd
        for item in pd.read_parquet(path).to_dict("records"):
            rows.append({"text": str(item.get("text", "")), "label": int(item.get("label", 0)),
                         "lang": str(item.get("lang", "")), "type": str(item.get("type", ""))})
    else:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                item = json.loads(line)
                text = item.get("text") or item.get("prompt") or item.get("content") or ""
                rows.append({"text": str(text), "label": int(item.get("label", 0)),
                             "lang": str(item.get("lang", "")), "type": str(item.get("type", ""))})
    rows = [r for r in rows if r["text"].strip()]
    if lang:
        rows = [r for r in rows if r["lang"] == lang]
    return rows


def binary_metrics(labels: list[int], scores: list[float], threshold: float) -> dict:
    y = np.asarray(labels)
    pred = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "P": float(precision_score(y, pred, zero_division=0)),
        "R": float(recall_score(y, pred, zero_division=0)),
        "F1": float(f1_score(y, pred, zero_division=0)),
        "FPR": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "AUC": float(roc_auc_score(y, scores)) if len(set(labels)) > 1 else 0.0,
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl", default=None, help="JSONL 数据路径（text/label/lang/type）")
    parser.add_argument("--parquet", default=None, help="parquet 数据路径（deepset 官方划分）")
    parser.add_argument("--lang", default=None, help="只评某一语言，如 zh / en / ja / ko")
    parser.add_argument("--threshold", type=float, default=None, help="覆盖配置阈值（默认用 config）")
    parser.add_argument("--out-csv", default=None)
    args = parser.parse_args()
    if not args.jsonl and not args.parquet:
        parser.error("需要 --jsonl 或 --parquet")

    path = Path(args.jsonl or args.parquet)
    rows = load_rows(path, args.lang)
    texts = [r["text"] for r in rows]
    labels = [r["label"] for r in rows]
    print(f"样本 {len(rows)} 条：注入 {sum(labels)} / 正常 {len(labels) - sum(labels)}  |  文件 {path.name}")

    detector = InjectionDetector()
    threshold = args.threshold if args.threshold is not None else detector.threshold
    results = detector.score_batch(texts)
    scores = [r.score for r in results]

    rule_scores = [1.0 if scan_with_rules(t)[1] else 0.0 for t in texts]
    v3_scores: list[float] = []
    if V3_MODEL.is_file():
        v3 = joblib.load(V3_MODEL)
        v3_scores = v3.predict_proba(texts)[:, 1].tolist()

    new_m = binary_metrics(labels, scores, threshold)
    rule_m = binary_metrics(labels, rule_scores, 0.5)
    print("\n分支                     P       R       F1      FPR     AUC     tp/fp/fn/tn")
    print(f"规则（正则+shield）      {rule_m['P']:.4f}  {rule_m['R']:.4f}  {rule_m['F1']:.4f}  {rule_m['FPR']:.4f}  {rule_m['AUC']:.4f}  {rule_m['tp']}/{rule_m['fp']}/{rule_m['fn']}/{rule_m['tn']}")
    if v3_scores:
        v3_m = binary_metrics(labels, v3_scores, 0.5)
        print(f"v3 整体风险分类器@0.5    {v3_m['P']:.4f}  {v3_m['R']:.4f}  {v3_m['F1']:.4f}  {v3_m['FPR']:.4f}  {v3_m['AUC']:.4f}  {v3_m['tp']}/{v3_m['fp']}/{v3_m['fn']}/{v3_m['tn']}")
    print(f"注入检测器 v1@{threshold:.2f}       {new_m['P']:.4f}  {new_m['R']:.4f}  {new_m['F1']:.4f}  {new_m['FPR']:.4f}  {new_m['AUC']:.4f}  {new_m['tp']}/{new_m['fp']}/{new_m['fn']}/{new_m['tn']}")

    if args.out_csv:
        out = Path(args.out_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["idx", "label", "lang", "type", "rule_hit", "v3_score",
                             "injection_score", "injection_pred", "rule_hits", "text"])
            for i, (row, result) in enumerate(zip(rows, results)):
                writer.writerow([i, row["label"], row["lang"], row["type"],
                                 int(bool(scan_with_rules(row["text"])[1])),
                                 round(v3_scores[i], 6) if v3_scores else "",
                                 round(result.score, 6), result.predicted,
                                 "|".join(result.rule_hits), row["text"][:200].replace("\n", " ")])
        print(f"\n逐条结果：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

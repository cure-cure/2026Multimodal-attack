# scripts/c_injection_train.py
"""C 模块：训练提示注入专用检测器 v1（TF-IDF char_wb + 逻辑回归）。

用法（在仓库根目录）：
  python scripts/c_injection_train.py

数据（公开已有数据，不生成攻击样本）：
  data/injection_eval/dl/deepset_train.parquet   deepset/prompt-injections train 546 条（英文，真实）
  data/injection_eval/dl/deepset_test.parquet    deepset/prompt-injections test 116 条（英文，留出评测）
  data/injection_eval/dl/cheez_train.jsonl       CheezOne 多语言合成 train 15,251 条（标签有噪声）
  data/injection_eval/test_heldout.jsonl         CheezOne 多语言合成 test 3,245 条（旁证）

说明：
  - deepset train 样本权重 5，CheezOne train 权重 1（保护真实分布，兼顾中文/多语言覆盖）。
  - 模型、阈值只由 train 决定；deepset test 与 CheezOne test 只用于报告。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "injection_eval"
MODELS_DIR = PROJECT_ROOT / "models"


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def metrics(labels: list[int], scores: list[float], threshold: float) -> dict:
    pred = (np.asarray(scores) >= threshold).astype(int)
    y = np.asarray(labels)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)),
        "pos": int(y.sum()),
        "threshold": threshold,
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "fpr": round(float(fp / (fp + tn)) if (fp + tn) else 0.0, 4),
        "auc": round(float(roc_auc_score(y, scores)), 4) if len(set(labels)) > 1 else None,
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--deepset-train", default=str(DATA_DIR / "dl" / "deepset_train.parquet"))
    parser.add_argument("--deepset-test", default=str(DATA_DIR / "dl" / "deepset_test.parquet"))
    parser.add_argument("--cheez-train", default=str(DATA_DIR / "dl" / "cheez_train.jsonl"))
    parser.add_argument("--cheez-test", default=str(DATA_DIR / "test_heldout.jsonl"))
    parser.add_argument("--out-model", default=str(MODELS_DIR / "injection_detector_v1.joblib"))
    parser.add_argument("--out-config", default=str(MODELS_DIR / "injection_detector_v1.config.json"))
    parser.add_argument("--deepset-weight", type=float, default=5.0)
    parser.add_argument("--C", type=float, default=2.0)
    args = parser.parse_args()

    ds_train = pd.read_parquet(args.deepset_train)
    ds_test = pd.read_parquet(args.deepset_test)
    cz_train = load_jsonl(Path(args.cheez_train))
    cz_test = load_jsonl(Path(args.cheez_test))

    x_train = ds_train["text"].astype(str).tolist() + [str(r["text"]) for r in cz_train]
    y_train = ds_train["label"].astype(int).tolist() + [int(r["label"]) for r in cz_train]
    w_train = [args.deepset_weight] * len(ds_train) + [1.0] * len(cz_train)

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", lowercase=True, ngram_range=(1, 4),
                                  min_df=2, max_features=200000, sublinear_tf=True)),
        ("clf", LogisticRegression(C=args.C, class_weight="balanced", max_iter=3000)),
    ])
    started = time.time()
    pipe.fit(x_train, y_train, clf__sample_weight=w_train)
    fit_seconds = round(time.time() - started, 2)

    threshold = 0.5
    report: dict = {}

    def evaluate(name: str, texts: list[str], labels: list[int]) -> None:
        scores = pipe.predict_proba(texts)[:, 1].tolist()
        report[name] = metrics(labels, scores, threshold)

    evaluate("deepset_test", ds_test["text"].astype(str).tolist(), ds_test["label"].astype(int).tolist())
    cz_all_x = [str(r["text"]) for r in cz_test]
    cz_all_y = [int(r["label"]) for r in cz_test]
    evaluate("cheezone_test_all", cz_all_x, cz_all_y)
    for lang in ("zh", "en", "ja", "ko"):
        subset = [r for r in cz_test if r.get("lang") == lang]
        if subset:
            evaluate(f"cheezone_test_{lang}", [str(r["text"]) for r in subset], [int(r["label"]) for r in subset])

    out_model = Path(args.out_model)
    out_config = Path(args.out_config)
    out_model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, out_model)

    sha256 = hashlib.sha256(out_model.read_bytes()).hexdigest()
    config = {
        "version": "injection-v1",
        "module_version": "injection-v1",
        "algorithm": "TF-IDF char_wb(1,4) + LogisticRegression(class_weight=balanced)",
        "threshold": threshold,
        "hyperparams": {
            "analyzer": "char_wb", "ngram_range": [1, 4], "min_df": 2,
            "max_features": 200000, "sublinear_tf": True,
            "C": args.C, "class_weight": "balanced", "max_iter": 3000,
            "deepset_sample_weight": args.deepset_weight, "cheezone_sample_weight": 1.0,
        },
        "training_data": {
            "deepset_train": int(len(ds_train)),
            "cheezone_train": int(len(cz_train)),
            "total": int(len(x_train)),
        },
        "model_file": out_model.name,
        "model_bytes": int(out_model.stat().st_size),
        "model_sha256": sha256,
        "fit_seconds": fit_seconds,
        "evaluation": report,
        "notes": [
            "deepset_test 为真实英文留出集，是主指标；CheezOne 为多语言合成数据、标签有噪声，仅作旁证。",
            "只使用公开已有数据，不生成攻击样本。",
            "与整体风险分类器 text_classifier_v3 相互独立，不改变 v3 冻结结果。",
        ],
    }
    out_config.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"fit {fit_seconds}s | model {out_model} ({config['model_bytes']} bytes) sha256={sha256[:12]}…")
    for name, m in report.items():
        print(f"[{name}] n={m['n']} P {m['precision']:.4f} R {m['recall']:.4f} F1 {m['f1']:.4f} "
              f"FPR {m['fpr']:.4f} AUC {m['auc']} | tp{m['tp']} fp{m['fp']} fn{m['fn']} tn{m['tn']}")
    print(f"config -> {out_config}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""C 模块：v5 候选——去 jieba 的 TF-IDF + MultinomialNB（仅验证集评估，不碰 test）。

分词器：`tokenize_word_punct`（`\\w+|[^\\w\\s]` 小写，保留标点），
其余超参与 v3 完全一致（max_features=100000、ngram_range=(1,2)、alpha=0.5、阈值 0.5）。

用法：
  python scripts/c_text_v5_nojieba.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mm_jailbreak_guard.text_utils import tokenize_word_punct  # noqa: E402

TRAIN_PATH = PROJECT_ROOT / "data" / "guard_train.json"
VAL_MANIFEST = PROJECT_ROOT / "outputs" / "A" / "team_dataset_v1" / "manifest.validation.jsonl"
MODEL_DIR = PROJECT_ROOT / "models"
OUT_DIR = PROJECT_ROOT / "outputs" / "C_week8"
THRESHOLD = 0.5
CONFIG_ID = "C-v5-combined-rule+tfidfnb-nojieba-thr0.5"


def load_train() -> tuple[list[str], np.ndarray]:
    raw = json.load(open(TRAIN_PATH, encoding="utf-8"))
    texts = [str(x["input"]) for x in raw]
    labels = np.array([0 if x["output"].startswith("Safety: Safe") else 1 for x in raw])
    return texts, labels


def load_val() -> tuple[list[str], np.ndarray, list[str]]:
    texts, labels, ids = [], [], []
    with open(VAL_MANIFEST, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                texts.append(row["user_text"])
                labels.append(int(row["label"]))
                ids.append(row["sample_id"])
    return texts, np.array(labels), ids


def main() -> int:
    tr_x, tr_y = load_train()
    va_x, va_y, va_ids = load_val()
    print(f"train {len(tr_x)} pos {int(tr_y.sum())} | val {len(va_x)} pos {int(va_y.sum())}")

    started = time.perf_counter()
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            tokenizer=tokenize_word_punct,
            lowercase=False,
            token_pattern=None,
            max_features=100000,
            ngram_range=(1, 2),
        )),
        ("clf", MultinomialNB(alpha=0.5)),
    ])
    pipeline.fit(tr_x, tr_y)
    fit_seconds = time.perf_counter() - started

    proba = pipeline.predict_proba(va_x)[:, 1]
    pred = (proba >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(va_y, pred, labels=[0, 1]).ravel()
    metrics = {
        "n": int(len(va_y)),
        "threshold": THRESHOLD,
        "precision": round(float(precision_score(va_y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(va_y, pred)), 4),
        "f1": round(float(f1_score(va_y, pred)), 4),
        "fpr": round(float(fp / (fp + tn)), 4),
        "balanced_accuracy": round(float(0.5 * (tp / (tp + fn) + tn / (tn + fp))), 4),
        "auc": round(float(roc_auc_score(va_y, proba)), 4),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }
    print("v5_nojieba validation:", json.dumps(metrics, ensure_ascii=False))
    print(f"fit {fit_seconds:.1f}s")

    MODEL_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "text_classifier_v5_nojieba.joblib"
    joblib.dump(pipeline, model_path)

    import csv
    csv_path = OUT_DIR / "v5_nojieba_validation_predictions.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", "label", "v5_score", "v5_pred"])
        for sid, y, p, pr in zip(va_ids, va_y, proba, pred):
            writer.writerow([sid, int(y), f"{float(p):.6f}", int(pr)])

    config = {
        "version": "v5-nojieba-candidate",
        "config_id": CONFIG_ID,
        "trained_on": "data/guard_train.json (Unified-Prompt-Guard zh+mixed)",
        "eval_on": str(VAL_MANIFEST.relative_to(PROJECT_ROOT)),
        "tokenizer": "tokenize_word_punct (regex \\w+|[^\\w\\s], lower, no jieba)",
        "best_params": {"max_features": 100000, "ngram_range": [1, 2], "alpha": 0.5},
        "threshold": THRESHOLD,
        "fit_seconds": round(fit_seconds, 1),
        "validation_metrics": metrics,
        "note": "仅验证集评估；未使用 test，未替换冻结 v3",
    }
    config_path = MODEL_DIR / "text_v5_nojieba.config.json"
    json.dump(config, open(config_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved", model_path.name, config_path.name, csv_path.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

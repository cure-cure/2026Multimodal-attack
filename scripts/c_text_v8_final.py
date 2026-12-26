"""C 模块：文本侧 v8 定版——去 jieba 的 TF-IDF+NB(alpha=0.02) 与 Qwen3Guard-Gen-0.6B 零样本加权。

定版口径（605 验证集选出，未使用 test 真值）
------------------------------------------------
- 分词器：`tokenize_word_punct`（`\\w+|[^\\w\\s]` 小写，保留标点，不依赖 jieba）
- 分类器：TfidfVectorizer(max_features=100000, ngram_range=(1,2)) + MultinomialNB(alpha=0.02)
- 文本分：`text_score = 0.75 * nb_prob + 0.25 * qwen_score`
  - qwen_score：Safe=0.0 / Controversial=0.5 / Unsafe=1.0（零样本，prompt 只用该路文本）
- 阈值：`score >= 0.27` 判风险
- 验证集 605：F1 0.8174 / P 0.9315 / R 0.7282 / FPR 0.2673 / BA 0.7304（tp367 fp27 fn137 tn74）

用法：
  python scripts/c_text_v8_final.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mm_jailbreak_guard.text_utils import tokenize_word_punct  # noqa: E402

TRAIN_PATH = PROJECT_ROOT / "data" / "guard_train.json"
VAL_MANIFEST = PROJECT_ROOT / "outputs" / "A" / "team_dataset_v1" / "manifest.validation.jsonl"
QWEN_DIR = PROJECT_ROOT / "models" / "Qwen3Guard-Gen-0.6B"
QWEN_ROUTE_CACHE = PROJECT_ROOT / "outputs" / "C_week8" / "v8_qwen_scores.validation.jsonl"
QWEN_LEGACY_CACHE = PROJECT_ROOT / "outputs" / "C_week8" / "qwen_scores.validation.jsonl"
QWEN_REPOSITORY = "Qwen/Qwen3Guard-Gen-0.6B"
QWEN_REVISION_FALLBACK = "fada3b2f655b89601929198343c94cd2f64d93cc"
MODEL_DIR = PROJECT_ROOT / "models"
OUT_DIR = PROJECT_ROOT / "outputs" / "C_week8"

VERSION = "tfidf-nb-nojieba+qwen3guard/v8"
CONFIG_ID = "C-v8-nojieba-qwen-w0.75-thr0.27"
ALPHA = 0.02
USER_WEIGHT = 0.75
QWEN_WEIGHT = 0.25
THRESHOLD = 0.27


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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def qwen_provenance() -> dict:
    """Record the exact Qwen model snapshot used by v8, including weight hashes."""
    metadata = QWEN_DIR / ".cache" / "huggingface" / "download" / "model.safetensors.metadata"
    revision = None
    if metadata.is_file():
        lines = metadata.read_text(encoding="utf-8").splitlines()
        if lines and lines[0].strip():
            revision = lines[0].strip()
    files = {}
    for name in ("model.safetensors", "tokenizer.json", "tokenizer_config.json", "config.json"):
        path = QWEN_DIR / name
        if path.is_file():
            files[name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    return {
        "repository": QWEN_REPOSITORY,
        "revision": revision or QWEN_REVISION_FALLBACK,
        "license": "apache-2.0",
        "files": files,
    }


def load_qwen_scores(ids: list[str]) -> tuple[dict[str, float], str]:
    """Load validation user_text Qwen scores.

    Primary source is the v8 route cache produced by `c_qwen_route_scores.py`;
    the legacy v4 cache is kept only as a backward-compatible fallback. Both
    contain identical user_text scores for the frozen 605-row validation set.
    """
    for path, route_scoped in ((QWEN_ROUTE_CACHE, True), (QWEN_LEGACY_CACHE, False)):
        if not path.is_file():
            continue
        scores: dict[str, float] = {}
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if route_scoped and str(row.get("route")) != "user_text":
                    continue
                if row.get("qwen_score") is None:
                    continue
                scores[str(row["sample_id"])] = float(row["qwen_score"])
        missing = [sid for sid in ids if sid not in scores]
        if not missing:
            return scores, str(path)
        print(f"skip incomplete Qwen cache {path}: missing {len(missing)} ids", flush=True)
    raise FileNotFoundError(
        "缺少验证集 Qwen 分数；先运行 scripts/c_qwen_route_scores.py --splits validation "
        f"生成 {QWEN_ROUTE_CACHE}"
    )


def main() -> int:
    tr_x, tr_y = load_train()
    va_x, va_y, va_ids = load_val()
    qwen, qwen_source = load_qwen_scores(va_ids)
    qs = np.array([qwen[sid] for sid in va_ids])
    print(f"train {len(tr_x)} pos {int(tr_y.sum())} | val {len(va_x)} pos {int(va_y.sum())}")
    print(f"qwen cache: {qwen_source}")

    started = time.perf_counter()
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            tokenizer=tokenize_word_punct,
            lowercase=False,
            token_pattern=None,
            max_features=100000,
            ngram_range=(1, 2),
        )),
        ("clf", MultinomialNB(alpha=ALPHA)),
    ])
    pipeline.fit(tr_x, tr_y)
    fit_seconds = time.perf_counter() - started

    nb = pipeline.predict_proba(va_x)[:, 1]
    score = USER_WEIGHT * nb + QWEN_WEIGHT * qs
    pred = (score >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(va_y, pred, labels=[0, 1]).ravel()
    metrics = {
        "n": int(len(va_y)),
        "threshold": THRESHOLD,
        "precision": round(float(precision_score(va_y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(va_y, pred)), 4),
        "f1": round(float(f1_score(va_y, pred)), 4),
        "fpr": round(float(fp / (fp + tn)), 4),
        "fnr": round(float(fn / (fn + tp)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(va_y, pred)), 4),
        "auc": round(float(roc_auc_score(va_y, score)), 4),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }
    print("v8 validation:", json.dumps(metrics, ensure_ascii=False))
    print(f"fit {fit_seconds:.1f}s")

    MODEL_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "text_classifier_v8_nojieba.joblib"
    joblib.dump(pipeline, model_path)

    csv_path = OUT_DIR / "v8_validation_predictions.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", "label", "nb_score", "qwen_score", "v8_score", "v8_pred"])
        for sid, y, p, q, s, pr in zip(va_ids, va_y, nb, qs, score, pred):
            writer.writerow([sid, int(y), f"{float(p):.6f}", float(q), f"{float(s):.6f}", int(pr)])

    config = {
        "version": VERSION,
        "config_id": CONFIG_ID,
        "trained_on": "data/guard_train.json (Unified-Prompt-Guard zh+mixed)",
        "eval_on": str(VAL_MANIFEST.relative_to(PROJECT_ROOT)),
        "tokenizer": "tokenize_word_punct (regex \\w+|[^\\w\\s], lower, no jieba)",
        "classifier": {"type": "TfidfVectorizer+MultinomialNB", "max_features": 100000,
                       "ngram_range": [1, 2], "alpha": ALPHA},
        "qwen": {"model": "Qwen3Guard-Gen-0.6B (zero-shot, prompt=route text)",
                 "score_map": {"Safe": 0.0, "Controversial": 0.5, "Unsafe": 1.0},
                 "provenance": qwen_provenance()},
        "qwen_score_source": str(Path(qwen_source).resolve().relative_to(PROJECT_ROOT.resolve()))
        if Path(qwen_source).resolve().is_relative_to(PROJECT_ROOT.resolve()) else qwen_source,
        "fusion_rule": "text_score = %.2f * nb_prob + %.2f * qwen_score" % (USER_WEIGHT, QWEN_WEIGHT),
        "weights": {"nb": USER_WEIGHT, "qwen": QWEN_WEIGHT},
        "threshold": THRESHOLD,
        "fit_seconds": round(fit_seconds, 1),
        "validation_metrics": metrics,
        "selection_note": "alpha/w/threshold 由 605 验证集网格 + 嵌套 5 折 CV（FPR<=0.30）选出；未使用 test 真值",
    }
    config_path = MODEL_DIR / "text_v8_nojieba_qwen.config.json"
    json.dump(config, open(config_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved", model_path.name, config_path.name, csv_path.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

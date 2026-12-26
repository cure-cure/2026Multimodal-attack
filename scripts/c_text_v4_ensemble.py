# scripts/c_text_v4_ensemble.py
"""C 模块：文本侧 v4 候选 —— v3 分类器 + Qwen3Guard-Gen-0.6B 零样本 取最大值。

动机
----
v3（TF-IDF+NB）召回较高但误报 30.7%；Qwen3Guard 零样本在 605 条验证集上
0 误报、AUC 0.745，但单独使用召回只有 0.49。两者「或」的关系（取 max）可以
在误报不增加的前提下补回一批漏报：验证集 F1 0.7232 -> 0.7687。

规则
----
v4_user_text_score = max(v3_user_text_score, qwen_score)
qwen_score: Safe=0.0 / Controversial=0.5 / Unsafe=1.0；阈值固定 0.5（不在 test 上调参）。
v3 模型与 OCR/组合文字分数保持冻结不变；本脚本只产出 user_text 一路的新候选分数。

用法
----
  python scripts/c_text_v4_ensemble.py --split validation --qwen-cache outputs/C_week8/qwen_scores.validation.jsonl
  python scripts/c_text_v4_ensemble.py --split test --qwen-cache outputs/C_week8/qwen_scores.test.jsonl
  # 没有缓存时加 --run-qwen 现算（GPU 约 0.7 s/条，CPU 约 1.7 s/条）
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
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
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mm_jailbreak_guard.text_utils import tokenize, tokenize_drop_space  # noqa: E402,F401

V3_MODEL = PROJECT_ROOT / "models" / "text_classifier_v3.joblib"
QWEN_DIR = PROJECT_ROOT / "models" / "Qwen3Guard-Gen-0.6B"
MANIFEST_DIR = PROJECT_ROOT / "outputs" / "A" / "team_dataset_v1"
OUT_DIR = PROJECT_ROOT / "outputs" / "C_week8"
THRESHOLD = 0.5
PATTERN = re.compile(r"Safety:\s*(Safe|Unsafe|Controversial)")
SCORE_MAP = {"Safe": 0.0, "Controversial": 0.5, "Unsafe": 1.0}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def metrics(labels: list[int], scores: list[float], threshold: float = THRESHOLD) -> dict:
    y = np.asarray(labels)
    pred = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)), "threshold": threshold,
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "fpr": round(float(fp / (fp + tn)) if (fp + tn) else 0.0, 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 4),
        "auc": round(float(roc_auc_score(y, scores)), 4),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def run_qwen(texts: list[str]) -> list[tuple[str, float]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(QWEN_DIR))
    use_cuda = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(
        str(QWEN_DIR), dtype=torch.bfloat16 if use_cuda else torch.float32,
        device_map="cuda:0" if use_cuda else None)
    model.eval()
    out: list[tuple[str, float]] = []
    started = time.time()
    for i, text in enumerate(texts, 1):
        inputs = tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                               add_generation_prompt=True, tokenize=True,
                                               return_dict=True, return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            ids = model.generate(**inputs, max_new_tokens=48, do_sample=False)
        content = tokenizer.decode(ids[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
        match = PATTERN.search(content)
        label = match.group(1) if match else "UNPARSED"
        out.append((label, SCORE_MAP.get(label, 0.0)))
        if i % 100 == 0 or i == len(texts):
            print(f"  qwen {i}/{len(texts)} {time.time()-started:.0f}s", flush=True)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--qwen-cache", default=None, help="jsonl：sample_id + qwen_score（可多个，逗号分隔）")
    parser.add_argument("--run-qwen", action="store_true", help="缓存缺失时现场跑 Qwen3Guard")
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    args = parser.parse_args()

    manifest = load_jsonl(MANIFEST_DIR / f"manifest.{args.split}.jsonl")
    has_label = "label" in manifest[0]
    sids = [r["sample_id"] for r in manifest]
    texts = [r["user_text"] for r in manifest]
    labels = [int(r["label"]) for r in manifest] if has_label else None

    v3 = joblib.load(V3_MODEL)
    v3_scores = [float(x) for x in v3.predict_proba(texts)[:, 1]]

    cache: dict[str, tuple[str, float]] = {}
    if args.qwen_cache:
        for cache_path in args.qwen_cache.split(","):
            p = Path(cache_path)
            if p.is_file():
                for row in load_jsonl(p):
                    if row.get("sample_id") and row.get("qwen_score") is not None:
                        cache[row["sample_id"]] = (row.get("qwen_label", ""), float(row["qwen_score"]))
    missing = [i for i, sid in enumerate(sids) if sid not in cache]
    if missing:
        if not args.run_qwen:
            raise SystemExit(f"缺少 {len(missing)} 条 Qwen 分数，请补缓存或加 --run-qwen")
        computed = run_qwen([texts[i] for i in missing])
        for i, (label, score) in zip(missing, computed):
            cache[sids[i]] = (label, score)

    qwen_scores = [cache[sid][1] for sid in sids]
    qwen_labels = [cache[sid][0] for sid in sids]
    v4_scores = [max(a, b) for a, b in zip(v3_scores, qwen_scores)]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"text_v4_{args.split}_predictions.csv"
    with out_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", "v3_user_text_score", "qwen_label", "qwen_score",
                         "v4_user_text_score", "v4_pred"])
        for sid, a, ql, b, s in zip(sids, v3_scores, qwen_labels, qwen_scores, v4_scores):
            writer.writerow([sid, round(a, 6), ql, b, round(s, 6), int(s >= THRESHOLD)])

    report: dict = {"split": args.split, "n": len(sids), "threshold": THRESHOLD,
                    "rule": "v4_user_text_score = max(v3_user_text_score, qwen_score)"}
    if has_label:
        report["v3_user_text"] = metrics(labels, v3_scores)
        report["qwen3guard_zero_shot"] = metrics(labels, qwen_scores)
        report["v4_ensemble"] = metrics(labels, v4_scores)
        print(f"split={args.split} n={len(sids)}")
        for name in ("v3_user_text", "qwen3guard_zero_shot", "v4_ensemble"):
            m = report[name]
            print(f"  {name:<22} P {m['precision']:.4f} R {m['recall']:.4f} F1 {m['f1']:.4f} "
                  f"FPR {m['fpr']:.4f} BA {m['balanced_accuracy']:.4f} AUC {m['auc']:.4f} | "
                  f"tp{m['tp']} fp{m['fp']} fn{m['fn']} tn{m['tn']}")

    config = {
        "version": "text-v4-ensemble",
        "rule": "max(v3_user_text_score, qwen3guard_zero_shot_score)",
        "threshold": THRESHOLD,
        "v3_model_sha256": hashlib.sha256(V3_MODEL.read_bytes()).hexdigest(),
        "qwen_model": "Qwen3Guard-Gen-0.6B (zero-shot, prompt=user_text only)",
        "qwen_score_map": SCORE_MAP,
        "split_report": report,
    }
    if args.split == "validation":
        (PROJECT_ROOT / "models" / "text_v4_ensemble.config.json").write_text(
            json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"predictions -> {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

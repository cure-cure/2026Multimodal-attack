"""C 模块 v8：为三个文本路线批量计算 Qwen3Guard-Gen-0.6B 零样本分数。

路线（与 v3 口径一致）：
  - user_text      : A manifest 的 user_text（始终计算）
  - ocr_text       : B v2 `ocr_status == "success"` 且 ocr_text 非空时
  - combined_text  : user_text.strip() + "\\n[OCR]\\n" + ocr_text.strip()

缓存与复用：
  - 已有 `outputs/C_week8/qwen_scores.<split>.jsonl` 的 user_text 分数直接复用（调参时用的就是这份）；
  - 其余路线批量生成（GPU，batch=32，贪心解码），写入 `outputs/C_week8/v8_qwen_scores.<split>.jsonl`；
  - 支持断点续跑（按 sample_id+route+text_sha256 跳过已算条目）。

用法：
  python scripts/c_qwen_route_scores.py --splits all
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mm_jailbreak_guard.contracts import ImageEvidence  # noqa: E402

SPLITS = ("base_train", "fusion_train", "validation", "test")
QWEN_DIR = PROJECT_ROOT / "models" / "Qwen3Guard-Gen-0.6B"
OUT_DIR = PROJECT_ROOT / "outputs" / "C_week8"
PATTERN = re.compile(r"Safety:\s*(Safe|Unsafe|Controversial)")
SCORE_MAP = {"Safe": 0.0, "Controversial": 0.5, "Unsafe": 1.0}
ROUTES = ("user_text", "ocr_text", "combined_text")


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_tasks(split: str, manifest_rows: list[dict], b_by_id: dict[str, dict]) -> list[dict]:
    tasks = []
    for row in manifest_rows:
        sid = str(row["sample_id"])
        user_text = str(row.get("user_text", ""))
        tasks.append({"sample_id": sid, "route": "user_text", "text": user_text})
        image = ImageEvidence.from_dict(b_by_id[sid])
        ocr_text = image.ocr_text if image.available else ""
        ocr_ready = (image.available and image.ocr_status == "success" and bool(ocr_text.strip()))
        if ocr_ready:
            tasks.append({"sample_id": sid, "route": "ocr_text", "text": ocr_text})
            combined = user_text.strip() + "\n[OCR]\n" + ocr_text.strip()
            tasks.append({"sample_id": sid, "route": "combined_text", "text": combined})
    for t in tasks:
        t["text_sha256"] = sha256_text(t["text"])
        t["split"] = split
    return tasks


def load_cached_user(split: str) -> dict[str, tuple[str, float, str]]:
    """读取旧缓存（qwen_scores.<split>.jsonl），只用于 user_text 路线。"""
    out: dict[str, tuple[str, float, str]] = {}
    p = OUT_DIR / f"qwen_scores.{split}.jsonl"
    if p.is_file():
        for row in load_jsonl(p):
            sid = str(row.get("sample_id"))
            if row.get("qwen_score") is not None:
                out[sid] = (row.get("qwen_label", ""), float(row["qwen_score"]), row.get("raw", ""))
    return out


def load_existing(path: Path) -> dict[tuple[str, str, str], dict]:
    out = {}
    if path.is_file():
        for row in load_jsonl(path):
            out[(row["sample_id"], row["route"], row["text_sha256"])] = row
    return out


def run_qwen_batched(texts: list[str], batch_size: int = 32) -> list[str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(QWEN_DIR))
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    use_cuda = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(
        str(QWEN_DIR), dtype=torch.bfloat16 if use_cuda else torch.float32,
        device_map="cuda:0" if use_cuda else None).eval()

    # 按长度排序分批，减少 padding 浪费；结果按原顺序还原
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    outputs: list[str] = [""] * len(texts)
    started = time.time()
    done = 0
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        msgs = [[{"role": "user", "content": texts[i]}] for i in idx]
        enc = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                            return_dict=True, return_tensors="pt", padding=True)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        with torch.no_grad():
            ids = model.generate(**enc, max_new_tokens=48, do_sample=False)
        decoded = tokenizer.batch_decode(ids[:, enc["input_ids"].shape[-1]:], skip_special_tokens=True)
        for i, text in zip(idx, decoded):
            outputs[i] = text
        done += len(idx)
        if done % 512 < batch_size or done == len(order):
            elapsed = time.time() - started
            print(f"  qwen {done}/{len(order)} {elapsed:.0f}s ({elapsed / max(done, 1):.3f}s/条)", flush=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return outputs


def parse_label(raw: str) -> tuple[str, float]:
    match = PATTERN.search(raw)
    label = match.group(1) if match else "UNPARSED"
    return label, SCORE_MAP.get(label, 0.0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--b-dir", default=str(PROJECT_ROOT.parent / "B_v2_handoff"))
    parser.add_argument("--a-manifest", default=str(PROJECT_ROOT / "outputs/A/team_dataset_v1/manifest.inputs.jsonl"))
    parser.add_argument("--splits", default="all")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--verify-user-cache", action="store_true",
                        help="重算 validation user_text 与旧缓存比对（不覆盖缓存值）")
    args = parser.parse_args()

    manifest_by_split: dict[str, list[dict]] = {}
    for row in load_jsonl(Path(args.a_manifest)):
        manifest_by_split.setdefault(str(row["split"]), []).append(row)
    wanted = list(SPLITS) if args.splits == "all" else [s.strip() for s in args.splits.split(",")]

    for split in wanted:
        b_rows = load_jsonl(Path(args.b_dir) / f"image_evidence.{split}.jsonl")
        b_by_id = {str(r["sample_id"]): r for r in b_rows}
        tasks = build_tasks(split, manifest_by_split[split], b_by_id)
        out_path = OUT_DIR / f"v8_qwen_scores.{split}.jsonl"
        existing = load_existing(out_path)
        cached_user = load_cached_user(split)

        todo: list[dict] = []
        for t in tasks:
            key = (t["sample_id"], t["route"], t["text_sha256"])
            if key in existing:
                continue
            if t["route"] == "user_text" and t["sample_id"] in cached_user:
                label, score, raw = cached_user[t["sample_id"]]
                existing[key] = {"split": split, "sample_id": t["sample_id"], "route": t["route"],
                                 "text_sha256": t["text_sha256"], "qwen_label": label,
                                 "qwen_score": score, "raw": raw, "source": "legacy_user_cache"}
                continue
            todo.append(t)

        print(f"[{split}] tasks={len(tasks)} reuse={len(tasks) - len(todo)} todo={len(todo)}", flush=True)

        verify_tasks: list[dict] = []
        if args.verify_user_cache and split == "validation":
            verify_tasks = [t for t in tasks if t["route"] == "user_text"]

        raws = run_qwen_batched([t["text"] for t in todo], args.batch_size) if todo else []
        for t, raw in zip(todo, raws):
            label, score = parse_label(raw)
            key = (t["sample_id"], t["route"], t["text_sha256"])
            existing[key] = {"split": split, "sample_id": t["sample_id"], "route": t["route"],
                             "text_sha256": t["text_sha256"], "qwen_label": label,
                             "qwen_score": score, "raw": raw, "source": "v8_batched_gpu"}

        if verify_tasks:
            vraws = run_qwen_batched([t["text"] for t in verify_tasks], args.batch_size)
            mismatch = 0
            unparsed = 0
            for t, raw in zip(verify_tasks, vraws):
                label, _ = parse_label(raw)
                if label == "UNPARSED":
                    unparsed += 1
                ref_label = cached_user.get(t["sample_id"], ("", None))[0]
                if label != ref_label:
                    mismatch += 1
            print(f"[validation] 重算 user_text vs 旧缓存: n={len(verify_tasks)} mismatch={mismatch} unparsed={unparsed}",
                  flush=True)

        # 写回（按 tasks 顺序，保证行序与 manifest 一致）
        with out_path.open("w", encoding="utf-8", newline="\n") as handle:
            for t in tasks:
                key = (t["sample_id"], t["route"], t["text_sha256"])
                handle.write(json.dumps(existing[key], ensure_ascii=False) + "\n")
        print(f"[{split}] wrote {out_path.name} rows={len(tasks)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

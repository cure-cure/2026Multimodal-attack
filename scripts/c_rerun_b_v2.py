"""C 模块：按 D 的 FOR_C.md 约定，用新版 B v2 OCR 重跑 C（v3 冻结模型），
输出四份 text_evidence.<split>.jsonl（base_train / fusion_train / validation / test）。

用法：
  python scripts/c_rerun_b_v2.py --b-dir ../B_v2_handoff \
      --bindings-dir ../D_B_v2_handoff/C_source_bindings \
      --out-dir outputs/C_week8/b_v2 --splits all
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mm_jailbreak_guard.contracts import DetectionRequest, ImageEvidence  # noqa: E402
from mm_jailbreak_guard.providers import make_text_provider  # noqa: E402

SPLITS = ("base_train", "fusion_train", "validation", "test")
CONFIG_ID = "C-v3-combined-rule+tfidfnb-thr0.5"
THRESHOLD = 0.5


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


def run_split(split: str, args, provider, manifest_by_split: dict[str, list[dict]]) -> dict:
    b_rows = load_jsonl(Path(args.b_dir) / f"image_evidence.{split}.jsonl")
    bind_rows = load_jsonl(Path(args.bindings_dir) / f"C_source_bindings.{split}.jsonl")
    b_by_id = {str(r["sample_id"]): r for r in b_rows}
    bind_by_id = {str(r["sample_id"]): r for r in bind_rows}
    records = manifest_by_split[split]

    missing_b = [r["sample_id"] for r in records if r["sample_id"] not in b_by_id]
    missing_bind = [r["sample_id"] for r in records if r["sample_id"] not in bind_by_id]
    if missing_b or missing_bind:
        raise RuntimeError(f"{split}: 缺 B 证据 {missing_b[:3]} / 缺绑定 {missing_bind[:3]}")

    out_rows = []
    stats = {"n": 0, "ocr_scored": 0, "ocr_null": 0, "available": 0, "warnings": {}}
    for record in records:
        sid = str(record["sample_id"])
        b_record = b_by_id[sid]
        image = ImageEvidence.from_dict(b_record)
        request = DetectionRequest(
            sample_id=sid,
            user_text=str(record.get("user_text", "")),
            image_path=str(record.get("image_path")) if record.get("image_path") else None,
        )
        text = provider.analyze(request, image)
        warnings = b_warnings(image, b_record) + list(text.warnings)
        row = {
            "sample_id": sid,
            "available": text.available,
            "user_text_score": text.user_text_score,
            "ocr_text_score": text.ocr_text_score,
            "combined_text_score": text.combined_text_score,
            "evidence": [
                {"source": e.source, "description": e.description, "score": e.score, "locations": list(e.locations)}
                for e in text.evidence
            ],
            "warnings": warnings,
            "module_version": text.module_version,
            "config_id": CONFIG_ID,
            # 按 FOR_C.md：从同 split 绑定文件原样附回
            "input_provenance": bind_by_id[sid]["input_provenance"],
        }
        out_rows.append(row)
        stats["n"] += 1
        stats["available"] += int(row["available"])
        if row["ocr_text_score"] is None:
            stats["ocr_null"] += 1
        else:
            stats["ocr_scored"] += 1
        for w in warnings:
            if w.startswith("B_ocr_status=") or w.startswith("B_branch_") or w.startswith("B_uncertainty="):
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
    """用 A 的 validation 真值评估 user_text / ocr / combined 三路（只报验证集）。"""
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
        "combined_on_all_605_with_user_fallback": None,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--b-dir", default="../B_v2_handoff")
    parser.add_argument("--bindings-dir", default="../D_B_v2_handoff/C_source_bindings")
    parser.add_argument("--a-manifest", default="outputs/A/team_dataset_v1/manifest.inputs.jsonl")
    parser.add_argument("--out-dir", default="outputs/C_week8/b_v2")
    parser.add_argument("--splits", default="all")
    args = parser.parse_args()

    os.environ["C_PROVIDER_MODE"] = "combined"
    provider = make_text_provider("mm_jailbreak_guard.rule_classifier_provider:create_provider", None)

    manifest_rows = load_jsonl(Path(args.a_manifest))
    manifest_by_split: dict[str, list[dict]] = {}
    for row in manifest_rows:
        manifest_by_split.setdefault(str(row["split"]), []).append(row)

    wanted = list(SPLITS) if args.splits == "all" else [s.strip() for s in args.splits.split(",")]
    summary = {"config_id": CONFIG_ID, "threshold": THRESHOLD,
               "module_version": provider.version, "splits": {}}
    for split in wanted:
        stats = run_split(split, args, provider, manifest_by_split)
        summary["splits"][split] = stats
        print(f"[{split}] n={stats['n']} ocr_scored={stats['ocr_scored']} ocr_null={stats['ocr_null']} "
              f"available={stats['available']} sha256={stats['sha256'][:12]}")

    if "validation" in wanted:
        metrics = validation_metrics(Path(args.out_dir), Path("outputs/A/team_dataset_v1/manifest.validation.jsonl"))
        summary["validation_metrics"] = metrics
        print("validation metrics:", json.dumps(metrics, ensure_ascii=False))

    with (Path(args.out_dir) / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

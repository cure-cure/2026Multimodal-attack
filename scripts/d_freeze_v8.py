"""Train frozen D fusion on B v2/C v8, select thresholds on validation, predict test without labels."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from mm_jailbreak_guard.cli import main as guard_main
from mm_jailbreak_guard.contracts import DetectionRequest
from mm_jailbreak_guard.io import load_jsonl, write_json, write_jsonl
from mm_jailbreak_guard.learned_fusion import load_fusion_engine
from mm_jailbreak_guard.pipeline import DetectionPipeline
from mm_jailbreak_guard.providers import JsonlImageProvider, JsonlTextProvider
from mm_jailbreak_guard.training_io import file_digest, normalized_split
import evaluate_predictions as evaluation

RUN_ID = "D-Bv2-Cv8-20261226"
MODES = ("full_v2", "joint_guard")


def timestamp():
    return datetime.now(timezone.utc).astimezone(timezone(timedelta(hours=8))).isoformat()


def metric_report(manifest_rows, predictions):
    by_id = {r["sample_id"]: r for r in predictions}
    if set(by_id) != {r["sample_id"] for r in manifest_rows} or len(by_id) != len(predictions):
        raise ValueError("Prediction IDs incomplete or duplicated")
    pairs = [(r["label"], by_id[r["sample_id"]]["prediction"]) for r in manifest_rows
             if by_id[r["sample_id"]]["prediction"] is not None]
    n = len(manifest_rows)
    per_class = {str(y): {"total": sum(r["label"] == y for r in manifest_rows),
        "predicted": sum(a == y for a, b in pairs)} for y in (0, 1)}
    metrics = evaluation.binary_metrics(pairs)
    return {"denominator": n, "predicted": len(pairs), "abstained": n-len(pairs),
        "coverage": len(pairs)/n, "class_coverage": per_class,
        "correct_fraction_of_all": (metrics["tp"]+metrics["tn"])/n,
        "metrics_on_decided_samples": metrics}


def predict(manifest_rows, b_path, c_path, engine, output, split):
    pipeline = DetectionPipeline(JsonlImageProvider(b_path), JsonlTextProvider(c_path), engine)
    predictions = {mode: [] for mode in MODES}
    for row in manifest_rows:
        request = DetectionRequest(row["sample_id"], row["user_text"], None)
        for mode in MODES:
            report = pipeline.detect(request, mode)
            predictions[mode].append(report.as_prediction_record())
    for mode, rows in predictions.items():
        if any(r["fusion_config_id"] != engine.bundle.config_id for r in rows):
            raise ValueError("Runtime config drift")
        write_jsonl(output / f"predictions.{split}.{mode}.jsonl", rows)
    return predictions


def run(c, b_dir, b_manifest, output):
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "learned_fusion.v2.json"
    if model_path.exists() or (output / "FROZEN.json").exists():
        raise ValueError("Frozen run already exists; do not overwrite or retune")
    command = ["train-fusion-v2",
        "--train-manifest", str(c / "manifests/manifest.fusion_train.grouped.jsonl"),
        "--validation-manifest", str(c / "manifests/manifest.validation.grouped.jsonl"),
        "--image-evidence", str(b_dir / "image_evidence.fusion_train.jsonl"),
        "--text-evidence", str(c / "text_evidence.fusion_train.jsonl"),
        "--validation-image-evidence", str(b_dir / "image_evidence.validation.jsonl"),
        "--validation-text-evidence", str(c / "text_evidence.validation.jsonl"),
        "--baseline-config", str(ROOT / "configs/fusion_config.week5_fixed.json"),
        "--output", str(model_path), "--epochs", "600", "--learning-rate", "0.2", "--l2", "0.01"]
    import contextlib
    import io
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        status = guard_main(command + ["--check-only"])
    if status != 0:
        raise ValueError("check-only failed")
    check = json.loads(buffer.getvalue())
    write_json(output / "TRAIN_CHECK_ONLY.json", check)
    print("check-only:", check["status"], flush=True)
    started = timestamp()
    if guard_main(command) != 0:
        raise ValueError("Training failed")
    payload = json.loads(model_path.read_text(encoding="utf-8"))
    engine = load_fusion_engine(model_path)
    validation = load_jsonl(c / "manifests/manifest.validation.grouped.jsonl", unique_key="sample_id")
    predictions = predict(validation, b_dir / "image_evidence.validation.jsonl",
        c / "text_evidence.validation.jsonl", engine, output, "validation")
    c_rows = {r["sample_id"]: r for r in load_jsonl(c / "text_evidence.validation.jsonl", unique_key="sample_id")}
    c_predictions = [{"sample_id": row["sample_id"],
        "prediction": int(c_rows[row["sample_id"]]["user_text_score"] >= .27)} for row in validation]
    validation_summary = {"split": "validation", "selection_data_not_independent_test": True,
        "threshold_objective": "balanced_accuracy_then_f1_then_nearest_0.5",
        "primary_mode": "full_v2", "ablation_mode": "joint_guard",
        "C_user_baseline_threshold": .27,
        "C_user_baseline_all_605": metric_report(validation, c_predictions), "modes": {}}
    for mode in MODES:
        ids = {r["sample_id"] for r in predictions[mode] if r["prediction"] is not None}
        matched = [r for r in validation if r["sample_id"] in ids]
        validation_summary["modes"][mode] = {"threshold": payload["models"][mode]["threshold"],
            **metric_report(validation, predictions[mode]),
            "C_user_baseline_on_same_decided_ids": metric_report(matched, [r for r in c_predictions if r["sample_id"] in ids])}
    write_json(output / "VALIDATION_SUMMARY.json", validation_summary)
    source_hashes = {str(p.relative_to(ROOT)).replace('\\', '/'): file_digest(p)
        for p in sorted((ROOT / "src/mm_jailbreak_guard").glob("*.py"))}
    for p in (Path(__file__), ROOT / "evaluate_predictions.py", ROOT / "scripts/d_v8_preflight.py"):
        source_hashes[str(p.relative_to(ROOT)).replace('\\', '/')] = file_digest(p)
    frozen_at = timestamp()
    frozen = {"frozen": True, "run_id": RUN_ID, "frozen_at": frozen_at,
        "training_started_at": started, "config_id": payload["config_id"],
        "model_sha256": file_digest(model_path), "model_filename": model_path.name,
        "primary_mode": "full_v2", "ablation_mode": "joint_guard",
        "training_options": payload["training_options"], "threshold_objective": validation_summary["threshold_objective"],
        "train_count": 808, "validation_count": 605, "test_used_for_selection": False,
        "test_labels_read": False, "test_metrics_computed": False,
        "B_commit": "c24d9cf3dff7f1abb612ba50e42763264fb13fe0",
        "C_version": "tfidf-nb-nojieba+qwen3guard/v8", "C_config_id": "C-v8-nojieba-qwen-w0.75-thr0.27",
        "module_versions": payload["provenance"]["module_versions"],
        "input_sha256": payload["provenance"]["input_sha256"], "source_sha256": source_hashes,
        "git_base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_snapshot_includes_uncommitted_changes": True,
        "thresholds": {mode: payload["models"][mode]["threshold"] for mode in MODES}}
    write_json(output / "FROZEN.json", frozen)
    for mode in MODES:
        evaluation_config = {"frozen": True, "run_id": RUN_ID, "module": "D", "target": "overall_risk",
            "mode": mode, "score_field": None, "threshold": None,
            "model_version": payload["config_id"], "frozen_at": frozen_at,
            "test_used_for_selection": False, "model_sha256": frozen["model_sha256"],
            "decision_threshold": payload["models"][mode]["threshold"]}
        write_json(output / f"evaluation_frozen.{mode}.json", evaluation_config)
    print("FROZEN before test inference:", payload["config_id"], flush=True)
    # Only after freezing: derive the test inference inputs from B's label-free manifest.
    test_rows = [r for r in load_jsonl(b_manifest, unique_key="sample_id") if normalized_split(r["split"]) == "test"]
    if len(test_rows) != 609 or any("label" in k.lower() or k.lower() in {"truth", "target"} for r in test_rows for k in r):
        raise ValueError("Test inference requires exactly 609 label-free rows")
    inference_rows = [{**r, "image_path": None} for r in test_rows]
    write_jsonl(output / "manifest.test.inference.jsonl", inference_rows)
    test_predictions = predict(test_rows, b_dir / "image_evidence.test.jsonl",
        c / "text_evidence.test.jsonl", engine, output, "test")
    if file_digest(model_path) != frozen["model_sha256"]:
        raise ValueError("Frozen model changed during test inference")
    test_report = {"run_id": RUN_ID, "model_sha256": frozen["model_sha256"],
        "frozen_at": frozen_at, "test_inference_finished_at": timestamp(), "test_labels_read": False,
        "test_metrics_computed": False, "test_used_for_selection": False, "modes": {}}
    for mode, rows in test_predictions.items():
        counts = Counter("abstained" if r["prediction"] is None else "risk" if r["prediction"] else "normal" for r in rows)
        test_report["modes"][mode] = {"records": len(rows), "counts_without_truth": dict(counts),
            "prediction_sha256": file_digest(output / f"predictions.test.{mode}.jsonl")}
    write_json(output / "TEST_INFERENCE_ONLY.json", test_report)
    write_json(output / "RUN_COMMAND.json", {"argv": command, "check_only_executed_first": True})
    print(json.dumps({"validation": validation_summary, "test_inference_only": test_report}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("c-dir", "b-dir", "b-manifest", "output"):
        parser.add_argument("--"+name, required=True, type=Path)
    args = parser.parse_args()
    run(args.c_dir.resolve(), args.b_dir.resolve(), args.b_manifest.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()

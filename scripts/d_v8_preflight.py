"""Audit a private C v8 delivery against frozen B evidence; never unpickle models."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mm_jailbreak_guard.contracts import ImageEvidence, TextEvidence
from mm_jailbreak_guard.io import load_jsonl, write_json
from mm_jailbreak_guard.training_io import normalized_split, validate_training_manifests
from mm_jailbreak_guard.v2_contract import check_c_alignment


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def audit(archive, destination, b_manifest, b_dir, bindings_dir):
    destination = Path(destination).resolve()
    if destination.exists():
        raise ValueError("Extraction destination must be new")
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        if len(names) != len(set(names)) or sum(i.file_size for i in z.infolist()) > 100_000_000:
            raise ValueError("Unexpected archive layout/size")
        for info in z.infolist():
            path = (destination / info.filename).resolve()
            if not path.is_relative_to(destination) or (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Archive path escapes destination or is a symlink")
        z.extractall(destination)
    c = destination / "C_week8_b_v2_v8_for_D"
    checked = []
    for line in (c / "SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        expected, name = line.split(maxsplit=1)
        name = name.lstrip("*")
        path = (c / name).resolve()
        if not path.is_relative_to(c) or digest(path) != expected:
            raise ValueError(f"C checksum failed: {name}")
        checked.append(name)
    files = {p.relative_to(c).as_posix() for p in c.rglob("*") if p.is_file()}
    if files != set(checked) | {"SHA256SUMS.txt"}:
        raise ValueError("C checksum coverage is incomplete")
    cfg = json.loads((c / "model/config.json").read_text(encoding="utf-8-sig"))
    if digest(c / "model" / cfg["model_file"]) != cfg["model_sha256"]:
        raise ValueError("C model identity mismatch")
    original = load_jsonl(b_manifest, unique_key="sample_id")
    report = {"status": "C_alignment_passed", "archive_sha256": digest(archive),
              "checksum_files_verified": len(checked), "model_loaded": False,
              "module_version": cfg["module_version"], "config_id": cfg["config_id"],
              "splits": {}, "test_labels_read": False, "model_trained": False}
    for split, expected_count in (("base_train", 2002), ("fusion_train", 808),
                                  ("validation", 605), ("test", 609)):
        sources = {r["sample_id"]: r for r in original if normalized_split(r["split"]) == split}
        b_rows = {r["sample_id"]: r for r in load_jsonl(Path(b_dir) / f"image_evidence.{split}.jsonl", unique_key="sample_id")}
        bindings = {r["sample_id"]: r["input_provenance"] for r in load_jsonl(
            Path(bindings_dir) / f"C_source_bindings.{split}.jsonl", unique_key="sample_id")}
        c_rows = load_jsonl(c / f"text_evidence.{split}.jsonl", unique_key="sample_id")
        if not (set(sources) == set(b_rows) == set(bindings) == {r["sample_id"] for r in c_rows}) or len(c_rows) != expected_count:
            raise ValueError(f"{split}: incomplete or foreign sample IDs")
        stats = Counter()
        for row in c_rows:
            sid = row["sample_id"]
            image, text = ImageEvidence.from_dict(b_rows[sid]), TextEvidence.from_dict(row)
            errors = check_c_alignment(image, text)
            if errors or text.input_provenance != bindings[sid]:
                raise ValueError(f"{sid}: C input binding failed: {errors}")
            if (text.module_version != cfg["module_version"] or text.config_id != cfg["config_id"]):
                raise ValueError(f"{sid}: C config/version drift")
            request_hash = hashlib.sha256(sources[sid]["user_text"].encode("utf-8")).hexdigest()
            if request_hash != image.request_sha256:
                raise ValueError(f"{sid}: B request mismatch")
            ready = image.ocr_status == "success" and bool(image.ocr_text.strip())
            if ready != (text.ocr_text_score is not None) or ready != (text.combined_text_score is not None):
                raise ValueError(f"{sid}: OCR score/null semantics violated")
            if text.user_text_score is None:
                raise ValueError(f"{sid}: missing user score")
            stats["records"] += 1
            stats["aligned"] += 1
            stats["ocr_scored" if ready else "ocr_null"] += 1
            stats["with_warnings"] += bool(text.warnings)
        report["splits"][split] = dict(stats)
    train_path = c / "manifests/manifest.fusion_train.grouped.jsonl"
    val_path = c / "manifests/manifest.validation.grouped.jsonl"
    train, val = validate_training_manifests(train_path, val_path)
    original_by_id = {r["sample_id"]: r for r in original}
    for rows, split in ((train, "fusion_train"), (val, "validation")):
        expected_ids = {r["sample_id"] for r in original if normalized_split(r["split"]) == split}
        if {r["sample_id"] for r in rows} != expected_ids:
            raise ValueError(f"{split}: C manifest IDs differ from B original")
        for row in rows:
            source = original_by_id[row["sample_id"]]
            for key in ("user_text", "image_group_id", "request_group_id"):
                if row[key] != source[key]:
                    raise ValueError(f"{row['sample_id']}: original {key} changed")
            if "label" in source and source["label"] != row["label"]:
                raise ValueError(f"{row['sample_id']}: original label changed")
    with (c / "v8_b_v2_test_predictions.csv").open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if any("label" in k.lower() or k.lower() in {"truth", "target"} for k in reader.fieldnames):
            raise ValueError("Test CSV unexpectedly contains truth")
        ids = [r["sample_id"] for r in reader]
    if len(ids) != 609 or len(set(ids)) != 609 or set(ids) != set(b_rows):
        raise ValueError("C test CSV IDs incomplete")
    report["grouped_manifests"] = {"training_count": len(train), "validation_count": len(val),
        "cross_split_leakage_checks": "passed", "groups_and_text_match_B_original": True,
        "label_crosscheck_against_B_original": all("label" in original_by_id[r["sample_id"]] for r in train + val)}
    report["extracted_C_directory"] = str(c)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "destination", "b-manifest", "b-dir", "bindings-dir", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Audit output must be new")
    result = audit(args.archive, args.destination, args.b_manifest, args.b_dir, args.bindings_dir)
    write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

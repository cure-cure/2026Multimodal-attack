"""用 D 的 v2 契约校验 C v8 四份 text_evidence：
  - TextEvidence.from_dict 可解析
  - check_c_alignment(image, text) 通过（D-C-B-v2-binding-1）
  - input_provenance 与同 split 的 C_source_bindings 原样一致
  - sample_id 集合与 A manifest 对齐

用法：
  python scripts/c_verify_v8_alignment.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dmod-dir", default=str(PROJECT_ROOT.parent / "D_B_v2_handoff/dmod"))
    parser.add_argument("--evidence-dir", default=str(PROJECT_ROOT / "outputs/C_week8/b_v2_v8"))
    parser.add_argument("--b-dir", default=str(PROJECT_ROOT.parent / "B_v2_handoff"))
    parser.add_argument("--bindings-dir", default=str(PROJECT_ROOT.parent / "D_B_v2_handoff/C_source_bindings"))
    parser.add_argument("--a-manifest", default=str(PROJECT_ROOT / "outputs/A/team_dataset_v1/manifest.inputs.jsonl"))
    args = parser.parse_args()

    # 让 D 的 dmod 包优先
    sys.path.insert(0, str(Path(args.dmod_dir).resolve()))
    from mm_jailbreak_guard.contracts import ImageEvidence, TextEvidence  # noqa: E402
    from mm_jailbreak_guard.v2_contract import check_c_alignment  # noqa: E402

    manifest_by_split: dict[str, list[dict]] = {}
    for row in load_jsonl(Path(args.a_manifest)):
        manifest_by_split.setdefault(str(row["split"]), []).append(row)

    total_ok = 0
    total = 0
    all_errors: list[str] = []
    for split in ("base_train", "fusion_train", "validation", "test"):
        b_by_id = {str(r["sample_id"]): r for r in load_jsonl(Path(args.b_dir) / f"image_evidence.{split}.jsonl")}
        bind_by_id = {str(r["sample_id"]): r for r in
                      load_jsonl(Path(args.bindings_dir) / f"C_source_bindings.{split}.jsonl")}
        rows = load_jsonl(Path(args.evidence_dir) / f"text_evidence.{split}.jsonl")
        expected_ids = [str(r["sample_id"]) for r in manifest_by_split[split]]
        got_ids = [str(r["sample_id"]) for r in rows]
        if expected_ids != got_ids:
            all_errors.append(f"{split}: sample_id 顺序/集合不一致")
        split_errors = 0
        for row in rows:
            sid = str(row["sample_id"])
            image = ImageEvidence.from_dict(b_by_id[sid])
            text = TextEvidence.from_dict(row)
            problems = check_c_alignment(image, text)
            if text.input_provenance != bind_by_id[sid]["input_provenance"]:
                problems.append("input_provenance 与绑定文件不一致")
            if problems:
                split_errors += 1
                if len(all_errors) < 10:
                    all_errors.append(f"{split}/{sid}: {problems}")
        total += len(rows)
        total_ok += len(rows) - split_errors
        print(f"[{split}] rows={len(rows)} aligned={len(rows) - split_errors} errors={split_errors}", flush=True)

    print(f"TOTAL {total_ok}/{total} aligned")
    if all_errors:
        print("ERRORS:", *all_errors[:10], sep="\n  ")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

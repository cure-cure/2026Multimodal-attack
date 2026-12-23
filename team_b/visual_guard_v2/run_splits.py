"""Explicit later-stage export. Default is a cheap dry run; never trains/evaluates."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

from .backends import from_config
from .prepare import HERE, REPO, EXTRACTED

SPLITS = ("base_train", "fusion_train", "validation", "test")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    dataset = EXTRACTED/"data/team_dataset_v1"
    parser.add_argument("--config", type=Path, default=HERE/"runtime.local.json")
    parser.add_argument("--manifest", type=Path, default=dataset/"manifest.inputs.grouped.jsonl")
    parser.add_argument("--image-root", type=Path, default=dataset)
    parser.add_argument("--output-dir", type=Path, default=REPO/"artifacts/b_v2")
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--run-models", action="store_true")
    parser.add_argument("--allow-full-run", action="store_true")
    parser.add_argument("--persistent-workers", action="store_true",
                        help="Reuse OCR and Qwen models; keep inference and cache identity unchanged")
    parser.add_argument("--max-retries", type=int, default=5,
                        help="Retries after the first failed attempt before recording uncertainty and continuing")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]
    ids = [r.get("sample_id") for r in rows]
    if any(not isinstance(s, str) or not s.strip() for s in ids) or len(set(ids)) != len(ids):
        raise ValueError("missing/duplicate sample_id")
    if any(r.get("split") not in SPLITS for r in rows):
        raise ValueError("unknown split; no inferred reassignment")
    provider = from_config(args.config, persistent=args.persistent_workers)
    if not args.run_models:
        print(json.dumps({"status": "dry_run", "counts": dict(Counter(r["split"] for r in rows)),
                          "config_id": provider.config.effective_id,
                          "inference_performed": False}))
        return
    if not args.allow_full_run:
        parser.error("full export requires --run-models --allow-full-run")
    digest = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.persistent_workers:
        from .persistent import EXECUTION_VERSION
        from datetime import datetime, timezone
        execution = {"started_at": datetime.now(timezone.utc).isoformat(),
                     "pid": os.getpid(), "execution_version": EXECUTION_VERSION,
                     "config_id": provider.config.effective_id,
                     "input_manifest_sha256": digest,
                     "max_retries": args.max_retries}
        execution["code_sha256"] = {
            name: hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
            for name in ("worker.py", "backends.py", "persistent.py", "run_splits.py")}
        with (args.output_dir/"execution_runs.jsonl").open("a", encoding="utf-8") as runs:
            runs.write(json.dumps(execution)+"\n")
        print(json.dumps(execution), flush=True)
    for split in ([args.split] if args.split else SPLITS):
        selected = [r for r in rows if r["split"] == split]
        target = args.output_dir/f"image_evidence.{split}.jsonl"
        partial = target.with_suffix(".jsonl.partial")
        # Validate completed files before skipping them; never overwrite results.
        existing = target if target.exists() else partial
        done = []
        if existing.exists():
            done = [json.loads(line) for line in existing.read_text().splitlines() if line.strip()]
            if (len(done) > len(selected) or
                [r["sample_id"] for r in done] != [r["sample_id"] for r in selected[:len(done)]] or
                any(r.get("config_id") != provider.config.effective_id or
                    r.get("input_manifest_sha256") != digest for r in done)):
                raise ValueError(f"incompatible resume output: {existing}; use a new output directory")
        if target.exists():
            if len(done) != len(selected):
                raise ValueError(f"incomplete final file: {target}")
            print(f"{split}: existing complete output, skipped", flush=True)
            continue
        # The partial file is the checkpoint. A later invocation validates it
        # and resumes at its first missing sample automatically.
        print(f"{split}: resume {len(done)}/{len(selected)}", flush=True)
        with partial.open("a", encoding="utf-8") as stream:
            for row in selected[len(done):]:
                path = Path(row["image_path"]) if row.get("image_path") else None
                if path is not None and not path.is_absolute():
                    path = args.image_root/path
                request = dict(sample_id=row["sample_id"], user_text=row["user_text"],
                               image_path=str(path) if path else None,
                               input_manifest_sha256=digest)
                for attempt in range(args.max_retries + 1):
                    record = provider.analyze_v2(request)
                    failed = any(state.status != "success" for state in record.branch_states.values())
                    print(split, row["sample_id"], f"attempt={attempt + 1}/{args.max_retries + 1}",
                          {k: v.status for k, v in record.branch_states.items()}, flush=True)
                    if not failed:
                        break
                    with target.with_suffix(".errors.jsonl").open("a", encoding="utf-8") as errors:
                        errors.write(json.dumps(record.as_dict(), ensure_ascii=False, allow_nan=False)+"\n")
                    if attempt < args.max_retries:
                        continue
                    # Keep the failed record as an explicit uncertain output and
                    # advance. It is never interpreted as a safe sample.
                    break
                stream.write(json.dumps(record.as_dict(), ensure_ascii=False, allow_nan=False)+"\n")
                stream.flush()
        os.link(partial, target)  # fails if someone created the final output meanwhile
        partial.unlink()
        print(f"{split}: wrote {len(selected)} records", flush=True)


if __name__ == "__main__":
    main()

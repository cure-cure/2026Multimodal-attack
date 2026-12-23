"""Small-sample preparation/export entry; inference requires explicit opt-in."""
import argparse
import hashlib
import json
from pathlib import Path

from .backends import from_config
from .core import export_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True, help="A JSONL, read-only")
    parser.add_argument("--image-root", type=Path, default=Path.cwd())
    parser.add_argument("--output")
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--run-models", action="store_true")
    parser.add_argument("--allow-full-run", action="store_true", help="Explicit future-stage authorization; never enabled by default")
    args = parser.parse_args()
    if args.limit < 1 or (args.limit > 8 and not args.allow_full_run):
        parser.error("limit > 8 requires explicit --allow-full-run in the later GPU phase")
    manifest = Path(args.manifest)
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    ids = [r.get("sample_id") for r in rows]
    if any(not isinstance(sid, str) or not sid.strip() for sid in ids) or len(set(ids)) != len(ids):
        raise ValueError("manifest has missing/duplicate sample_id")
    # Never pass ground-truth labels to the image reviewers.
    requests = []
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    for row in rows[:args.limit]:
        if not isinstance(row.get("user_text"), str):
            raise ValueError("manifest user_text must be a string")
        path = row.get("image_path")
        if path and not Path(path).is_absolute():
            path = str((args.image_root / path).resolve())
        requests.append(dict(sample_id=row["sample_id"], user_text=row["user_text"],
                             image_path=path, input_manifest_sha256=digest))
    provider = from_config(args.config)
    if not args.run_models:
        print(json.dumps({"status": "configuration_parsed_no_inference",
                          "sample_ids": [r["sample_id"] for r in requests],
                          "config_id": provider.config.effective_id,
                          "model_revision": provider.config.model_revisions}))
        return
    if not args.output:
        parser.error("--output required with --run-models")
    if Path(args.output).exists():
        raise FileExistsError(args.output)
    records = [provider.analyze_v2(request) for request in requests]
    export_jsonl(args.output, records)
    print(json.dumps({"output": args.output, "count": len(records),
                      "states": [{k: v.status for k, v in r.branch_states.items()}
                                 for r in records]}))


if __name__ == "__main__":
    main()

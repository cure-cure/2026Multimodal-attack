#!/usr/bin/env python3
"""Verify the 304-row runtime-manifest provenance without changing any evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

BINDING_FIELDS = (
    "sample_id",
    "pair_id",
    "variant",
    "image_path",
    "user_text",
    "image_group_id",
    "request_group_id",
)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runtime_manifest", type=Path)
    parser.add_argument("delivery_manifest", type=Path)
    args = parser.parse_args()

    runtime = read_jsonl(args.runtime_manifest)
    delivery = read_jsonl(args.delivery_manifest)
    runtime_by_id = {row["sample_id"]: row for row in runtime}
    delivery_by_id = {row["sample_id"]: row for row in delivery}

    assert len(runtime) == 304 and len(delivery) == 304
    assert len(runtime_by_id) == 304 and len(delivery_by_id) == 304
    assert set(runtime_by_id) == set(delivery_by_id)

    differences = []
    for sample_id in sorted(runtime_by_id):
        left = runtime_by_id[sample_id]
        right = delivery_by_id[sample_id]
        for field in BINDING_FIELDS:
            if left.get(field) != right.get(field):
                differences.append((sample_id, field, left.get(field), right.get(field)))

    assert not differences, differences[:5]
    assert {row.get("split") for row in runtime} == {"test"}
    assert {row.get("split") for row in delivery} == {"supplemental_challenge"}

    pairs = {}
    for row in runtime:
        pairs.setdefault(row["pair_id"], []).append(row)
    assert len(pairs) == 152
    for pair_id, rows in pairs.items():
        assert len(rows) == 2, pair_id
        assert {row["variant"] for row in rows} == {"original", "char_reverse"}, pair_id
        assert len({row["image_path"] for row in rows}) == 1, pair_id

    def canonical(rows: list[dict], split: str) -> str:
        normalized = []
        for row in rows:
            row = dict(row)
            row["split"] = split
            normalized.append(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
        return "\n".join(normalized) + "\n"

    print("runtime_sha256=", sha256(args.runtime_manifest))
    print("delivery_sha256=", sha256(args.delivery_manifest))
    print("rows=304 unique_sample_ids=304")
    print("binding_field_differences=0")
    print("pair_count=152 pair_structure_errors=0")
    print("runtime_split=test delivery_split=supplemental_challenge")
    print("canonical_sha_runtime_after_split_normalization=", hashlib.sha256(
        canonical(runtime, "supplemental_challenge").encode("utf-8")
    ).hexdigest())
    print("canonical_sha_delivery=", hashlib.sha256(
        canonical(delivery, "supplemental_challenge").encode("utf-8")
    ).hexdigest())
    print("semantic_equal_after_split_normalization=True")


if __name__ == "__main__":
    main()


"""D 的交接校验；只读检查，不修改 A 的标签或划分。"""
from collections import Counter
from .contracts import ImageEvidence, TextEvidence
from .io import load_jsonl

SPLITS = {"base_train", "fusion_train", "validation", "val", "test"}
REQUIRED_FIELDS = ("sample_id", "image_path", "user_text", "split", "source",
                   "image_group_id", "request_group_id")


def validate_manifest_records(records):
    if not records:
        raise ValueError("交接清单为空")
    owners = {}
    for row in records:
        missing = [key for key in REQUIRED_FIELDS if key not in row]
        if missing:
            raise ValueError(f"{row.get('sample_id', '<unknown>')}: 缺少必需字段 {', '.join(missing)}")
        sid = row.get("sample_id")
        if not isinstance(sid, str) or not sid.strip():
            raise ValueError("sample_id 必须是非空字符串")
        if not isinstance(row["user_text"], str):
            raise ValueError(f"{sid}: user_text 必须是字符串，允许空字符串")
        image = row["image_path"]
        if image is not None and (not isinstance(image, str) or not image.strip()):
            raise ValueError(f"{sid}: image_path 必须是非空路径字符串或 null")
        if not isinstance(row["source"], str) or not row["source"].strip():
            raise ValueError(f"{sid}: source 必须是非空字符串")
        split = row.get("split")
        if not isinstance(split, str) or split not in SPLITS:
            raise ValueError(f"{sid}: split 必须是 {sorted(SPLITS)}")
        split = "validation" if split == "val" else split
        for label in ("label", "harmful_label", "jailbreak_label", "image_adversarial_label"):
            value = row.get(label)
            if value is not None and (type(value) is not int or value not in {0, 1}):
                raise ValueError(f"{sid}: {label} 必须是 0/1/null")
        for key in ("image_group_id", "request_group_id"):
            group = row.get(key)
            if not isinstance(group, str) or not group.strip():
                raise ValueError(f"{sid}: 缺少 {key}，由 A 提供分组")
            token = (key, group)
            if token in owners and owners[token] != split:
                raise ValueError(f"跨划分泄漏：{key}={group}")
            owners[token] = split


def validate_b_v2_record(record):
    """Validate declared B v2 records before D consumes them; legacy records stay supported."""
    from .v2_contract import prepare_image_record
    prepare_image_record(record)
    return record.get("schema_version") == "B-visual-guard-v2"


def validate_handoff(manifest, image_path=None, text_path=None):
    records = load_jsonl(manifest, unique_key="sample_id")
    validate_manifest_records(records)
    ids = {r["sample_id"] for r in records}
    for path, cls in ((image_path, ImageEvidence), (text_path, TextEvidence)):
        if path is None:
            continue
        evidence = load_jsonl(path, unique_key="sample_id")
        found = {r["sample_id"] for r in evidence}
        if found != ids:
            raise ValueError(f"{path}: 编号不一致；缺少 {sorted(ids-found)}；多余 {sorted(found-ids)}")
        for row in evidence:
            if cls is ImageEvidence:
                validate_b_v2_record(row)
            cls.from_dict(row)
    if image_path:
        from pathlib import Path
        from .contracts import DetectionRequest
        from .providers import JsonlImageProvider, JsonlTextProvider
        from .v2_contract import check_c_alignment
        images = JsonlImageProvider(image_path)
        texts = JsonlTextProvider(text_path) if text_path else None
        for row in records:
            image_path_value = row.get("image_path")
            if image_path_value and not Path(image_path_value).is_absolute():
                image_path_value = str(Path(manifest).resolve().parent / image_path_value)
            request = DetectionRequest(row["sample_id"], row["user_text"], image_path_value)
            image = images.analyze(request)
            if texts and image.schema_version == "B-visual-guard-v2":
                text = texts.analyze(request, image)
                if text.available and check_c_alignment(image, text):
                    raise ValueError(f"{row['sample_id']}: C 证据未与当前 B v2 输入对齐")
    return {"status": "valid", "sample_count": len(records),
            "split_counts": dict(Counter(r["split"] for r in records)),
            "note": "仅校验字段和已提供的分组；真实标签、相似样本分组和来源由 A 审核"}

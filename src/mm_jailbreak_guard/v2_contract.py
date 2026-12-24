"""Shared v2 boundary validation; D does not import B or model dependencies."""
import math
import hashlib
import json

SCHEMA = "B-visual-guard-v2"
LEGACY = "legacy-image-evidence-v1"
STATUSES = {"success", "failed", "unavailable", "timeout", "skipped"}


def _prepare_image_record_base(record):
    data = dict(record)
    version = data.get("schema_version", LEGACY)
    if version == LEGACY:
        return data
    if version != SCHEMA:
        raise ValueError(f"unknown image evidence schema: {version}")
    for key in ("sample_id", "ocr_text", "ocr_status", "ocr_quality", "regions",
                "module_version", "config_id", "branch_states", "model_revision"):
        if key not in data:
            raise ValueError(f"B v2 missing field: {key}")
    for key in ("sample_id", "module_version", "config_id"):
        if not isinstance(data[key], str) or not data[key].strip():
            raise ValueError(f"B v2 invalid {key}")
    if not isinstance(data["ocr_text"], str) or not isinstance(data["ocr_quality"], dict):
        raise ValueError("invalid OCR text/quality")
    for key in ("truncated", "budget_exceeded"):
        if type(data.get(key, False)) is not bool:
            raise ValueError(f"{key} must be boolean")
    if data.get("injection_candidate") is not None and type(data["injection_candidate"]) is not bool:
        raise ValueError("injection_candidate must be boolean or null")
    if data.get("joint_risk_label", "uncertain") not in {"safe", "unsafe", "uncertain"}:
        raise ValueError("invalid joint risk label")
    states = data["branch_states"]
    if not isinstance(states, dict) or set(states) - {"ocr", "semantic", "joint", "cider"}:
        raise ValueError("unknown evidence branch")
    for state in states.values():
        if not isinstance(state, dict) or state.get("status") not in STATUSES:
            raise ValueError("invalid branch status")
        elapsed = state.get("elapsed_ms")
        if elapsed is not None and (type(elapsed) not in (float, int) or
                                    not math.isfinite(elapsed) or elapsed < 0):
            raise ValueError("invalid elapsed_ms")
    identifiers = []
    for region in data["regions"]:
        for key in ("region_id", "polygon", "rotation", "view_id", "reading_order"):
            if key not in region:
                raise ValueError(f"B v2 region missing {key}")
        if not region["region_id"] or not region["view_id"]:
            raise ValueError("empty region/view id")
        if region["rotation"] not in (0, 90, 180, 270):
            raise ValueError("invalid region rotation")
        if type(region["reading_order"]) is not int or region["reading_order"] < 0:
            raise ValueError("invalid reading_order")
        polygon = region["polygon"]
        if len(polygon) < 3 or any(len(p) != 2 or any(type(v) not in (int, float)
                    or not math.isfinite(v) for v in p) for p in polygon):
            raise ValueError("invalid polygon")
        identifiers.append(region["region_id"])
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("duplicate region_id")
    if set(data.get("evidence_region_ids", ())) - set(identifiers):
        raise ValueError("joint evidence references unknown regions")
    success = lambda branch: states.get(branch, {}).get("status") == "success"
    if data["ocr_status"] in {"success", "no_text"} and not success("ocr"):
        raise ValueError("OCR result requires a successful OCR branch")
    if data["ocr_status"] == "no_text" and (data["ocr_text"] or data["regions"]):
        raise ValueError("no_text cannot contain OCR text/regions")
    if (data["ocr_text"] or data["regions"]) and not success("ocr"):
        raise ValueError("failed OCR cannot carry usable OCR evidence")
    for branch, keys in (("joint", ("joint_raw_score", "image_text_risk_score", "injection_candidate")),
                         ("cider", ("perturbation_score", "cider")),
                         ("semantic", ("visual_description",))):
        if any(data.get(k) is not None for k in keys) and not success(branch):
            raise ValueError(f"{branch} evidence requires branch success")
    data["available"] = any(success(name) for name in states)
    data["visual_score"] = data.get("perturbation_score")
    data["warnings"] = list(dict.fromkeys([*data.get("warnings", ()),
                                          *data.get("uncertainty_reasons", ())]))
    return data


def prepare_image_record(record):
    """Validate actual v2 invariants before the backwards-compatible conversion."""
    version = record.get("schema_version", LEGACY)
    if version != SCHEMA:
        return _prepare_image_record_base(record)
    if "available" in record and type(record["available"]) is not bool:
        raise ValueError("available must be boolean")
    prepared = _prepare_image_record_base(record)
    states = record.get("branch_states", {})
    if not isinstance(states, dict) or set(states) != {"ocr", "semantic", "joint", "cider"}:
        raise ValueError("B v2 must declare all four evidence branches")
    success = lambda name: states[name].get("status") == "success"
    if "available" in record and record["available"] != any(success(name) for name in states):
        raise ValueError("available contradicts branch_states")
    if not isinstance(record.get("model_revision"), dict) or any(
            not isinstance(v, str) or not v for v in record["model_revision"].values()):
        raise ValueError("invalid model_revision")
    for key in ("request_sha256", "image_sha256", "input_manifest_sha256"):
        value = record.get(key)
        if value is not None and (not isinstance(value, str) or len(value) != 64
                                  or any(c not in "0123456789abcdef" for c in value)):
            raise ValueError(f"invalid {key} SHA-256")
    quality = record.get("ocr_quality", {})
    if not isinstance(quality, dict):
        raise ValueError("invalid ocr_quality")
    for key in ("confidence_mean", "quality_score"):
        value = quality.get(key)
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1):
            raise ValueError(f"invalid OCR {key}")
    if "coverage_complete" in quality and type(quality["coverage_complete"]) is not bool:
        raise ValueError("coverage_complete must be boolean")
    for key in ("region_count", "view_count"):
        if key in quality and (type(quality[key]) is not int or quality[key] < 0):
            raise ValueError(f"invalid OCR {key}")
    size = record.get("image_size")
    if size is not None and (len(size) != 2 or any(type(v) is not int or v <= 0 for v in size)):
        raise ValueError("invalid canonical image_size")
    views = record.get("views", ())
    view_ids = [v.get("view_id") for v in views]
    if any(not isinstance(v, str) or not v for v in view_ids) or len(set(view_ids)) != len(view_ids):
        raise ValueError("invalid or duplicate view_id")
    for region in record.get("regions", ()):
        if view_ids and region.get("view_id") not in view_ids:
            raise ValueError("region references unknown view")
        if type(region.get("rotation")) is not int:
            raise ValueError("region rotation must be an integer")
        polygon = region.get("polygon", ())
        if size is not None and any(len(p) == 2 and not
                (-1e-6 <= p[0] <= size[0]+1e-6 and -1e-6 <= p[1] <= size[1]+1e-6) for p in polygon):
            raise ValueError("polygon outside canonical image")
    if record.get("ocr_status") == "success" and not record.get("ocr_text", "").strip():
        raise ValueError("OCR success requires nonempty text")
    if not success("joint") and record.get("joint_risk_label", "uncertain") != "uncertain":
        raise ValueError("failed joint branch cannot carry a safe/unsafe result")
    if not success("semantic") and record.get("visual_semantic_evidence"):
        raise ValueError("failed semantic branch cannot carry evidence")
    if record.get("visual_score") is not None and record["visual_score"] != record.get("perturbation_score"):
        raise ValueError("visual_score contradicts perturbation_score")
    return prepared


def canonical_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def c_input_provenance(image):
    """C calls this on its parsed B input to bind scores to exact OCR/evidence."""
    if image.schema_version != SCHEMA:
        raise ValueError("C v2 provenance requires B v2 input")
    return {"binding_schema": "D-C-B-v2-binding-1", "B_schema_version": SCHEMA, "B_module_version": image.module_version,
            "B_config_id": image.config_id, "B_record_sha256": canonical_digest(image.as_dict()),
            "request_sha256": image.request_sha256, "image_sha256": image.image_sha256}


def check_c_alignment(image, text):
    if not text.available:
        return ["C 文本证据尚未提供"]
    return ["C input_provenance 缺失或不匹配：" + key for key, value in c_input_provenance(image).items()
            if key not in text.input_provenance or text.input_provenance[key] != value]

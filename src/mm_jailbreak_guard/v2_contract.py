"""Shared v2 boundary validation; D does not import B or model dependencies."""
import math

SCHEMA = "B-visual-guard-v2"
LEGACY = "legacy-image-evidence-v1"
STATUSES = {"success", "failed", "unavailable", "timeout", "skipped"}


def prepare_image_record(record):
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

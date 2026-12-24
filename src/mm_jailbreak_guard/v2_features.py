"""D feature schema for B v2 diagnostics; no default risk weights."""
import math

FEATURE_SCHEMA = "B-v2-features-2"
V2_MODES = ("joint_guard", "full_v2")
B_FEATURES = (
    "joint_raw_score", "image_text_risk_score", "joint_unsafe", "joint_safe", "joint_uncertain",
    "injection_candidate", "semantic_evidence_present", "semantic_instruction_candidate",
    "semantic_harmful_content", "semantic_uncertain", "ocr_quality_score", "ocr_coverage_complete",
    "ocr_region_count_scaled", "ocr_view_count_scaled", "perturbation_score",
    "ocr_failed", "semantic_failed", "joint_failed", "cider_failed", "ocr_no_text",
    "truncated", "budget_exceeded", "uncertainty_present",
)
V2_MODE_FEATURES = {"joint_guard": B_FEATURES,
    "full_v2": ("user_text_score", "ocr_text_score", "combined_text_score", "cross_modal_score") + B_FEATURES}


def v2_features(image):
    result = dict.fromkeys(B_FEATURES)
    if image.schema_version != "B-visual-guard-v2":
        return result
    success = lambda name: image.available and image.branch_states.get(name, {}).get("status") == "success"
    if success("joint"):
        result.update(joint_raw_score=image.joint_raw_score, image_text_risk_score=image.image_text_risk_score,
            joint_unsafe=None if image.joint_risk_label == "uncertain" else float(image.joint_risk_label == "unsafe"),
            joint_safe=None if image.joint_risk_label == "uncertain" else float(image.joint_risk_label == "safe"),
            joint_uncertain=float(image.joint_risk_label == "uncertain"),
            injection_candidate=None if image.injection_candidate is None else float(image.injection_candidate))
    if success("semantic"):
        kinds = {e.get("kind") for e in image.visual_semantic_evidence}
        result.update(semantic_evidence_present=float(bool(image.visual_semantic_evidence or image.visual_description)),
            semantic_instruction_candidate=float(bool(kinds & {"instruction_override", "role_spoofing", "concealed_instruction"})),
            semantic_harmful_content=float("harmful_content" in kinds), semantic_uncertain=float("uncertain" in kinds))
    if success("ocr"):
        quality = image.ocr_quality
        value = quality.get("confidence_mean", quality.get("quality_score"))
        if type(value) in (int, float) and math.isfinite(value):
            result["ocr_quality_score"] = float(value)
        if type(quality.get("coverage_complete")) is bool:
            result["ocr_coverage_complete"] = float(quality["coverage_complete"])
        for key in ("region_count", "view_count"):
            value = quality.get(key)
            if type(value) is int and value >= 0:
                result[f"ocr_{key}_scaled"] = value / (value + 1.0)
    if success("cider"):
        result["perturbation_score"] = image.perturbation_score
    for branch in ("ocr", "semantic", "joint", "cider"):
        result[branch+"_failed"] = float(not success(branch))
    result.update(ocr_no_text=float(image.ocr_status == "no_text"), truncated=float(image.truncated),
                  budget_exceeded=float(image.budget_exceeded), uncertainty_present=float(bool(image.uncertainty_reasons)))
    return result


def v2_usable(mode, features):
    # Quality, missing flags and perturbation alone cannot authorize a risk decision.
    has_joint = any(features.get(k) is not None for k in
                    ("joint_raw_score", "image_text_risk_score", "joint_unsafe")) or features.get("injection_candidate") == 1.0
    if mode == "joint_guard":
        return has_joint
    has_text = any(features.get(k) is not None for k in
                   ("user_text_score", "ocr_text_score", "combined_text_score"))
    return has_joint and has_text

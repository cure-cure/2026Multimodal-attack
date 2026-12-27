"""CPU orchestration. Model code is injected; each branch fails independently."""
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import signal
import threading
from time import monotonic
import unicodedata

from .core import BranchState, ImageEvidenceV2, OCRCandidate, OCRRegion, OCRView
from .core import deduplicate_regions, rotate_polygon_back

BRANCHES = ("ocr", "semantic", "joint", "cider")
FIELDS = {
    "semantic": {"visual_description", "visual_semantic_evidence"},
    "joint": {"joint_risk_label", "joint_raw_score", "image_text_risk_score",
              "injection_candidate", "evidence_region_ids"},
    "cider": {"perturbation_score", "cider"},
}


def digest(value):
    return hashlib.sha256(value).hexdigest()


def invoke(function, timeout):
    """Deadline for injected synchronous CPU backends on the main POSIX thread.

    Production adapters enforce their own subprocess deadline. Refuse an unbounded
    arbitrary callback on a service thread instead of pretending it has a timeout.
    """
    if threading.current_thread() is not threading.main_thread():
        if not getattr(function, "bounded", False):
            raise RuntimeError("use a bounded subprocess backend outside the main thread")
        return function()
    previous = signal.getsignal(signal.SIGALRM)
    timer = signal.getitimer(signal.ITIMER_REAL)
    if timer[0]:
        raise RuntimeError("an existing alarm owns this thread")
    def expired(*_):
        raise TimeoutError("branch deadline exceeded")
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, timeout)
    try:
        return function()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def view_plan(image, config):
    """Full-image and overlapping local crops, each at four clockwise rotations."""
    width, height = image.size
    boxes = [(0, 0, width, height)]
    if width > config.tile_size or height > config.tile_size:
        stride = config.tile_size - config.tile_overlap
        xs = sorted(set([*range(0, max(1, width-config.tile_size+1), stride),
                         max(0, width-config.tile_size)]))
        ys = sorted(set([*range(0, max(1, height-config.tile_size+1), stride),
                         max(0, height-config.tile_size)]))
        boxes += [(x, y, min(width, x+config.tile_size),
                   min(height, y+config.tile_size)) for y in ys for x in xs]
    # Preserve full views first. Incomplete coverage is explicitly reported.
    planned = len(boxes)*4
    count = 0
    for index, box in enumerate(boxes):
        for angle in (0, 90, 180, 270):
            if count >= config.max_views:
                return
            crop = image.crop(box)
            rotated = crop.rotate(-angle, expand=True)
            view = OCRView(f"crop{index}-r{angle}", angle, *rotated.size,
                           "full_image" if index == 0 else "tile", box)
            count += 1
            yield view, rotated, planned > config.max_views


def run_ocr(backend, request, image, evidence, config):
    regions, views, capped = [], [], False
    for view, pixels, limited in view_plan(image, config):
        capped |= limited
        views.append(view)
        data = dict(backend.recognize(pixels, view))
        if data.get("ocr_status") in {"failed", "unavailable", "timeout"}:
            raise RuntimeError(data.get("error", "OCR view failed"))
        x, y, right, bottom = view.crop_box
        for item in data.get("regions", ()):
            region = OCRRegion.from_dict(dict(item,
                region_id=f"{view.view_id}:{len(regions)}", view_id=view.view_id,
                rotation=view.rotation, reading_order=len(regions)))
            points = rotate_polygon_back(region.polygon, view.rotation, right-x, bottom-y)
            points = tuple((a+x, b+y) for a, b in points)
            if any(a < 0 or b < 0 or a > image.width or b > image.height for a, b in points):
                raise ValueError("OCR polygon outside canonical image")
            regions.append(replace(region, polygon=points, source_text=region.text,
                normalized_text=unicodedata.normalize("NFC", region.text)))
        if len(regions) >= config.max_regions:
            capped = True
            regions = regions[:config.max_regions]
            break
    # Merge duplicate provenance before dropping alternate views.
    unique = deduplicate_regions(regions)
    merged = []
    for region in sorted(unique, key=lambda r: (r.box[1], r.box[0], r.region_id)):
        matches = [r for r in regions if len(deduplicate_regions((region, r))) == 1]
        candidates = tuple(OCRCandidate(r.text, r.confidence, r.view_id)
                           for r in matches)
        merged.append(replace(region, reading_order=len(merged), candidates=candidates))
    return {"regions": tuple(merged), "views": tuple(views),
            "ocr_text": "\n".join(r.text for r in merged),
            "ocr_status": "success" if merged else "no_text",
            "ocr_quality": {"region_count": len(merged), "view_count": len(views),
                            "coverage_complete": not capped,
                            "confidence_mean": sum(r.confidence for r in merged
                                if r.confidence is not None) / max(1, sum(
                                r.confidence is not None for r in merged))},
            "truncated": capped, "budget_exceeded": capped}


def analyze(provider, request):
    request = dict(request) if isinstance(request, dict) else request.as_dict()
    sid = request.get("sample_id")
    if not isinstance(sid, str) or not sid.strip():
        raise ValueError("request.sample_id must be a nonempty string")
    if not isinstance(request.get("user_text", ""), str):
        raise ValueError("user_text must be a string")
    config = provider.config
    request_hash = digest(request.get("user_text", "").encode("utf-8"))
    states = {name: BranchState("unavailable") for name in BRANCHES}
    record = ImageEvidenceV2(sid, None, request_hash, request.get("input_manifest_sha256"),
                            config_id=config.effective_id,
                            model_revision=dict(config.model_revisions),
                            branch_states=states)
    path = request.get("image_path")
    error = None
    try:
        if not path or not Path(path).is_file():
            raise FileNotFoundError("missing_image")
        from PIL import Image, ImageOps
        with Path(path).open("rb") as source:
            image_hash = hashlib.file_digest(source, "sha256").hexdigest()
        record = replace(record, image_sha256=image_hash)
        for key, actual in (("image_sha256", image_hash), ("request_sha256", request_hash)):
            if request.get(key) and request[key] != actual:
                raise ValueError(f"{key}_mismatch")
        with Image.open(path) as raw:
            if raw.width * raw.height > config.max_pixels:
                error = "pixel_budget_exceeded"
                raise ValueError(error)
            orientation = raw.getexif().get(274, 1)
            image = ImageOps.exif_transpose(raw).convert("RGB")
            image.load()
        record = replace(record, image_size=image.size,
                         exif_transform=f"orientation:{orientation}")
    except Exception as exc:
        reason = error or ("missing_image" if isinstance(exc, FileNotFoundError)
                           else f"invalid_image:{type(exc).__name__}:{exc}")
        return replace(record, ocr_status="failed", budget_exceeded=bool(error),
                       uncertainty_reasons=(reason,),
                       branch_states={b: BranchState("skipped", reason) for b in BRANCHES})
    reasons = []
    for branch in BRANCHES:
        backend = getattr(provider, branch)
        if backend is None:
            reasons.append(f"{branch}_backend_unavailable")
            continue
        started = monotonic()
        try:
            def call():
                if branch == "ocr" and hasattr(backend, "recognize"):
                    return run_ocr(backend, request, image, record, config)
                if hasattr(backend, "analyze"):
                    return backend.analyze(request, image, record)
                # Compatibility callback; it owns its OCR coverage and must declare it.
                return backend(image_path=path, config=config)
            call.bounded = getattr(backend, "bounded", False)
            data = dict(invoke(call, config.timeout_seconds))
            if data.get("sample_id", sid) != sid:
                raise ValueError("backend sample_id mismatch")
            if data.get("status", "success") != "success":
                raise RuntimeError(data.get("error", "backend unsuccessful"))
            if branch == "ocr":
                if data.get("ocr_status") in {"failed", "unavailable", "timeout"}:
                    raise RuntimeError("OCR backend unsuccessful")
                regions = tuple(r if isinstance(r, OCRRegion) else OCRRegion.from_dict(r)
                                for r in data.get("regions", ()))
                regions = tuple(replace(r, reading_order=i, source_text=r.source_text if r.source_text is not None else r.text,
                    normalized_text=unicodedata.normalize("NFC", r.text))
                    for i, r in enumerate(deduplicate_regions(regions)))
                capped = len(regions) > config.max_regions or data.get("budget_exceeded", False)
                regions = regions[:config.max_regions]
                # A nonempty text without location must not masquerade as localized OCR.
                if data.get("ocr_text") and not regions:
                    raise ValueError("OCR text requires localized regions")
                changes = dict(ocr_text="\n".join(r.text for r in regions), regions=regions,
                    ocr_status="success" if regions else "no_text",
                    ocr_quality=dict(data.get("ocr_quality", {})),
                    views=tuple(v if isinstance(v, OCRView) else OCRView(**v)
                                for v in data.get("views", ())),
                    truncated=bool(data.get("truncated", False) or capped),
                    budget_exceeded=bool(capped))
                if capped:
                    reasons.append("ocr_budget_exceeded")
                if not regions:
                    reasons.append("no_text_is_not_safe")
            else:
                changes = {k: data[k] for k in FIELDS[branch] if k in data}
                if not changes:
                    raise ValueError("empty branch evidence")
                if branch == "joint":
                    if data.get("joint_risk_label") not in {"safe", "unsafe", "uncertain"}:
                        raise ValueError("joint branch requires a risk label")
                    requested_ids = tuple(str(x) for x in data.get("evidence_region_ids", ()))
                    valid_ids = {r.region_id for r in record.regions}
                    unknown_ids = set(requested_ids) - valid_ids
                    if unknown_ids:
                        # A VLM citation typo is recoverable evidence uncertainty.
                        # Never retain an unverifiable citation or its risk label.
                        changes.update(joint_risk_label="uncertain",
                                      injection_candidate=None,
                                      evidence_region_ids=())
                        reasons.append("joint_unknown_region_uncertain")
                    else:
                        changes["evidence_region_ids"] = requested_ids
                    # No unvalidated self-reported probability is accepted.
                    if data.get("image_text_risk_score") is not None:
                        raise ValueError("calibrated joint risk not enabled in preparation phase")
                    if data.get("joint_risk_label") == "uncertain":
                        reasons.append("joint_uncertain")
                if "visual_semantic_evidence" in changes:
                    changes["visual_semantic_evidence"] = tuple(changes["visual_semantic_evidence"])
                if "evidence_region_ids" in changes:
                    changes["evidence_region_ids"] = tuple(changes["evidence_region_ids"])
            updated = replace(record, **changes)
            # Validate CIDER using the established contract, not jailbreak semantics.
            if branch == "cider" and updated.cider is not None:
                from mm_jailbreak_guard.contracts import CiderEvidence
                CiderEvidence.from_dict(updated.cider)
            from mm_jailbreak_guard.contracts import ImageEvidence
            candidate_states = dict(states, **{branch: BranchState("success")})
            ImageEvidence.from_dict(replace(updated, branch_states=candidate_states).as_dict())
            record = updated
            states[branch] = BranchState("success", elapsed_ms=(monotonic()-started)*1000)
        except Exception as exc:
            status = "timeout" if isinstance(exc, TimeoutError) else "failed"
            states[branch] = BranchState(status, f"{type(exc).__name__}: {exc}",
                                         (monotonic()-started)*1000)
            reasons.append(f"{branch}_{status}")
            if "budget_exceeded" in str(exc):
                record = replace(record, truncated=True, budget_exceeded=True)
                reasons.append(f"{branch}_budget_exceeded")
            if branch == "ocr":
                record = replace(record, ocr_status="failed")
        record = replace(record, branch_states=dict(states))
    return replace(record, uncertainty_reasons=tuple(dict.fromkeys(reasons)))

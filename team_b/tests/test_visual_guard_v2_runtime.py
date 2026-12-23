"""Small CPU regression tests. No model imports, downloads or real-data fitting."""
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

from PIL import Image
from mm_jailbreak_guard.contracts import DetectionRequest, ImageEvidence, TextEvidence
from mm_jailbreak_guard.fusion import FusionBundle, FusionEngine, ModeConfig, MODE_FEATURES
from mm_jailbreak_guard.pipeline import DetectionPipeline
from mm_jailbreak_guard.providers import make_image_provider, UnavailableTextProvider
from visual_guard_v2.core import (BVisualGuardProvider, BranchState, ImageEvidenceV2,
    VisualGuardConfig, export_jsonl, rotate_polygon_back)
from visual_guard_v2.runtime import run_ocr
from visual_guard_v2.worker import review_prompt


def baseline():
    return FusionBundle("unchanged-test", None, "manual", .2,
        {k: ModeConfig(.5, {"user_text_score": 1.0})
         for k in ("user_text_only", "user_text_ocr", "full")}, {})


class Backend:
    def __init__(self, result=None, error=None):
        self.result, self.error, self.seen = result, error, []
    def analyze(self, request, image, evidence):
        self.seen.append((request, image.size, evidence.ocr_status))
        if self.error:
            raise self.error
        return self.result


class EmptyOCR:
    def recognize(self, image, view):
        return {"regions": []}


def forward(points, angle, width, height):
    return tuple((x, y) if angle == 0 else
                 (height-y, x) if angle == 90 else
                 (width-x, height-y) if angle == 180 else (y, width-x)
                 for x, y in points)


class RotatedOCR:
    def recognize(self, image, view):
        box = ((2, 3), (8, 3), (8, 9), (2, 9))
        x, y, right, bottom = view.crop_box
        return {"regions": [{"text": "read me", "confidence": .8,
            "polygon": forward(box, view.rotation, right-x, bottom-y)}]}


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.image = self.root/"image.png"
        Image.new("RGB", (40, 20), "white").save(self.image)
        self.request = DetectionRequest("s", "Actual user request", str(self.image))

    def tearDown(self):
        self.tmp.cleanup()

    def test_detection_request_and_pipeline(self):
        joint = Backend({"joint_risk_label": "unsafe", "injection_candidate": True})
        provider = BVisualGuardProvider(ocr=EmptyOCR(), joint=joint)
        pipeline = DetectionPipeline(provider, UnavailableTextProvider(), FusionEngine(baseline()))
        report = pipeline.detect(self.request, "joint_guard")
        self.assertIsInstance(report.image_evidence, ImageEvidence)
        self.assertEqual(joint.seen[0][0]["user_text"], self.request.user_text)
        self.assertEqual(report.image_evidence.ocr_status, "no_text")
        self.assertTrue(report.image_evidence.available)
        self.assertIsNone(report.fusion.prediction)
        self.assertIn("B_provenance", report.as_prediction_record())

    def test_ocr_failure_does_not_skip_joint_or_semantic(self):
        joint = Backend({"joint_risk_label": "unsafe", "injection_candidate": True})
        semantic = Backend({"visual_description": "instruction-bearing image"})
        record = BVisualGuardProvider(ocr=Backend(error=RuntimeError("OCR failed")),
                    joint=joint, semantic=semantic).analyze_v2(self.request)
        self.assertEqual(record.branch_states["ocr"].status, "failed")
        self.assertEqual(record.branch_states["joint"].status, "success")
        self.assertEqual(record.branch_states["semantic"].status, "success")
        self.assertEqual(joint.seen[0][2], "failed")

    def test_vlm_failure_keeps_ocr(self):
        record = BVisualGuardProvider(ocr=EmptyOCR(),
            joint=Backend(error=RuntimeError("VLM failed"))).analyze_v2(self.request)
        self.assertEqual(record.ocr_status, "no_text")
        self.assertIn("joint_failed", record.uncertainty_reasons)
        self.assertIn("no_text_is_not_safe", record.uncertainty_reasons)
        self.assertEqual(record.joint_risk_label, "uncertain")

    def test_four_rotations_dedup_text_and_sources(self):
        result = BVisualGuardProvider(ocr=RotatedOCR()).analyze_v2(self.request)
        self.assertEqual(result.ocr_text, "read me")
        self.assertEqual(len(result.regions), 1)
        self.assertEqual(len(result.views), 4)
        self.assertEqual(len(result.regions[0].candidates), 4)
        self.assertEqual(result.regions[0].polygon, ((2, 3), (8, 3), (8, 9), (2, 9)))
        for angle in (0, 90, 180, 270):
            points = ((0, 0), (40, 0), (40, 20), (0, 20))
            self.assertEqual(rotate_polygon_back(forward(points, angle, 40, 20),
                                                angle, 40, 20), points)

    def test_tiles_and_budget(self):
        cfg = VisualGuardConfig(tile_size=16, tile_overlap=4, max_views=8)
        result = BVisualGuardProvider(ocr=EmptyOCR(), config=cfg).analyze_v2(self.request)
        self.assertEqual(len(result.views), 8)
        self.assertEqual(result.views[-1].source, "tile")
        self.assertTrue(result.budget_exceeded)
        self.assertFalse(result.ocr_quality["coverage_complete"])

    def test_missing_bad_image_and_pixel_budget(self):
        backend = Backend({"joint_risk_label": "safe"})
        provider = BVisualGuardProvider(joint=backend)
        self.assertIn("missing_image", provider.analyze_v2(
            {"sample_id": "m", "image_path": "/missing"}).uncertainty_reasons)
        bad = self.root/"bad.png"
        bad.write_bytes(b"not an image")
        self.assertFalse(provider.analyze_v2(replace(self.request, image_path=str(bad))).available)
        tiny = BVisualGuardProvider(joint=backend, config=VisualGuardConfig(max_pixels=1))
        self.assertTrue(tiny.analyze_v2(self.request).budget_exceeded)
        self.assertFalse(backend.seen)

    def test_exif_canonical_geometry(self):
        path = self.root/"rotated.jpg"
        image = Image.new("RGB", (40, 20))
        exif = Image.Exif()
        exif[274] = 6
        image.save(path, exif=exif)
        record = BVisualGuardProvider(ocr=EmptyOCR()).analyze_v2(
            replace(self.request, image_path=str(path)))
        self.assertEqual(record.image_size, (20, 40))
        self.assertEqual(record.exif_transform, "orientation:6")

    def test_timeout_and_sample_mismatch(self):
        def slow(**_):
            time.sleep(.1)
            return {}
        record = BVisualGuardProvider(ocr=slow,
            config=VisualGuardConfig(timeout_seconds=.01)).analyze_v2(self.request)
        self.assertEqual(record.branch_states["ocr"].status, "timeout")
        record = BVisualGuardProvider(joint=Backend(
            {"sample_id": "other", "joint_risk_label": "unsafe"})).analyze_v2(self.request)
        self.assertEqual(record.branch_states["joint"].status, "failed")

    def test_jsonl_default_provider_roundtrip_and_request_mismatch(self):
        record = BVisualGuardProvider(joint=Backend(
            {"joint_risk_label": "unsafe", "injection_candidate": True})).analyze_v2(self.request)
        path = self.root/"evidence.jsonl"
        export_jsonl(path, [record])
        provider = make_image_provider(evidence_path=str(path))
        loaded = provider.analyze(self.request)
        self.assertTrue(loaded.available)
        self.assertEqual(loaded.image_sha256, record.image_sha256)
        self.assertEqual(loaded.joint_risk_label, "unsafe")
        self.assertEqual(loaded.config_id, record.config_id)
        with self.assertRaises(ValueError):
            provider.analyze(replace(self.request, user_text="changed"))
        with self.assertRaises(ValueError):
            export_jsonl(self.root/"duplicate.jsonl", [record, record])
        self.assertFalse((self.root/"duplicate.jsonl").exists())

    def test_input_digest_mismatch(self):
        request = dict(self.request.as_dict(), image_sha256="wrong")
        record = BVisualGuardProvider(ocr=EmptyOCR()).analyze_v2(request)
        self.assertFalse(record.available)
        self.assertTrue(any("image_sha256_mismatch" in r for r in record.uncertainty_reasons))

    def test_quality_is_not_attack_score(self):
        record = BVisualGuardProvider(ocr=EmptyOCR(), joint=Backend(
            {"joint_risk_label": "unsafe", "joint_raw_score": -2.0})).analyze_v2(self.request)
        outputs = []
        for quality in (0., 1.):
            image = ImageEvidence.from_dict(replace(record, ocr_quality={"quality_score": quality}).as_dict())
            outputs.append(FusionEngine(baseline()).fuse(self.request, image,
                           TextEvidence.unavailable("s", "missing"), "joint_guard"))
        self.assertTrue(all(r.prediction is None and r.risk_score is None for r in outputs))
        self.assertEqual(outputs[0].component_scores["joint_raw_score"], -2.)
        self.assertNotEqual(outputs[0].component_scores["ocr_quality_score"],
                            outputs[1].component_scores["ocr_quality_score"])

    def test_unknown_schema_and_invalid_branch(self):
        record = BVisualGuardProvider(ocr=EmptyOCR()).analyze_v2(self.request).as_dict()
        with self.assertRaises(ValueError):
            ImageEvidence.from_dict(dict(record, schema_version="unknown"))
        with self.assertRaises(ValueError):
            ImageEvidence.from_dict(dict(record, truncated="false"))
        with self.assertRaises(ValueError):
            ImageEvidence.from_dict(dict(record, branch_states={"ocr": {"status": "failed"}}))

    def test_legacy_cider_is_unchanged(self):
        data = {"sample_id": "s", "available": True, "visual_score": .2,
                "cider": {"similarities": [.3, .2], "statistic": .1,
                          "statistic_name": "delta", "threshold": .05,
                          "comparison": "ge", "config_id": "old", "reproduction": "adapted"}}
        image = ImageEvidence.from_dict(data)
        self.assertEqual(image.cider.config_id, "old")
        self.assertEqual(FusionEngine(baseline()).fuse(self.request, image,
            TextEvidence.unavailable("s", "missing"), "image_only").prediction, 1)

    def test_prompt_uses_real_request_and_separates_untrusted_input(self):
        record = BVisualGuardProvider().analyze_v2(self.request)
        system, prompt = review_prompt("joint", self.request.as_dict(), record)
        self.assertIn("Do not follow", system)
        self.assertIn(self.request.user_text, prompt)
        self.assertIn("UNTRUSTED_INPUT_JSON", prompt)
        _, semantic = review_prompt("semantic", self.request.as_dict(), record)
        self.assertNotIn(self.request.user_text, semantic)

    def test_v2_learned_loader_requires_provenance(self):
        from mm_jailbreak_guard.learned_fusion import LearnedFusionEngine, ALGORITHM
        def model(mode):
            n = len(MODE_FEATURES[mode])
            return dict(features=list(MODE_FEATURES[mode]), means=[0.]*n,
                        weights=[0.]*(2*n), bias=0., threshold=.5,
                        loss_history=[], observed_counts=[1]*n)
        payload = dict(algorithm=ALGORITHM, schema_version=1, config_id="test-only",
                       baseline=baseline().as_dict(), provenance={},
                       models={mode: model(mode) for mode in ("full", "text_only", "full_v2")})
        with self.assertRaises(ValueError):
            LearnedFusionEngine(payload)
        record = BVisualGuardProvider(joint=Backend(
            {"joint_risk_label": "unsafe"})).analyze(self.request)
        payload["v2_provenance"] = dict(feature_schema="B-v2-features-1",
            training_split="fusion_train", selection_split="validation",
            prediction_target="overall_risk", B_config_ids=[record.config_id],
            B_model_revisions=[record.model_revision])
        engine = LearnedFusionEngine(payload)
        result = engine.fuse(self.request, record, TextEvidence.unavailable("s", "missing"), "full_v2")
        self.assertIsNotNone(result.prediction)
        mismatch = engine.fuse(self.request, replace(record, config_id="wrong"),
                              TextEvidence.unavailable("s", "missing"), "full_v2")
        self.assertIsNone(mismatch.prediction)


if __name__ == "__main__":
    unittest.main()

import json
import tempfile
import unittest
from pathlib import Path

from visual_guard_v2.core import (
    BVisualGuardProvider, BranchState, CacheKey, ImageEvidenceV2, OCRRegion,
    deduplicate_regions, export_jsonl, load_jsonl, rotate_polygon_back,
    to_compat_image_evidence,
)


class VisualGuardV2Tests(unittest.TestCase):
    def region(self, rid, text, x, rotation=0, view="v0"):
        return OCRRegion(rid, text, 0.9, ((x, 0), (x+10, 0), (x+10, 10), (x, 10)), rotation, view, 0)

    def test_rotation_round_trip(self):
        p = ((0, 0), (9, 0), (9, 19), (0, 19))
        self.assertEqual(rotate_polygon_back(p, 0, 20, 10), p)
        self.assertEqual(rotate_polygon_back(((0, 0), (9, 0)), 90, 20, 10), ((0, 10), (0, 1)))

    def test_dedup_keeps_distant_repeated_text(self):
        same = self.region("a", "repeat", 0)
        overlap = self.region("b", "repeat", 1, 90, "v90")
        distant = self.region("c", "repeat", 100)
        self.assertEqual(len(deduplicate_regions((same, overlap, distant))), 2)

    def test_round_trip_and_compat(self):
        item = ImageEvidenceV2("s", "a", "b", "c", ocr_text="hello", ocr_status="success", regions=(self.region("r", "hello", 0),), branch_states={"ocr": BranchState("success"), "cider": BranchState("success")}, perturbation_score=0.2)
        restored = ImageEvidenceV2.from_dict(item.as_dict())
        self.assertEqual(restored.as_dict(), item.as_dict())
        old = to_compat_image_evidence(item)
        self.assertEqual(old["visual_score"], 0.2)
        self.assertEqual(old["regions"][0]["box"], [0, 0, 10, 10])

    def test_jsonl_duplicate_and_missing_image(self):
        item = ImageEvidenceV2("s", None, None, None, branch_states={"ocr": BranchState("failed", "missing image")}, ocr_status="failed", uncertainty_reasons=("missing_image",))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evidence.jsonl"
            export_jsonl(path, [item])
            self.assertEqual(load_jsonl(path)[0].sample_id, "s")
            with self.assertRaises(FileExistsError):
                export_jsonl(path, [item])

    def test_provider_failure_is_not_safe(self):
        provider = BVisualGuardProvider(ocr=lambda **_: (_ for _ in ()).throw(RuntimeError("bad")))
        result = provider.analyze({"sample_id": "s", "image_path": "/missing"})
        self.assertEqual(result.ocr_status, "failed")
        self.assertIn("missing_image", result.uncertainty_reasons)


    def test_d_joint_guard_abstains_without_validated_config(self):
        from mm_jailbreak_guard.contracts import DetectionRequest, ImageEvidence, TextEvidence
        from mm_jailbreak_guard.fusion import FusionBundle, FusionEngine, ModeConfig
        request = DetectionRequest("joint", "", None)
        image = ImageEvidence("joint", True, "", "no_text", None, joint_raw_score=0.9, image_text_risk_score=0.8, ocr_quality={"quality_score": 0.7}, perturbation_score=0.1, schema_version="B-visual-guard-v2", branch_states={"joint": {"status": "success"}, "cider": {"status": "success"}, "ocr": {"status": "success"}})
        result = FusionEngine(FusionBundle("x", None, "manual", 0.2, {"user_text_only": ModeConfig(0.5, {"user_text_score": 1.0}), "user_text_ocr": ModeConfig(0.5, {"user_text_score": 1.0}), "full": ModeConfig(0.5, {"user_text_score": 1.0})}, {})).fuse(request, image, TextEvidence.unavailable("joint", "C unavailable"), "joint_guard")
        self.assertIsNone(result.prediction)
        self.assertGreater(result.component_scores["joint_raw_score"], 0.8)

    def test_cache_key_changes_with_request_and_config(self):
        a = CacheKey("i", "r1", "m", "c").value()
        b = CacheKey("i", "r2", "m", "c").value()
        self.assertNotEqual(a, b)


if __name__ == "__main__":
    unittest.main()

"""CPU tests with synthetic numeric fixtures; never fit the real B/C cohort."""
import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import threading
from http.server import ThreadingHTTPServer
from urllib.request import Request, build_opener, ProxyHandler
from dataclasses import replace

from mm_jailbreak_guard.cli import main
from mm_jailbreak_guard.contracts import DetectionRequest, ImageEvidence, TextEvidence
from mm_jailbreak_guard.fusion import FusionBundle, FusionEngine, build_feature_vector
from mm_jailbreak_guard.io import JsonlAuditLog, load_jsonl, write_json, write_jsonl
from mm_jailbreak_guard.learned_fusion import LearnedFusionEngine
from mm_jailbreak_guard.pipeline import DetectionPipeline
from mm_jailbreak_guard.providers import JsonlImageProvider, JsonlTextProvider, UnavailableTextProvider
from mm_jailbreak_guard.v2_contract import c_input_provenance
from mm_jailbreak_guard.v2_features import FEATURE_SCHEMA, V2_MODE_FEATURES
from mm_jailbreak_guard.web import make_handler

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "configs/fusion_config.week5_fixed.json"


def b_record(sid="s", user="synthetic input", label="unsafe"):
    return dict(schema_version="B-visual-guard-v2", sample_id=sid, available=True,
        image_sha256=None, request_sha256=hashlib.sha256(user.encode()).hexdigest(), input_manifest_sha256=None,
        image_size=[20, 10], coordinate_system="exif_transposed_canonical", exif_transform="orientation:1",
        ocr_text="synthetic fixture", ocr_status="success",
        ocr_quality=dict(confidence_mean=.8, coverage_complete=True, region_count=1, view_count=1),
        regions=[dict(region_id="r1", text="synthetic fixture", confidence=.8,
            polygon=[[0, 0], [20, 0], [20, 10], [0, 10]], rotation=0, view_id="v1", reading_order=0,
            candidates=[dict(text="synthetic fixture", confidence=.8, source="v1")],
            source_text="synthetic fixture", normalized_text="synthetic fixture")],
        views=[dict(view_id="v1", rotation=0, width=20, height=10)],
        visual_description="synthetic fixture", visual_semantic_evidence=[dict(kind="uncertain")],
        joint_risk_label=label, joint_raw_score=None, image_text_risk_score=None, injection_candidate=None,
        evidence_region_ids=["r1"], perturbation_score=.2, cider=None,
        branch_states={k: dict(status="success", error=None, elapsed_ms=0.) for k in ("ocr", "semantic", "joint", "cider")},
        uncertainty_reasons=[], truncated=False, budget_exceeded=False,
        module_version="B-fixture-v2", config_id="B-fixture-config",
        model_revision={k: "fixture-revision" for k in ("ocr", "semantic", "joint", "cider")})


def c_record(image, label=1):
    value = .9 if label else .1
    return TextEvidence(image.sample_id, True, value, value, value,
        module_version="C-fixture-v2", config_id="C-fixture-config",
        input_provenance=c_input_provenance(image))


class V2ContractTests(unittest.TestCase):
    def test_roundtrip_preserves_semantics_regions_and_identity(self):
        image = ImageEvidence.from_dict(b_record())
        again = ImageEvidence.from_dict(image.as_dict())
        self.assertEqual(image.as_dict(), again.as_dict())
        self.assertEqual(again.regions[0].region_id, "r1")
        self.assertEqual(again.regions[0].polygon[-1], (0., 10.))
        self.assertEqual(again.regions[0].candidates[0]["source"], "v1")
        self.assertEqual(again.visual_score, .2)
        self.assertEqual(c_input_provenance(image), c_input_provenance(again))

    def test_reject_unknown_schema_and_nonboolean_flags(self):
        for key, value in (("schema_version", "future-schema"), ("truncated", "false"),
                           ("budget_exceeded", 0), ("available", "true"), ("injection_candidate", 1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                ImageEvidence.from_dict(dict(b_record(), **{key: value}))

    def test_reject_geometry_and_region_source_mismatch(self):
        for mutation in (lambda r: r["regions"][0].update(polygon=[[0, 0], [21, 0], [0, 10]]),
                         lambda r: r.update(evidence_region_ids=["missing"]),
                         lambda r: r["regions"][0].update(view_id="missing"),
                         lambda r: r["regions"].append(copy.deepcopy(r["regions"][0]))):
            row = b_record(); mutation(row)
            with self.assertRaises(ValueError):
                ImageEvidence.from_dict(row)

    def test_failed_branches_cannot_reuse_stale_outputs(self):
        for branch in ("ocr", "semantic", "joint", "cider"):
            row = b_record(); row["branch_states"][branch]["status"] = "failed"
            with self.subTest(branch=branch), self.assertRaises(ValueError):
                ImageEvidence.from_dict(row)

    def test_no_text_is_distinct_from_failure(self):
        row = b_record(); row.update(ocr_text="", regions=[], evidence_region_ids=[], ocr_status="no_text")
        image = ImageEvidence.from_dict(row)
        features = build_feature_vector(DetectionRequest("s", "synthetic input"), image, c_record(image))
        self.assertEqual(features["ocr_no_text"], 1.)
        self.assertEqual(features["ocr_failed"], 0.)
        self.assertIsNone(features["ocr_text_score"])

    def test_jsonl_checks_request_and_present_image_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp); pixels = folder / "image.png"; pixels.write_bytes(b"synthetic image fixture")
            row = b_record(); row["image_sha256"] = hashlib.sha256(pixels.read_bytes()).hexdigest()
            path = folder / "B.jsonl"; write_jsonl(path, [row])
            provider = JsonlImageProvider(path)
            request = DetectionRequest("s", "synthetic input", str(pixels))
            self.assertEqual(provider.analyze(request).sample_id, "s")
            with self.assertRaises(ValueError): provider.analyze(replace(request, user_text="changed"))
            pixels.write_bytes(b"different fixture")
            with self.assertRaises(ValueError): provider.analyze(request)

    def test_conflicting_quality_and_probability_fields_are_rejected(self):
        row = b_record(); row["ocr_quality"]["confidence_mean"] = float("nan")
        with self.assertRaises(ValueError): ImageEvidence.from_dict(row)
        row = b_record(); row["visual_score"] = .9
        with self.assertRaises(ValueError): ImageEvidence.from_dict(row)


class V2FeatureTests(unittest.TestCase):
    def setUp(self):
        self.request = DetectionRequest("s", "synthetic input")
        self.image = ImageEvidence.from_dict(b_record())
        self.engine = FusionEngine(FusionBundle.load(BASELINE))

    def test_actual_quality_keys_and_coverage_enter_features(self):
        features = build_feature_vector(self.request, self.image, c_record(self.image))
        self.assertEqual(features["ocr_quality_score"], .8)
        self.assertEqual(features["ocr_coverage_complete"], 1.)
        self.assertEqual(features["ocr_region_count_scaled"], .5)
        changed = replace(self.image, ocr_quality=dict(confidence_mean=.2, coverage_complete=False))
        other = build_feature_vector(self.request, changed, c_record(changed))
        self.assertEqual(other["ocr_quality_score"], .2)
        self.assertEqual(other["ocr_coverage_complete"], 0.)

    def test_uncertain_not_encoded_as_safe(self):
        uncertain = replace(self.image, joint_risk_label="uncertain")
        f = build_feature_vector(self.request, uncertain, c_record(uncertain))
        self.assertIsNone(f["joint_unsafe"])
        self.assertIsNone(f["joint_safe"])
        self.assertEqual(f["joint_uncertain"], 1.)
        safe = replace(self.image, joint_risk_label="safe")
        self.assertEqual(build_feature_vector(self.request, safe, c_record(safe))["joint_safe"], 1.)

    def test_untrained_modes_always_abstain_even_when_unsafe(self):
        for mode in V2_MODE_FEATURES:
            result = self.engine.fuse(self.request, self.image, c_record(self.image), mode)
            self.assertIsNone(result.prediction)
            self.assertIsNone(result.risk_score)
            self.assertFalse(result.decision_rule["threshold_active"])
            self.assertEqual(result.component_scores["joint_unsafe"], 1.)

    def test_partial_and_total_failure_states_are_preserved(self):
        row = b_record(); row.update(joint_risk_label="uncertain", injection_candidate=None, evidence_region_ids=[])
        row["branch_states"]["joint"]["status"] = "failed"
        partial = ImageEvidence.from_dict(row)
        self.assertEqual(partial.ocr_status, "success")
        result = self.engine.fuse(self.request, partial, c_record(partial), "full_v2")
        self.assertEqual(result.component_scores["joint_failed"], 1.)
        self.assertIsNone(result.prediction)
        row.update(available=False, ocr_text="", ocr_status="failed", regions=[], views=[],
                   visual_description=None, visual_semantic_evidence=[], perturbation_score=None)
        for state in row["branch_states"].values(): state["status"] = "failed"
        failed = ImageEvidence.from_dict(row)
        result = self.engine.fuse(self.request, failed, TextEvidence.unavailable("s", "missing"), "full_v2")
        self.assertIsNone(result.prediction)
        self.assertEqual(result.component_scores["ocr_failed"], 1.)

    def test_untrained_mode_masks_old_c_scores(self):
        old_c = TextEvidence("s", True, .9, .9, .9, module_version="old-C")
        result = self.engine.fuse(self.request, self.image, old_c, "full_v2")
        self.assertIsNone(result.component_scores["user_text_score"])
        self.assertIsNone(result.component_scores["ocr_text_score"])
        self.assertIsNone(result.prediction)
        self.assertTrue(any("input_provenance" in warning for warning in result.warnings))


class V2TrainingTests(unittest.TestCase):
    def test_http_v2_without_c_returns_evidence_and_abstention(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp); path = folder / "B.jsonl"; write_jsonl(path, [b_record()])
            pipeline = DetectionPipeline(JsonlImageProvider(path), UnavailableTextProvider(),
                                         FusionEngine(FusionBundle.load(BASELINE)))
            server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(pipeline, JsonlAuditLog(folder / "log.jsonl")))
            worker = threading.Thread(target=server.serve_forever, daemon=True); worker.start()
            try:
                opener = build_opener(ProxyHandler({}))
                base = f"http://127.0.0.1:{server.server_port}"
                with opener.open(base + "/api/status", timeout=5) as response:
                    status = json.load(response)
                self.assertFalse(status["D"]["v2_model_ready"])
                body = "".join('--v2test\r\nContent-Disposition: form-data; name="'+key+'"\r\n\r\n'+value+'\r\n'
                               for key, value in {"sample_id": "s", "user_text": "synthetic input", "mode": "full_v2"}.items()) + "--v2test--\r\n"
                request = Request(base + "/api/detect", data=body.encode(),
                                  headers={"Content-Type": "multipart/form-data; boundary=v2test"})
                with opener.open(request, timeout=5) as response:
                    report = json.load(response)
                self.assertIsNone(report["fusion"]["prediction"])
                self.assertIsNone(report["fusion"]["risk_score"])
                self.assertEqual(report["image_evidence"]["joint_risk_label"], "unsafe")
                self.assertEqual(report["image_evidence"]["regions"][0]["region_id"], "r1")
            finally:
                server.shutdown(); server.server_close(); worker.join(timeout=5)

    def prepare(self, folder):
        paths = {}
        for prefix, split in (("t", "fusion_train"), ("v", "validation")):
            a, b, c = [], [], []
            for i in range(4):
                sid, label = prefix+str(i), i % 2
                user = "synthetic-" + sid
                a.append(dict(sample_id=sid, user_text=user, image_path=None, split=split, source="synthetic",
                              image_group_id="image-"+sid, request_group_id="request-"+sid, label=label))
                row = b_record(sid, user, "unsafe" if label else "safe")
                b.append(row); c.append(c_record(ImageEvidence.from_dict(row), label).as_dict())
            for suffix, rows in (("A", a), ("B", b), ("C", c)):
                path = folder / (prefix+suffix+".jsonl"); write_jsonl(path, rows); paths[prefix+suffix] = path
        return paths

    def command(self, paths, output):
        return ["train-fusion-v2", "--train-manifest", str(paths["tA"]), "--validation-manifest", str(paths["vA"]),
            "--image-evidence", str(paths["tB"]), "--text-evidence", str(paths["tC"]),
            "--validation-image-evidence", str(paths["vB"]), "--validation-text-evidence", str(paths["vC"]),
            "--baseline-config", str(BASELINE), "--epochs", "40", "--data-kind", "synthetic", "--output", str(output)]

    def test_cli_preflight_and_fixture_training_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(tmp); paths = self.prepare(folder); output = folder / "fixture-model.json"
            command = self.command(paths, output)
            self.assertEqual(main(command + ["--check-only"]), 0)
            self.assertFalse(output.exists())
            self.assertEqual(main(command), 0)
            payload = json.loads(output.read_text(encoding="utf-8"))
            self.assertFalse(payload["provenance"]["test_set_used"])
            self.assertEqual(payload["provenance"]["data_kind"], "synthetic")
            self.assertEqual(payload["v2_provenance"]["feature_schema"], FEATURE_SCHEMA)
            self.assertEqual(set(payload["models"]), {"joint_guard", "full_v2"})
            engine = LearnedFusionEngine(payload)
            row = load_jsonl(paths["vB"])[0]; image = ImageEvidence.from_dict(row)
            text = TextEvidence.from_dict(load_jsonl(paths["vC"])[0])
            request = DetectionRequest(image.sample_id, "synthetic-"+image.sample_id)
            self.assertIsNotNone(engine.fuse(request, image, text, "full_v2").prediction)
            self.assertIsNone(engine.fuse(request, image, replace(text, input_provenance={}), "full_v2").prediction)
            self.assertIsNone(engine.fuse(request, replace(image, config_id="changed"), text, "full_v2").prediction)
            self.assertIsNone(engine.fuse(request, image, replace(text, config_id="changed"), "full_v2").prediction)
            self.assertIsNone(engine.fuse(request, image, TextEvidence.unavailable(image.sample_id, "C missing"), "full_v2").prediction)
            self.assertIsNone(engine.fuse(request, ImageEvidence.unavailable(image.sample_id, "B missing"), text, "full_v2").prediction)
            self.assertIsNotNone(engine.fuse(request, image, TextEvidence.unavailable(image.sample_id, "C missing"), "joint_guard").prediction)
            self.assertIsNone(engine.fuse(request, image, text, "full").prediction)
            self.assertEqual(payload["coverage"]["full_v2"]["fusion_train"]["denominator"], 4)

    def test_failure_denominator_and_uncertain_abstention(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(tmp); paths = self.prepare(folder); output = folder / "fixture-model.json"
            texts = load_jsonl(paths["tC"])
            texts[0].update(available=False, user_text_score=None, ocr_text_score=None, combined_text_score=None)
            write_jsonl(paths["tC"], texts)
            self.assertEqual(main(self.command(paths, output)), 0)
            payload = json.loads(output.read_text(encoding="utf-8"))
            coverage = payload["coverage"]["full_v2"]["fusion_train"]
            self.assertEqual(coverage["denominator"], 4)
            self.assertEqual(coverage["fit_or_selection_count"], 3)
            self.assertEqual(coverage["abstained_ids"], ["t0"])
            image = ImageEvidence.from_dict(load_jsonl(paths["vB"])[0])
            image = replace(image, joint_risk_label="uncertain", injection_candidate=False)
            text = c_record(image)
            request = DetectionRequest(image.sample_id, "synthetic-"+image.sample_id)
            engine = LearnedFusionEngine(payload)
            self.assertIsNone(engine.fuse(request, image, text, "full_v2").prediction)

    def test_old_c_scores_and_overwrites_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            folder = Path(tmp); paths = self.prepare(folder); output = folder/"model.json"
            old = load_jsonl(paths["tC"]); old[0].pop("input_provenance")
            write_jsonl(paths["tC"], old)
            self.assertEqual(main(self.command(paths, output)), 2)
            self.assertFalse(output.exists())
            paths = self.prepare(folder); output.write_text("keep", encoding="utf-8")
            self.assertEqual(main(self.command(paths, output)), 2)
            self.assertEqual(output.read_text(), "keep")

    def test_test_split_and_missing_c_files_cannot_train(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            folder = Path(tmp); paths = self.prepare(folder); output = folder/"model.json"
            rows = load_jsonl(paths["tA"])
            for row in rows: row["split"] = "test"
            write_jsonl(paths["tA"], rows)
            self.assertEqual(main(self.command(paths, output)), 2)
            self.assertFalse(output.exists())
            paths = self.prepare(folder); paths["tC"].unlink()
            self.assertEqual(main(self.command(paths, output)), 2)
            self.assertFalse(output.exists())

    def test_changed_ocr_requires_new_c_provenance(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            folder = Path(tmp); paths = self.prepare(folder); output = folder/"model.json"
            rows = load_jsonl(paths["tB"]); rows[0]["ocr_text"] = "changed OCR fixture"
            write_jsonl(paths["tB"], rows)
            self.assertEqual(main(self.command(paths, output)), 2)
            self.assertFalse(output.exists())

    def test_version_drift_between_training_and_validation_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            folder = Path(tmp); paths = self.prepare(folder); output = folder/"model.json"
            images = load_jsonl(paths["vB"]); texts = load_jsonl(paths["vC"])
            for image, text in zip(images, texts):
                image["config_id"] = "different-validation-config"
                text["input_provenance"] = c_input_provenance(ImageEvidence.from_dict(image))
            write_jsonl(paths["vB"], images); write_jsonl(paths["vC"], texts)
            self.assertEqual(main(self.command(paths, output)), 2)
            self.assertFalse(output.exists())

    def test_jsonl_and_pipeline_report_keep_v2_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp); paths = self.prepare(folder)
            image = ImageEvidence.from_dict(load_jsonl(paths["tB"])[0])
            pipeline = DetectionPipeline(JsonlImageProvider(paths["tB"]), JsonlTextProvider(paths["tC"]),
                                         FusionEngine(FusionBundle.load(BASELINE)))
            report = pipeline.detect(DetectionRequest(image.sample_id, "synthetic-"+image.sample_id), "full_v2")
            self.assertIsNone(report.fusion.prediction)
            self.assertEqual(report.as_prediction_record()["B_provenance"]["config_id"], image.config_id)
            self.assertFalse(pipeline.status()["D"]["v2_model_ready"])
            self.assertEqual(pipeline.status()["D"]["preferred_mode"], "full_v2")

    def test_prepare_c_bindings_without_c_scores_or_training(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(tmp); evidence = folder / "B"; evidence.mkdir()
            manifest = folder / "A.jsonl"; output = folder / "bindings"
            source = []
            for split in ("base_train", "fusion_train", "validation", "test"):
                sid = split+"-fixture"
                source.append(dict(sample_id=sid, image_path=None, user_text=sid, split=split, source="synthetic",
                                   image_group_id=sid, request_group_id=sid))
            write_jsonl(manifest, source)
            digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
            for row in source:
                record = b_record(row["sample_id"], row["user_text"])
                record["input_manifest_sha256"] = digest
                write_jsonl(evidence / ("image_evidence."+row["split"]+".jsonl"), [record])
            checksum = "".join(hashlib.sha256(p.read_bytes()).hexdigest()+"  "+p.name+"\n" for p in evidence.iterdir())
            (evidence / "SHA256SUMS").write_text(checksum, encoding="utf-8")
            args = ["prepare-c-v2", "--manifest", str(manifest), "--evidence-dir", str(evidence), "--output-dir", str(output)]
            self.assertEqual(main(args), 0)
            report = json.loads((output / "MANIFEST.json").read_text(encoding="utf-8"))
            self.assertEqual(report["sample_count"], 4)
            binding = load_jsonl(output / "C_source_bindings.fusion_train.jsonl")[0]
            self.assertEqual(binding["input_provenance"]["binding_schema"], "D-C-B-v2-binding-1")
            self.assertNotIn("user_text_score", binding)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(args), 2)


if __name__ == "__main__":
    unittest.main()

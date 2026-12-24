"""D v2 preflight and independent training stage. Importing never starts training."""
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

from .contracts import DetectionRequest, ImageEvidence, TextEvidence
from .fusion import FusionBundle, MODE_FEATURES, TuningExample, build_feature_vector
from .handoff import validate_manifest_records
from .io import load_jsonl, write_json
from .learned_fusion import ALGORITHM, train_logistic, select_threshold
from .providers import JsonlImageProvider, JsonlTextProvider
from .training_io import file_digest, normalized_split, validate_training_manifests
from .v2_contract import SCHEMA, canonical_digest, check_c_alignment
from .v2_features import FEATURE_SCHEMA, V2_MODES, v2_usable


def request_from_row(row, manifest):
    image = row.get("image_path")
    if image:
        image = Path(image)
        if not image.is_absolute():
            image = Path(manifest).resolve().parent / image
        image = str(image.resolve())
    return DetectionRequest(row["sample_id"], row["user_text"], image)


def _verify_b_source(image, request):
    if image.schema_version != SCHEMA:
        raise ValueError("新版训练必须使用完整 B v2 证据，不能使用 compat 或旧 B")
    expected = hashlib.sha256(request.user_text.encode("utf-8")).hexdigest()
    if image.request_sha256 != expected:
        raise ValueError(f"{request.sample_id}: B 请求摘要不匹配")


def _check_output(output, inputs):
    target = Path(output).resolve()
    if target.exists() or target in {Path(p).resolve() for p in inputs}:
        raise ValueError("输出必须是新文件，不得覆盖模型、清单、证据或既有结果")


def inspect_b(manifest, evidence_dir):
    """No labels/C/model needed; all samples, failures and coverage stay visible."""
    manifest = Path(manifest).resolve()
    directory = Path(evidence_dir).resolve()
    rows = load_jsonl(manifest, unique_key="sample_id")
    validate_manifest_records(rows)
    checksum = directory / "SHA256SUMS"
    if not checksum.is_file():
        raise FileNotFoundError("B 正式交付缺少 SHA256SUMS")
    checked = 0
    for line in checksum.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        digest, name = line.split("  ", 1)
        path = (directory / name).resolve()
        if not path.is_relative_to(directory) or not path.is_file() or file_digest(path) != digest:
            raise ValueError(f"B 文件校验失败：{name}；请检查是否被 CRLF 转换，不要修改原校验表")
        checked += 1
    manifest_sha = file_digest(manifest)
    result = {"status": "B_ready_waiting_for_C", "formal_model_trained": False,
              "feature_schema": FEATURE_SCHEMA, "manifest_sha256": manifest_sha,
              "checksum_files": checked, "sample_count": len(rows), "splits": {}}
    for split in ("base_train", "fusion_train", "validation", "test"):
        selected = [r for r in rows if normalized_split(r["split"]) == split]
        path = directory / f"image_evidence.{split}.jsonl"
        records = load_jsonl(path, unique_key="sample_id")
        if {r["sample_id"] for r in selected} != {r["sample_id"] for r in records}:
            raise ValueError(f"{split}: B 与 A 编号集合不同")
        provider = JsonlImageProvider(path)
        ocr, joint, branches, coverage = Counter(), Counter(), Counter(), Counter()
        budget = truncated = non_success = local_images = 0
        configs, versions, revisions = set(), set(), set()
        for row in selected:
            request = request_from_row(row, manifest)
            image = provider.analyze(request)
            _verify_b_source(image, request)
            if image.input_manifest_sha256 != manifest_sha:
                raise ValueError(f"{request.sample_id}: 输入清单摘要不匹配，请使用 B 原始清单")
            features = build_feature_vector(request, image, TextEvidence.unavailable(request.sample_id, "C 尚未交付"))
            coverage.update(k for k in MODE_FEATURES["full_v2"] if features[k] is not None)
            ocr[image.ocr_status] += 1
            joint[image.joint_risk_label] += 1
            branches.update(name+":"+state["status"] for name, state in image.branch_states.items())
            non_success += any(state["status"] != "success" for state in image.branch_states.values())
            budget += image.budget_exceeded
            truncated += image.truncated
            local_images += bool(request.image_path and Path(request.image_path).is_file())
            configs.add(image.config_id)
            versions.add(image.module_version)
            revisions.add(canonical_digest(image.model_revision))
        result["splits"][split] = {"records": len(selected), "ocr_status": dict(ocr),
            "joint_risk_label": dict(joint), "branch_states": dict(branches),
            "non_success_records": non_success, "budget_exceeded": budget, "truncated": truncated,
            "feature_nonmissing_counts": {k: coverage[k] for k in MODE_FEATURES["full_v2"]},
            "B_config_ids": sorted(configs), "B_versions": sorted(versions),
            "B_revision_digests": sorted(revisions), "local_image_digests_verified": local_images}
    return result


def _load_split(manifest, records, image_path, text_path):
    images, texts = JsonlImageProvider(image_path), JsonlTextProvider(text_path)
    expected = {r["sample_id"] for r in records}
    for path in (image_path, text_path):
        if {r["sample_id"] for r in load_jsonl(path, unique_key="sample_id")} != expected:
            raise ValueError(f"{path}: 必须完整保留该划分所有样本，包括失败和弃权记录")
    examples, version_sets = [], {"B": set(), "C": set()}
    configs, revisions, c_configs = set(), {}, set()
    for row in records:
        request = request_from_row(row, manifest)
        image = images.analyze(request)
        text = texts.analyze(request, image)
        _verify_b_source(image, request)
        if image.sample_id != text.sample_id:
            raise ValueError("B/C 编号不一致")
        version_sets["B"].add(image.module_version)
        configs.add(image.config_id)
        revisions[canonical_digest(image.model_revision)] = image.model_revision
        if text.available:
            problems = check_c_alignment(image, text)
            if problems:
                raise ValueError(f"{request.sample_id}: 请 C 基于新 B 重跑；" + "; ".join(problems))
            if not text.config_id or text.module_version in {"unknown", "unavailable"}:
                raise ValueError("C 必须提供固定的 module_version 和 config_id")
            version_sets["C"].add(text.module_version)
            c_configs.add(text.config_id)
        features = build_feature_vector(request, image, text)
        examples.append(TuningExample(row["sample_id"], row["label"], features))
    return examples, {"module_versions": {k: sorted(v) for k, v in version_sets.items()},
        "B_config_ids": sorted(configs), "B_model_revisions": [revisions[k] for k in sorted(revisions)],
        "C_config_ids": sorted(c_configs)}


def train_v2_bundle(training, validation, baseline, *, provenance, v2_provenance,
                    modes=("full_v2", "joint_guard"), epochs=600, learning_rate=.2, l2=.01):
    """Handwritten logistic fitting; nondecidable rows stay in coverage denominators."""
    if set(e.sample_id for e in training) & set(e.sample_id for e in validation):
        raise ValueError("训练/验证编号重复")
    if (v2_provenance.get("feature_schema") != FEATURE_SCHEMA
        or v2_provenance.get("training_split") != "fusion_train"
        or v2_provenance.get("selection_split") != "validation"
        or v2_provenance.get("prediction_target") != "overall_risk"):
        raise ValueError("缺少正确的 v2 训练来源")
    if not modes or len(set(modes)) != len(modes) or set(modes) - set(V2_MODES):
        raise ValueError("未知、重复或空的 v2 模式")
    models, coverage = {}, {}
    for mode in modes:
        selected = [[e for e in rows if v2_usable(mode, e.features)] for rows in (training, validation)]
        if any({e.label for e in rows} != {0, 1} for rows in selected):
            raise ValueError(f"{mode}: 可用证据样本不足以训练/验证正常与风险两类；不生成模型")
        model = train_logistic(selected[0], MODE_FEATURES[mode], epochs=epochs, learning_rate=learning_rate, l2=l2)
        model.threshold = select_threshold(model, selected[1])
        models[mode] = asdict(model)
        coverage[mode] = {}
        for name, all_rows, usable_rows in zip(("fusion_train", "validation"), (training, validation), selected):
            used = {e.sample_id for e in usable_rows}
            coverage[mode][name] = {"denominator": len(all_rows), "fit_or_selection_count": len(usable_rows),
                "abstained_ids": [e.sample_id for e in all_rows if e.sample_id not in used]}
    payload = {"algorithm": ALGORITHM, "schema_version": 1, "models": models,
        "baseline": baseline.as_dict(), "provenance": provenance, "v2_provenance": v2_provenance,
        "training_options": {"epochs": epochs, "learning_rate": learning_rate, "l2": l2},
        "coverage": coverage, "course_mapping": "pending_verification"}
    payload["config_id"] = "logistic-v2-" + canonical_digest(payload)[:16]
    # Validate persisted model and version guards before returning a usable file.
    from .learned_fusion import LearnedFusionEngine
    LearnedFusionEngine(payload)
    return payload


def _train(args):
    train_rows, validation_rows = validate_training_manifests(args.train_manifest, args.validation_manifest)
    inputs = [args.train_manifest, args.validation_manifest, args.image_evidence, args.text_evidence,
              args.validation_image_evidence, args.validation_text_evidence, args.baseline_config]
    _check_output(args.output, inputs)
    training, train_meta = _load_split(args.train_manifest, train_rows, args.image_evidence, args.text_evidence)
    validation, val_meta = _load_split(args.validation_manifest, validation_rows,
                                     args.validation_image_evidence, args.validation_text_evidence)
    if train_meta != val_meta or any(len(v) != 1 for v in train_meta["module_versions"].values()):
        raise ValueError("训练/验证的 B/C 版本、模型或配置不一致，先冻结上游版本")
    if len(train_meta["B_config_ids"]) != 1 or len(train_meta["C_config_ids"]) != 1:
        raise ValueError("训练/验证必须使用单一 B 和 C 配置")
    provenance = {"train_split": "fusion_train", "threshold_split": "validation", "test_set_used": False,
        "train_count": len(train_rows), "validation_count": len(validation_rows),
        "data_kind": args.data_kind, "module_versions": train_meta["module_versions"],
        "input_sha256": {f"{i}:{Path(p).name}": file_digest(p) for i, p in enumerate(inputs)}}
    spec = {k: v for k, v in train_meta.items() if k != "module_versions"}
    spec.update(feature_schema=FEATURE_SCHEMA, training_split="fusion_train", selection_split="validation",
                prediction_target="overall_risk", c_input_binding="canonical-parsed-B-record-sha256")
    if args.check_only:
        print(json.dumps({"status": "inputs_ready", "model_trained": False, "provenance": provenance}, ensure_ascii=False))
        return 0
    payload = train_v2_bundle(training, validation, FusionBundle.load(args.baseline_config),
        provenance=provenance, v2_provenance=spec, modes=tuple(args.modes),
        epochs=args.epochs, learning_rate=args.learning_rate, l2=args.l2)
    write_json(args.output, payload)
    print(f"已生成 {args.data_kind} v2 配置：{args.output}；测试集未参与训练或选阈值")
    return 0


def _inspect(args):
    if args.output:
        _check_output(args.output, [args.manifest, *Path(args.evidence_dir).glob("*")])
    result = inspect_b(args.manifest, args.evidence_dir)
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _prepare_c(args):
    target = Path(args.output_dir).resolve()
    if target.exists():
        raise ValueError("C 来源绑定输出目录必须是新目录，禁止覆盖既有交付")
    report = inspect_b(args.manifest, args.evidence_dir)
    manifest_rows = load_jsonl(args.manifest, unique_key="sample_id")
    from .v2_contract import c_input_provenance
    from .io import write_jsonl
    target.mkdir(parents=True)
    files = {}
    for split in ("base_train", "fusion_train", "validation", "test"):
        path = Path(args.evidence_dir) / f"image_evidence.{split}.jsonl"
        provider = JsonlImageProvider(path)
        source_digest = file_digest(path)
        bindings = []
        for row in manifest_rows:
            if normalized_split(row["split"]) == split:
                image = provider.analyze(request_from_row(row, args.manifest))
                bindings.append({"sample_id": row["sample_id"], "input_provenance": c_input_provenance(image),
                                 "B_evidence_sha256": source_digest})
        name = f"C_source_bindings.{split}.jsonl"
        write_jsonl(target / name, bindings)
        files[name] = {"records": len(bindings), "sha256": file_digest(target / name)}
    write_json(target / "MANIFEST.json", {"status": "bindings_only_C_scores_not_generated",
        "B_manifest_sha256": report["manifest_sha256"], "feature_schema": FEATURE_SCHEMA,
        "sample_count": report["sample_count"], "files": files})
    print(json.dumps({"status": "C_bindings_ready", "sample_count": report["sample_count"],
                      "output_dir": str(target), "C_scores_generated": False}, ensure_ascii=False))
    return 0


def add_v2_commands(subparsers):
    check = subparsers.add_parser("inspect-b-v2", help="只读校验 B v2 全量交付和特征覆盖；不训练")
    check.add_argument("--manifest", required=True)
    check.add_argument("--evidence-dir", required=True)
    check.add_argument("--output")
    check.set_defaults(handler=_inspect)
    binding = subparsers.add_parser("prepare-c-v2", help="生成供 C 原样附回的 B 输入来源绑定；不运行 C")
    binding.add_argument("--manifest", required=True)
    binding.add_argument("--evidence-dir", required=True)
    binding.add_argument("--output-dir", required=True)
    binding.set_defaults(handler=_prepare_c)
    train = subparsers.add_parser("train-fusion-v2", help="新 B/C 对齐后单独训练 v2；不接收 test")
    for key in ("train-manifest", "validation-manifest", "image-evidence", "text-evidence",
                "validation-image-evidence", "validation-text-evidence", "baseline-config", "output"):
        train.add_argument("--"+key, required=True)
    train.add_argument("--modes", nargs="+", choices=V2_MODES, default=list(V2_MODES))
    train.add_argument("--epochs", type=int, default=600)
    train.add_argument("--learning-rate", type=float, default=.2)
    train.add_argument("--l2", type=float, default=.01)
    train.add_argument("--data-kind", choices=("real", "synthetic"), default="real")
    train.add_argument("--check-only", action="store_true")
    train.set_defaults(handler=_train)

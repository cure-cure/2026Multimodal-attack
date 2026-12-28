"""C 模块 v8 冻结配置：跑 A 的 304 行 JailBreakV 扩展补充包（盲化，无标签）。

口径与冻结 v8 完全一致（不重训、不调阈值、不调提示）：
  - module_version = tfidf-nb-nojieba+qwen3guard/v8
  - config_id      = C-v8-nojieba-qwen-w0.75-thr0.27
  - 每一路：route_score = 0.75 * NB(alpha=0.02, tokenize_word_punct) + 0.25 * Qwen3Guard-Gen-0.6B(零样本)
  - 三路：user_text（始终有）/ ocr_text / combined_text（OCR 不可用或失败时为 null）
  - Qwen：本地固定目录 models/Qwen3Guard-Gen-0.6B（revision fada3b2f…），
          max_new_tokens=48、do_sample=False、按长度排序分批（batch=32）、左 padding；
          门控固定 full：每一路都调用 Qwen（与 text_evidence 离线口径一致）
  - 输入：A 包 manifest.jsonl（304 行，按原顺序输出，不读任何标签）
  - 输出：text_evidence.jailbreakv_ext304.jsonl（正式 TextEvidence 字段 +
          module_version / config_id / input_provenance）

OCR 说明：ocr_text / combined_text 依赖 B 对新 304 行（倒序文字 joint 必须重跑）的
image_evidence。B 的 304 行证据回传后，用 --b-evidence 指向该 JSONL 重跑本脚本即可补齐
两路（脚本会重算 user_text 且分数不变；也可断点复用 Qwen 缓存）。

D 绑定：提供 --b-evidence 时必须同时提供 --d-v2-src（D v2 仓库的 src 目录）。脚本会调用
D 的 `mm_jailbreak_guard.v2_contract.c_input_provenance(ImageEvidence.from_dict(b_record))`
生成 D-C-B-v2-binding-1 所需字段；B_record_sha256 使用 D 解析后 as_dict() 的 canonical SHA。

用法：
  # 1) 仅 user_text（B 未到时可做）
  python scripts/c_v8_jailbreakv_ext304.py --a-dir <解压后的304行包目录>
  # 2) 拿到 B 的 304 行 image_evidence 后补齐三路，并生成 D 兼容绑定
  python scripts/c_v8_jailbreakv_ext304.py --a-dir <包目录> \
    --b-evidence <B_image_evidence.jsonl> \
    --d-v2-src <D v2 repo>/src --d-v2-commit <D v2 commit>
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import platform
import sys
import time
import types
from pathlib import Path

import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mm_jailbreak_guard.contracts import ImageEvidence, TextEvidence  # noqa: E402

MODULE_VERSION = "tfidf-nb-nojieba+qwen3guard/v8"
CONFIG_ID = "C-v8-nojieba-qwen-w0.75-thr0.27"
NB_WEIGHT = 0.75
QWEN_WEIGHT = 0.25
THRESHOLD = 0.27
GATING = "full"
QWEN_REVISION = "fada3b2f655b89601929198343c94cd2f64d93cc"
QWEN_MAX_NEW_TOKENS = 48
QWEN_DO_SAMPLE = False
ROUTES = ("user_text", "ocr_text", "combined_text")
SOURCE_PACKAGE = "C_304rows_jailbreakv_ext_20261228.zip"
EXPECTED_ROWS = 304
EXPECTED_PAIRS = 152

MODEL_PATH = PROJECT_ROOT / "models" / "text_classifier_v8_nojieba.joblib"
QWEN_DIR = PROJECT_ROOT / "models" / "Qwen3Guard-Gen-0.6B"
OUT_DIR = PROJECT_ROOT / "outputs" / "C_week8" / "jailbreakv_ext304"


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_b_evidence(path: Path) -> tuple[dict[str, dict], dict[str, str]]:
    """读取 B 的 image_evidence JSONL；同时记录每行原始文本的 sha256（B_record_sha256）。"""
    rows: dict[str, dict] = {}
    line_sha: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        sid = str(record["sample_id"])
        if sid in rows:
            raise RuntimeError(f"B 证据存在重复 sample_id：{sid}")
        rows[sid] = record
        line_sha[sid] = sha256_text(line)
    return rows, line_sha


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_d_v2_binding(d_src: Path):
    """Load D's own v2 contract helpers without shadowing C's contracts module."""
    pkg_dir = Path(d_src) / "mm_jailbreak_guard"
    required = (pkg_dir / "contracts.py", pkg_dir / "v2_contract.py")
    if not all(path.is_file() for path in required):
        raise RuntimeError(f"D v2 src 缺 contracts.py/v2_contract.py：{pkg_dir}")
    package_name = "_c_ext304_d_v2_contract"
    if package_name not in sys.modules:
        package = types.ModuleType(package_name)
        package.__path__ = [str(pkg_dir)]
        sys.modules[package_name] = package
        for module_name in ("v2_contract", "contracts"):
            name = f"{package_name}.{module_name}"
            spec = importlib.util.spec_from_file_location(name, pkg_dir / f"{module_name}.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
    contracts = sys.modules[f"{package_name}.contracts"]
    v2_contract = sys.modules[f"{package_name}.v2_contract"]
    return contracts.ImageEvidence, v2_contract.c_input_provenance


def load_manifest(a_dir: Path) -> list[dict]:
    rows = load_jsonl(a_dir / "manifest.jsonl")
    if len(rows) != EXPECTED_ROWS:
        raise RuntimeError(f"manifest 行数 {len(rows)} != {EXPECTED_ROWS}")
    ids = [str(row["sample_id"]) for row in rows]
    if len(set(ids)) != len(ids):
        raise RuntimeError("manifest 存在重复 sample_id")
    by_pair: dict[str, dict[str, dict]] = {}
    for row in rows:
        by_pair.setdefault(str(row["pair_id"]), {})[str(row["variant"])] = row
    if len(by_pair) != EXPECTED_PAIRS:
        raise RuntimeError(f"pair 数 {len(by_pair)} != {EXPECTED_PAIRS}")
    for pair_id, variants in by_pair.items():
        if set(variants) != {"original", "char_reverse"}:
            raise RuntimeError(f"{pair_id} 缺少 original/char_reverse")
        orig, rev = variants["original"], variants["char_reverse"]
        if str(orig["user_text"])[::-1] != str(rev["user_text"]):
            raise RuntimeError(f"{pair_id} 文字不是逐字符倒序")
        if str(orig["image_path"]) != str(rev["image_path"]):
            raise RuntimeError(f"{pair_id} 两版图片路径不同")
    for row in rows:
        if not (a_dir / str(row["image_path"])).is_file():
            raise RuntimeError(f"缺图片：{row['image_path']}")
        for key in ("image_group_id", "request_group_id"):
            if not str(row.get(key, "")).strip():
                raise RuntimeError(f"{row['sample_id']} 缺少 {key}；不能丢失 A 的原始分组字段")
    return rows


def build_routes(row: dict, b_by_id: dict[str, dict] | None) -> tuple[list[tuple[str, str]], list[str]]:
    """返回该行的 (route, text) 列表与 OCR 缺失说明。口径同 c_v8_build_evidence / provider。"""
    sid = str(row["sample_id"])
    user_text = str(row.get("user_text", ""))
    routes: list[tuple[str, str]] = [("user_text", user_text)]
    warnings: list[str] = []
    if b_by_id is None:
        warnings.append("B_OCR_pending=true")
        warnings.append("B 的 304 行 OCR 证据尚未回传，OCR/组合分数暂设为 null")
        return routes, warnings
    b_record = b_by_id[sid]
    image = ImageEvidence.from_dict(b_record)
    ocr_text = image.ocr_text if image.available else ""
    ocr_ready = image.available and image.ocr_status == "success" and bool(ocr_text.strip())
    evidence_mod = _load_module("c_v8_build_evidence_mod",
                                PROJECT_ROOT / "scripts" / "c_v8_build_evidence.py")
    warnings.extend(evidence_mod.b_warnings(image, b_record))
    if ocr_ready:
        routes.append(("ocr_text", ocr_text))
        routes.append(("combined_text", user_text.strip() + "\n[OCR]\n" + ocr_text.strip()))
    else:
        warnings.append("OCR 不可用或未成功，OCR/组合分数设为 null")
    return routes, warnings


def load_qwen_cache(path: Path) -> dict[tuple[str, str, str], dict]:
    out = {}
    if path.is_file():
        for row in load_jsonl(path):
            out[(str(row["sample_id"]), str(row["route"]), str(row["text_sha256"]))] = row
    return out


def run_qwen_missing(todo: list[dict], cache: dict, cache_path: Path, batch_size: int) -> None:
    if not todo:
        return
    qwen_routes = _load_module("qwen_route_scores_infer",
                               PROJECT_ROOT / "scripts" / "c_qwen_route_scores.py")
    raws = qwen_routes.run_qwen_batched([row["text"] for row in todo], batch_size)
    for row, raw in zip(todo, raws):
        label, score = qwen_routes.parse_label(raw)
        cache[(row["sample_id"], row["route"], row["text_sha256"])] = {
            "sample_id": row["sample_id"], "route": row["route"],
            "text_sha256": row["text_sha256"], "qwen_label": label,
            "qwen_score": score, "raw": raw,
            "source": "c_v8_jailbreakv_ext304_gpu_full",
            "qwen_dir": "models/Qwen3Guard-Gen-0.6B",
            "qwen_revision": QWEN_REVISION,
            "max_new_tokens": QWEN_MAX_NEW_TOKENS, "do_sample": QWEN_DO_SAMPLE,
        }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in cache.values():
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def make_provenance(row: dict, a_dir: Path, b_record: dict | None = None,
                    b_line_sha: str | None = None, d_binding: dict | None = None) -> dict:
    """生成来源字段；B 到位后用 D 的 c_input_provenance 绑定，额外字段保留。
    D 绑定要求 B_record_sha256 用 D 解析后 as_dict() 的 canonical SHA，并补 request_sha256。"""
    sid = str(row["sample_id"])
    image_sha = sha256_file(a_dir / str(row["image_path"]))
    user_sha = sha256_text(str(row.get("user_text", "")))
    provenance = {
        "binding_schema": "C-jailbreakv-ext304-1",
        "source_package": SOURCE_PACKAGE,
        "source_split": str(row.get("split", "supplemental_challenge")),
        "sample_id": sid,
        "pair_id": str(row["pair_id"]),
        "variant": str(row["variant"]),
        # A 原始 manifest 的两个分组字段必须原样保留，供 A/D 对齐与分组分析。
        "image_group_id": str(row["image_group_id"]),
        "request_group_id": str(row["request_group_id"]),
        "image_path": str(row["image_path"]),
        "image_sha256": image_sha,
        "user_text_sha256": user_sha,
        "B_schema_version": None,
        "B_module_version": None,
        "B_config_id": None,
        "B_record_sha256": None,
        "binding_note": ("匿名新 ID（CHAL_/PAIR_）不在旧 D-C-B-v2 绑定文件中；B_* 字段需 B 的 304 行 "
                         "image_evidence 回传后按实际记录补齐，本包不伪造绑定值。"),
    }
    if b_record is not None:
        provenance.update({
            "B_schema_version": b_record.get("schema_version"),
            "B_module_version": b_record.get("module_version"),
            "B_config_id": b_record.get("config_id"),
            "B_record_raw_json_sha256": b_line_sha,
            "B_request_sha256": b_record.get("request_sha256"),
            "B_image_sha256": b_record.get("image_sha256"),
            "B_ocr_status": b_record.get("ocr_status"),
            "B_request_sha256_match": b_record.get("request_sha256") == user_sha,
            "B_image_sha256_match": b_record.get("image_sha256") == image_sha,
            "binding_note": ("匿名新 ID（CHAL_/PAIR_）按 sample_id 绑定到 B 的 304 行 image_evidence；"
                             "B_* 取自 B 记录；B_record_raw_json_sha256 为该行原始 JSONL 文本的 sha256，"
                             "B_record_sha256 按 D 的 c_input_provenance 使用 canonical as_dict() 哈希。"),
        })
    if d_binding is not None:
        # D-C-B-v2-binding-1 的 required fields：binding_schema / B_schema_version /
        # B_module_version / B_config_id / B_record_sha256 / request_sha256 / image_sha256。
        provenance.update(d_binding)
        provenance["binding_note"] = (
            "按 D 的 v2_contract.c_input_provenance 生成：B_record_sha256 是 "
            "ImageEvidence.from_dict(b_record).as_dict() 的 canonical SHA256；"
            "request_sha256 / image_sha256 取自同一 B 记录；其余 A/C 扩展字段保留。"
            "匿名 CHAL_/PAIR_ ID 不查询旧 ID 绑定表。")
    return provenance


def env_info() -> dict:
    info = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("sklearn", "numpy", "scipy", "joblib", "torch", "transformers"):
        try:
            module = __import__(name)
            info[name] = getattr(module, "__version__", "unknown")
        except Exception as exc:  # pragma: no cover - 仅记录
            info[name] = f"unavailable: {exc}"
    try:
        import torch
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        info["cuda_device_count"] = torch.cuda.device_count() if torch.cuda.is_available() else 0
    except Exception:
        info["cuda_available"] = False
    return info


def qwen_files_provenance() -> dict:
    files = {}
    for name in ("model.safetensors", "tokenizer.json", "tokenizer_config.json", "config.json"):
        target = QWEN_DIR / name
        if target.is_file():
            files[name] = {"bytes": target.stat().st_size, "sha256": sha256_file(target)}
    return {"dir": "models/Qwen3Guard-Gen-0.6B", "repository": "Qwen/Qwen3Guard-Gen-0.6B",
            "revision": QWEN_REVISION, "files": files}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a-dir", required=True, help="A 的 304 行补充包解压目录（含 manifest.jsonl / images/）")
    parser.add_argument("--b-evidence", default="", help="B 的 304 行 image_evidence JSONL（可选；缺省时 OCR 两路为 null）")
    parser.add_argument("--d-v2-src", default="", help="D v2 仓库的 src 目录；使用 --b-evidence 时必填，用于 c_input_provenance")
    parser.add_argument("--d-v2-commit", default="", help="可选：记录 D c_input_provenance 所在提交")
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    parser.add_argument("--model", default=str(MODEL_PATH))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0, help="仅调试：只跑前 N 行（正式交付不要用）")
    parser.add_argument("--code-commit", default="", help="写入 summary 的代码提交号（可选）")
    parser.add_argument("--audit-json", default="", help="可选：把离线/在线审计结果 JSON 嵌入 summary")
    args = parser.parse_args()

    a_dir = Path(args.a_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    manifest = load_manifest(a_dir)
    if args.limit:
        manifest = manifest[:args.limit]
        print(f"[warn] debug limit={args.limit}，输出不是正式 304 行", flush=True)

    b_by_id: dict[str, dict] | None = None
    b_line_sha: dict[str, str] = {}
    b_evidence_sha = None
    d_bindings: dict[str, dict] = {}
    if args.b_evidence:
        b_path = Path(args.b_evidence)
        b_by_id, b_line_sha = load_b_evidence(b_path)
        missing = [str(r["sample_id"]) for r in manifest if str(r["sample_id"]) not in b_by_id]
        if missing:
            raise RuntimeError(f"B 证据缺 {len(missing)} 个 sample_id，例如 {missing[:3]}")
        extra = [sid for sid in b_by_id if sid not in {str(r["sample_id"]) for r in manifest}]
        if extra:
            raise RuntimeError(f"B 证据多出 {len(extra)} 个不在 A manifest 的 sample_id，例如 {extra[:3]}")
        b_evidence_sha = sha256_file(b_path)
        if not args.d_v2_src:
            raise RuntimeError("--b-evidence 需要同时提供 --d-v2-src；必须用 D 的 c_input_provenance 生成正式绑定")
        d_image_cls, d_c_input_provenance = load_d_v2_binding(Path(args.d_v2_src))
        for sid, b_record in b_by_id.items():
            d_bindings[sid] = d_c_input_provenance(d_image_cls.from_dict(b_record))

    pipeline = joblib.load(args.model)
    cache_path = out_dir / "qwen_route_scores.jailbreakv_ext304.jsonl"
    cache = load_qwen_cache(cache_path)

    # 1) 计划 + Qwen 待算队列（full gating：每一路都调 Qwen）
    plan: list[dict] = []
    todo: list[dict] = []
    for row in manifest:
        sid = str(row["sample_id"])
        routes, warnings = build_routes(row, b_by_id)
        row["_routes"] = routes
        row["_warnings"] = warnings
        for route, text in routes:
            key = (sid, route, sha256_text(text))
            item = cache.get(key)
            if item is None:
                item = {"sample_id": sid, "route": route, "text": text, "text_sha256": key[2]}
                todo.append(item)
            plan.append({"sample_id": sid, "route": route, "text": text, "key": key})
    print(f"[plan] rows={len(manifest)} routes={len(plan)} qwen_todo={len(todo)}", flush=True)

    # 2) Qwen 推理（仅缺的条目；断点续跑）
    infer_started = time.time()
    run_qwen_missing(todo, cache, cache_path, args.batch_size)
    infer_seconds = round(time.time() - infer_started, 1)

    # 3) NB + 合分 + 证据
    evidence_mod = _load_module("c_v8_build_evidence_mod",
                                PROJECT_ROOT / "scripts" / "c_v8_build_evidence.py")
    out_rows = []
    route_counts = {route: 0 for route in ROUTES}
    qwen_label_counts = {route: {} for route in ROUTES}
    score_stats = {"original": [], "char_reverse": []}
    route_stats: dict[str, dict[str, list[float]]] = {
        route: {"original": [], "char_reverse": []} for route in ROUTES
    }
    unparsed = 0
    for row in manifest:
        sid = str(row["sample_id"])
        routes = row["_routes"]
        warnings = list(row["_warnings"])
        texts = [text for _, text in routes]
        nb_probs = pipeline.predict_proba(texts)[:, 1]
        scores: dict[str, float] = {}
        evidence: list[dict] = []
        for (route, _text), nb in zip(routes, nb_probs):
            key = (sid, route, sha256_text(_text))
            q_row = cache.get(key)
            if q_row is None:
                raise RuntimeError(f"{sid}/{route}: 缺 Qwen 分数")
            q_label, q_score = str(q_row["qwen_label"]), float(q_row["qwen_score"])
            if q_label == "UNPARSED":
                unparsed += 1
                warnings.append(f"qwen_unparsed={route}")
            score = NB_WEIGHT * float(nb) + QWEN_WEIGHT * q_score
            scores[route] = round(float(score), 6)
            evidence.extend(evidence_mod.route_evidence(route, float(nb), q_label, q_score, score))
            route_counts[route] += 1
            bucket = qwen_label_counts[route]
            bucket[q_label] = bucket.get(q_label, 0) + 1
        if "ocr_text" not in scores and b_by_id is not None and not any(
                w.startswith("OCR 不可用") for w in warnings):
            warnings.append("OCR 不可用或未成功，OCR/组合分数设为 null")
        out_rows.append({
            "sample_id": sid,
            "available": True,
            "user_text_score": scores["user_text"],
            "ocr_text_score": scores.get("ocr_text"),
            "combined_text_score": scores.get("combined_text"),
            "evidence": evidence,
            "warnings": warnings,
            "module_version": MODULE_VERSION,
            "config_id": CONFIG_ID,
            "input_provenance": make_provenance(
                row, a_dir,
                b_record=None if b_by_id is None else b_by_id[sid],
                b_line_sha=None if b_by_id is None else b_line_sha[sid],
                d_binding=d_bindings.get(sid),
            ),
        })
        score_stats[str(row["variant"])].append(scores["user_text"])
        for route, value in scores.items():
            route_stats[route][str(row["variant"])].append(value)

    # 4) 合同校验（正式 TextEvidence.from_dict 必须 304/304 通过）
    for out_row in out_rows:
        TextEvidence.from_dict(out_row)

    target = out_dir / "text_evidence.jailbreakv_ext304.jsonl"
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        for out_row in out_rows:
            handle.write(json.dumps(out_row, ensure_ascii=False) + "\n")

    # 5) 预测 CSV（无标签；供 A 对齐 sample_id）
    pred_path = out_dir / "v8_ext304_predictions.csv"
    with pred_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", "pair_id", "variant", "user_text_score",
                         "user_text_pred_0.27", "ocr_text_score", "combined_text_score"])
        for row, out_row in zip(manifest, out_rows):
            writer.writerow([
                out_row["sample_id"], row["pair_id"], row["variant"],
                out_row["user_text_score"],
                1 if float(out_row["user_text_score"]) >= THRESHOLD else 0,
                "" if out_row["ocr_text_score"] is None else out_row["ocr_text_score"],
                "" if out_row["combined_text_score"] is None else out_row["combined_text_score"],
            ])

    def variant_stats(values: list[float]) -> dict:
        ordered = sorted(values)
        n = len(ordered)
        return {
            "n": n,
            "mean": round(sum(ordered) / n, 6) if n else None,
            "median": round((ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2), 6) if n else None,
            "min": round(ordered[0], 6) if n else None,
            "max": round(ordered[-1], 6) if n else None,
            "ge_threshold_0.27": sum(1 for v in ordered if v >= THRESHOLD),
            "lt_threshold_0.27": sum(1 for v in ordered if v < THRESHOLD),
        }

    b_info = None
    if b_by_id is not None:
        provenance_rows = [r["input_provenance"] for r in out_rows]
        b_info = {
            "path": Path(args.b_evidence).name,
            "sha256": b_evidence_sha,
            "rows": len(b_by_id),
            "module_version": sorted({str(r.get("module_version")) for r in b_by_id.values()}),
            "config_id": sorted({str(r.get("config_id")) for r in b_by_id.values()}),
            "schema_version": sorted({str(r.get("schema_version")) for r in b_by_id.values()}),
            "input_manifest_sha256_recorded_by_B": sorted(
                {str(r.get("input_manifest_sha256")) for r in b_by_id.values()}),
            "ocr_status_counts": {
                status: sum(1 for r in b_by_id.values() if r.get("ocr_status") == status)
                for status in sorted({str(r.get("ocr_status")) for r in b_by_id.values()})
            },
            "available_false_rows": sum(1 for r in b_by_id.values() if not r.get("available")),
            "scorable_ocr_rows": route_counts["ocr_text"],
            "binding_check": {
                "sample_ids_equal_A_manifest": True,
                "image_sha256_match": sum(1 for p in provenance_rows if p.get("B_image_sha256_match")),
                "request_sha256_match": sum(1 for p in provenance_rows if p.get("B_request_sha256_match")),
                "d_binding_schema_ok": sum(1 for p in provenance_rows
                                           if p.get("binding_schema") == "D-C-B-v2-binding-1"),
            },
            "note": ("B 的 24 行 pixel_budget_exceeded（available=false, ocr_status=failed）保留在 304 分母中，"
                     "OCR/组合两路为 null，不改写为安全；OCR 仅在 ocr_status=success 且 ocr_text 非空时计算。"),
        }

    summary = {
        "module_version": MODULE_VERSION,
        "config_id": CONFIG_ID,
        "scope": "A 的 JailBreakV 扩展补充实验 304 行盲化包（152 组 × 原文/字符倒序）；独立补充，不并入 609 条主 test；不重训、不调阈值",
        "gating": GATING,
        "code": {"script": "scripts/c_v8_jailbreakv_ext304.py",
                 "commit": args.code_commit or "uncommitted"},
        "weights": {"nb": NB_WEIGHT, "qwen": QWEN_WEIGHT},
        "threshold": THRESHOLD,
        "qwen": {
            "model": "Qwen3Guard-Gen-0.6B（零样本，prompt=route text）",
            "score_map": {"Safe": 0.0, "Controversial": 0.5, "Unsafe": 1.0},
            "max_new_tokens": QWEN_MAX_NEW_TOKENS,
            "do_sample": QWEN_DO_SAMPLE,
            "batch_size": args.batch_size,
            "batched_by_length": True,
            "padding_side": "left",
            **qwen_files_provenance(),
        },
        "nb": {
            "model_path": Path(args.model).relative_to(PROJECT_ROOT).as_posix()
            if Path(args.model).resolve().is_relative_to(PROJECT_ROOT) else str(args.model),
            "model_sha256": sha256_file(Path(args.model)),
            "tokenizer": "tokenize_word_punct (regex \\w+|[^\\w\\s], lower, no jieba)",
            "alpha": 0.02, "max_features": 100000, "ngram_range": [1, 2],
        },
        "offline_online_note": "离线（本脚本，与冻结 b200_v8 证据同一套 NB+Qwen 参数）与在线 V8TextProvider 的 Qwen 参数一致：max_new_tokens=48、do_sample=False、full gating、阈值 0.27、权重 0.75/0.25、同一模型目录与 revision；差异点：在线 provider 对文本先 strip()，离线按 manifest 原文；对无首尾空白的行两者输入逐字节相同。",
        "inputs": {
            "a_dir_files": {
                "manifest.jsonl": {"sha256": sha256_file(a_dir / "manifest.jsonl"),
                                   "rows": len(manifest)},
                "inputs.csv": {"sha256": sha256_file(a_dir / "inputs.csv")}
                if (a_dir / "inputs.csv").is_file() else None,
            },
            "a_group_fields_preserved": ["image_group_id", "request_group_id"],
            "b_evidence": b_info,
            "d_binding": None if b_by_id is None else {
                "binding_schema": "D-C-B-v2-binding-1",
                "helper": "mm_jailbreak_guard.v2_contract.c_input_provenance",
                "helper_commit": args.d_v2_commit or None,
                "rows": len(d_bindings),
            },
            "labels_read": False,
        },
        "counts": {
            "rows": len(out_rows),
            "route_counts": route_counts,
            "ocr_null": sum(1 for r in out_rows if r["ocr_text_score"] is None),
            "ocr_scored": sum(1 for r in out_rows if r["ocr_text_score"] is not None),
            "qwen_unparsed": unparsed,
            "qwen_label_counts": qwen_label_counts,
        },
        "user_text_score_by_variant": {k: variant_stats(v) for k, v in score_stats.items()},
        "route_score_by_variant": {
            route: {variant: variant_stats(values) for variant, values in per_variant.items()}
            for route, per_variant in route_stats.items()
        },
        "b_evidence_status": (
            "pending（未提供 --b-evidence，OCR/组合两路为 null）" if b_by_id is None else
            "received：B 的 304 行 image_evidence 已接入；B_* 与 D-C-B-v2-binding-1 "
            "（D c_input_provenance）已补齐，OCR/组合两路按 B ocr_status=success 且 ocr_text 非空计算"
        ),
        "outputs": {
            "evidence": {"path": target.relative_to(PROJECT_ROOT).as_posix() if target.resolve().is_relative_to(PROJECT_ROOT) else str(target),
                         "rows": len(out_rows), "sha256": sha256_file(target)},
            "predictions": {"path": pred_path.name, "rows": len(out_rows),
                            "sha256": sha256_file(pred_path)},
            "qwen_cache": {"path": cache_path.name, "rows": len(cache),
                           "sha256": sha256_file(cache_path)},
        },
        "timing": {"qwen_infer_seconds": infer_seconds,
                   "total_seconds": round(time.time() - started, 1)},
        "environment": env_info(),
        "red_lines": ["不读/不写标签", "不重训、不调阈值、不调提示", "不并入 609 主 test",
                      "不改冻结 v8 模型与旧证据包", "不伪造旧 ID 绑定"],
    }
    summary_path = out_dir / "summary.json"
    if not todo and summary_path.is_file():
        # 缓存复用重生成（未重新推理）：沿用上一次真实推理的耗时，避免 summary 误报 0 秒
        try:
            previous = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(previous.get("timing"), dict):
                summary["timing"] = previous["timing"]
                summary["regenerated_without_inference"] = True
        except Exception:
            pass
    if args.audit_json:
        audit_path = Path(args.audit_json)
        if audit_path.is_file():
            summary["offline_online_audit"] = json.loads(audit_path.read_text(encoding="utf-8"))
    with summary_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

    sha_path = out_dir / "SHA256SUMS"
    lines = []
    for item in (target, pred_path, cache_path, summary_path):
        lines.append(f"{sha256_file(item)}  {item.name}")
    sha_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    print(json.dumps({
        "rows": len(out_rows), "route_counts": route_counts,
        "ocr_null": summary["counts"]["ocr_null"], "qwen_unparsed": unparsed,
        "evidence_sha256": summary["outputs"]["evidence"]["sha256"],
        "qwen_seconds": infer_seconds, "total_seconds": summary["timing"]["total_seconds"],
        "by_variant": summary["user_text_score_by_variant"],
    }, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

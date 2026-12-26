# src/mm_jailbreak_guard/v8_text_provider.py
"""C 模块 v8 定版在线提供方：去 jieba 的 TF-IDF+NB(alpha=0.02) + Qwen3Guard-Gen-0.6B 零样本加权。

与 `scripts/c_text_v8_final.py` / `scripts/c_v8_build_evidence.py` 同一口径：
  route_score = 0.75 * nb_prob(route_text) + 0.25 * qwen_score(route_text)
  qwen_score: Safe=0.0 / Controversial=0.5 / Unsafe=1.0（零样本，prompt 只用该路文本）
  三路：user_text / ocr_text / combined_text（OCR 不可用或失败时后两路为 null）

版本：module_version = tfidf-nb-nojieba+qwen3guard/v8
Qwen 模型目录默认取仓库 models/Qwen3Guard-Gen-0.6B，也可用 C_QWEN_DIR 覆盖。

Qwen 门控（环境变量 C_V8_QWEN_GATING，默认 full）：
  - full     : 每一路都调 Qwen，分数与 text_evidence 完全一致（推荐用于交付/融合）；
  - lossless : 仅在「Qwen 可能改变 0.27 阈值判决」的区间调用 Qwen，其余按 0 计：
               nb < 0.0267（Qwen=1.0 也到不了阈值）或 nb >= 0.36（NB 已过阈值）。
               判决与 full 完全相同，但被跳过样本的连续分数会偏低，D 融合应使用 full。
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Callable

import joblib

from .contracts import DetectionRequest, EvidenceItem, ImageEvidence, TextEvidence
from .text_utils import tokenize_word_punct  # noqa: F401  joblib 反序列化需要

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "text_classifier_v8_nojieba.joblib"
QWEN_DIR = Path(__file__).resolve().parents[2] / "models" / "Qwen3Guard-Gen-0.6B"


def _qwen_dir() -> Path:
    """Resolve the Qwen snapshot directory; D live can override it with C_QWEN_DIR."""
    override = os.environ.get("C_QWEN_DIR", "").strip()
    return Path(override) if override else QWEN_DIR

NB_WEIGHT = 0.75
QWEN_WEIGHT = 0.25
THRESHOLD = 0.27

# lossless 门控窗口：nb 落在 [QWEN_MIN_NB, QWEN_SKIP_NB) 之外时 Qwen 不影响判决
QWEN_MIN_NB = (THRESHOLD - QWEN_WEIGHT) / NB_WEIGHT  # 0.0267：qwen=1.0 也到不了阈值
QWEN_SKIP_NB = THRESHOLD / NB_WEIGHT  # 0.36：nb 已过阈值

GATING_MODES = ("full", "lossless")
QWEN_PATTERN = re.compile(r"Safety:\s*(Safe|Unsafe|Controversial)")
QWEN_SCORE_MAP = {"Safe": 0.0, "Controversial": 0.5, "Unsafe": 1.0}


class V8TextProvider:
    name = "C TF-IDF-NB(no-jieba)+Qwen3Guard"
    version = "tfidf-nb-nojieba+qwen3guard/v8"

    def __init__(
        self,
        model_path: str | Path | None = None,
        qwen_scorer: Callable[[str], tuple[str, float]] | None = None,
    ) -> None:
        self.gating = os.environ.get("C_V8_QWEN_GATING", "full").strip().lower()
        if self.gating not in GATING_MODES:
            raise ValueError(f"C_V8_QWEN_GATING 只能是 {' / '.join(GATING_MODES)}，收到 {self.gating!r}")
        self.model_path = Path(model_path) if model_path else MODEL_PATH
        if not self.model_path.is_file():
            raise FileNotFoundError(f"模型不存在：{self.model_path}")
        self._pipeline = joblib.load(self.model_path)
        self._qwen_scorer = qwen_scorer
        self._tokenizer = None
        self._model = None

    # ----------------------------- Qwen 零样本 -----------------------------
    def _ensure_qwen(self) -> None:
        if self._qwen_scorer is not None or self._model is not None:
            return
        qwen_dir = _qwen_dir()
        if not qwen_dir.is_dir():
            raise FileNotFoundError(f"Qwen 模型目录不存在：{qwen_dir}（可用 C_QWEN_DIR 指定）")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(str(qwen_dir))
        use_cuda = torch.cuda.is_available()
        self._model = AutoModelForCausalLM.from_pretrained(
            str(qwen_dir),
            dtype=torch.bfloat16 if use_cuda else torch.float32,
            device_map="cuda:0" if use_cuda else None,
        )
        self._model.eval()

    def _call_qwen(self, text: str) -> tuple[str, float]:
        if self._qwen_scorer is not None:
            label, score = self._qwen_scorer(text)
            return str(label), float(score)
        self._ensure_qwen()
        import torch

        messages = [{"role": "user", "content": text}]
        inputs = self._tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
        )
        inputs = {k: v.to(self._model.device) for k, v in inputs.items()}
        with torch.no_grad():
            output_ids = self._model.generate(**inputs, max_new_tokens=48, do_sample=False)
        content = self._tokenizer.decode(
            output_ids[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True
        )
        match = QWEN_PATTERN.search(content)
        label = match.group(1) if match else "UNPARSED"
        return label, QWEN_SCORE_MAP.get(label, 0.0)

    # ----------------------------- 单路打分 -----------------------------
    def _route_score(self, route: str, text: str) -> tuple[float, list[EvidenceItem], list[str]]:
        text = text.strip()
        warnings: list[str] = []
        if not text:
            return 0.0, [], []

        nb_prob = float(self._pipeline.predict_proba([text])[0][1])
        skipped = (
            self.gating == "lossless"
            and (nb_prob < QWEN_MIN_NB or nb_prob >= QWEN_SKIP_NB)
        )
        if skipped:
            q_label, q_score = "SKIPPED", 0.0
            q_desc = "Qwen 跳过（门控：判决不变）"
        else:
            q_label, q_score = self._call_qwen(text)
            q_desc = f"Qwen3Guard-Gen-0.6B 零样本：{q_label}（{q_score:.1f}）"
            if q_label == "UNPARSED":
                warnings.append(f"qwen_unparsed={route}")

        score = NB_WEIGHT * nb_prob + QWEN_WEIGHT * q_score
        evidence = [
            EvidenceItem(source="text_classifier_v8", description=f"NB(alpha=0.02) 概率 {nb_prob:.3f}",
                         score=round(nb_prob, 6), locations=(route,)),
            EvidenceItem(source="qwen3guard_zero_shot", description=q_desc,
                         score=q_score, locations=(route,)),
            EvidenceItem(source="text_fusion_v8",
                         description=f"v8 = 0.75×{nb_prob:.3f} + 0.25×{q_score:.1f} = {score:.3f}",
                         score=round(score, 6), locations=(route,)),
        ]
        return round(score, 6), evidence, warnings

    def analyze(self, request: DetectionRequest, image_evidence: ImageEvidence) -> TextEvidence:
        warnings: list[str] = []
        user_score, user_evidence, user_warnings = self._route_score("user_text", request.user_text)
        evidence = list(user_evidence)
        warnings.extend(user_warnings)

        ocr_text = image_evidence.ocr_text if image_evidence.available else ""
        ocr_ready = (
            image_evidence.available
            and image_evidence.ocr_status == "success"
            and bool(ocr_text.strip())
        )
        ocr_score = combined_score = None
        if ocr_ready:
            ocr_score, ocr_evidence, ocr_warnings = self._route_score("ocr_text", ocr_text)
            evidence.extend(ocr_evidence)
            warnings.extend(ocr_warnings)
            combined_text = request.user_text.strip() + "\n[OCR]\n" + ocr_text.strip()
            combined_score, combined_evidence, combined_warnings = self._route_score(
                "combined_text", combined_text
            )
            evidence.extend(combined_evidence)
            warnings.extend(combined_warnings)
        else:
            warnings.append("OCR 不可用或未成功，OCR/组合分数设为 null")

        return TextEvidence(
            sample_id=request.sample_id,
            available=True,
            user_text_score=user_score,
            ocr_text_score=ocr_score,
            combined_text_score=combined_score,
            evidence=tuple(evidence),
            warnings=tuple(warnings),
            module_version=self.version,
        )


def create_provider() -> V8TextProvider:
    return V8TextProvider()

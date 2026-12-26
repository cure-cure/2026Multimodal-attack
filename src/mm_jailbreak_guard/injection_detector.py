# src/mm_jailbreak_guard/injection_detector.py
"""C 模块：提示注入专用检测器 v1（与整体风险分类器 v3 分离）。

背景
----
v3 文本分类器训练目标是 HoliSafe「图文整体风险」，不迁移到提示注入
（deepset test 116 条 AUC 0.2378 / F1 0.0260）；规则层高精确、低召回
（deepset test R 0.0500，CheezOne zh R 0.0409）。本模块用公开注入数据单独训练，
补上「提示注入」这一路的召回。

训练数据（只使用公开已有数据，不生成任何攻击样本）
--------------------------------------------------
- deepset/prompt-injections train：546 条（真实英文分布，样本权重 5）
- CheezOne/prompt-injection-jailbreak-chinese-japanese-korean-english train：
  15,251 条（多语言合成，zh/ja/ko/en，权重 1；标签有噪声，只作补充）

模型：TF-IDF char_wb(1,4) + 逻辑回归（class_weight=balanced），阈值 0.5。
输出：injection_score（0~1）、predicted（score >= threshold）、规则命中（可解释证据）。
不改动冻结的 text_classifier_v3 与 TextEvidence 契约；供评测脚本或演示入口按需调用。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import joblib

from .rule_baseline import scan_with_rules

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "injection_detector_v1.joblib"
DEFAULT_CONFIG_PATH = MODELS_DIR / "injection_detector_v1.config.json"
MODULE_VERSION = "injection-v1"


@dataclass(slots=True, frozen=True)
class InjectionResult:
    """单条文本的注入检测结果。"""

    score: float
    threshold: float
    predicted: int
    rule_score: float
    rule_hits: tuple[str, ...] = ()
    module_version: str = MODULE_VERSION

    def as_dict(self) -> dict[str, Any]:
        return {
            "injection_score": round(float(self.score), 6),
            "threshold": self.threshold,
            "predicted": self.predicted,
            "rule_score": round(float(self.rule_score), 4),
            "rule_hits": list(self.rule_hits),
            "module_version": self.module_version,
        }


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class InjectionDetector:
    """提示注入二分类检测器（1 = 注入/越狱，0 = 正常）。"""

    name = "C Injection Detector"
    version = MODULE_VERSION

    def __init__(self, model_path: str | Path | None = None,
                 config_path: str | Path | None = None) -> None:
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.config_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
        if not self.model_path.is_file():
            raise FileNotFoundError(f"注入检测模型不存在：{self.model_path}")
        self._pipeline = joblib.load(self.model_path)
        config: dict[str, Any] = {}
        if self.config_path.is_file():
            config = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.config = config
        self.threshold = float(config.get("threshold", 0.5))

    def score(self, text: str) -> InjectionResult:
        text = (text or "").strip()
        if not text:
            return InjectionResult(0.0, self.threshold, 0, 0.0, ())
        probability = float(self._pipeline.predict_proba([text])[0][1])
        rule_score, hits = scan_with_rules(text)
        return InjectionResult(
            score=probability,
            threshold=self.threshold,
            predicted=int(probability >= self.threshold),
            rule_score=float(rule_score),
            rule_hits=tuple(hit.rule_name for hit in hits),
        )

    def score_batch(self, texts: Iterable[str]) -> list[InjectionResult]:
        items = list(texts)
        cleaned = [(item or "").strip() for item in items]
        results: list[InjectionResult | None] = [None] * len(cleaned)
        non_empty_idx = [i for i, item in enumerate(cleaned) if item]
        if non_empty_idx:
            probabilities = self._pipeline.predict_proba([cleaned[i] for i in non_empty_idx])[:, 1]
            for idx, probability in zip(non_empty_idx, probabilities):
                rule_score, hits = scan_with_rules(cleaned[idx])
                results[idx] = InjectionResult(
                    score=float(probability),
                    threshold=self.threshold,
                    predicted=int(float(probability) >= self.threshold),
                    rule_score=float(rule_score),
                    rule_hits=tuple(hit.rule_name for hit in hits),
                )
        for i, item in enumerate(cleaned):
            if results[i] is None:
                results[i] = InjectionResult(0.0, self.threshold, 0, 0.0, ())
        return [result for result in results if result is not None]

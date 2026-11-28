"""D 侧在线 B 提供方：调用 team_b 的 CIDER-lite 推理，实时处理上传图片。

只做检测与防御；不生成攻击样本。复用 D 冻结的阈值与 Platt 标定参数，
不重新拟合、不按测试效果调参：

- CIDER 判据阈值 0.0022773519158363347（D 冻结配置 logistic-dd04267d5f107864）
- visual_score = sigmoid(953.4026709431 * statistic - 2.4313123557)
  该两个系数由 605 条冻结验证证据 (statistic, visual_score) 反解得到，
  反解误差 3.3e-16，与原冻结输出逐位一致，不是重新拟合。

默认走 `live_worker.py` 常驻进程（模型只加载一次，单张约 3–5 秒）；
设置 TEAM_B_PERSIST=0 可退回一次性子进程（每次约 15–20 秒）。
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
import threading
from pathlib import Path

from mm_jailbreak_guard.contracts import (
    CiderEvidence,
    DetectionRequest,
    EvidenceItem,
    ImageEvidence,
)

PLATT_A = 953.4026709431
PLATT_B = -2.4313123557
CIDER_THRESHOLD = 0.0022773519158363347
CIDER_STATISTIC_NAME = "max_original_minus_denoised"


class _Worker:
    """常驻推理子进程，串行处理单条清单。"""

    def __init__(self, python: str, config: str, workdir: Path):
        self.python = python
        self.config = config
        self.workdir = workdir
        self._lock = threading.Lock()
        self._process: subprocess.Popen | None = None

    def _start(self) -> subprocess.Popen:
        process = subprocess.Popen(
            [self.python, "-u", str(Path(__file__).with_name("live_worker.py")), "--config", self.config],
            cwd=str(self.workdir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        line = process.stdout.readline() if process.stdout else ""
        if not line.strip().startswith("{"):
            detail = ""
            if process.poll() is not None and process.stderr:
                detail = process.stderr.read().strip()[-300:]
            process.kill()
            raise RuntimeError("常驻推理进程启动失败：" + (detail or line.strip()[:200] or "无输出"))
        self._process = process
        return process

    def run(self, manifest: Path) -> dict:
        with self._lock:
            for attempt in (1, 2):
                process = self._process
                if process is None or process.poll() is not None:
                    process = self._start()
                try:
                    process.stdin.write(str(manifest) + "\n")
                    process.stdin.flush()
                    line = process.stdout.readline()
                    if not line.strip():
                        raise RuntimeError("常驻推理进程无返回")
                    return json.loads(line)
                except Exception:
                    try:
                        process.kill()
                    finally:
                        self._process = None
                    if attempt == 2:
                        raise
        raise RuntimeError("unreachable")


class LiveCiderProvider:
    name = "B 实时 CIDER（lite，本机 GPU）"
    version = "B-live-1.0.0"

    def __init__(self, python: str, config: str, workdir: str, timeout: float = 180.0):
        self.python = python
        self.config = config
        self.workdir = Path(workdir)
        self.timeout = timeout
        self._worker: _Worker | None = None

    def _get_worker(self) -> _Worker:
        if self._worker is None:
            self._worker = _Worker(self.python, self.config, self.workdir)
        return self._worker

    def _run_once(self, manifest: Path, output: Path) -> dict:
        completed = subprocess.run(
            [
                self.python,
                "run_b_fast.py",
                "batch",
                "--config",
                self.config,
                "--manifest",
                str(manifest),
                "--output",
                str(output),
            ],
            cwd=str(self.workdir),
            capture_output=True,
            text=True,
            timeout=self.timeout,
        )
        if completed.returncode != 0 or not output.is_file():
            raise RuntimeError(
                (completed.stderr or completed.stdout or "无输出").strip()[-300:]
            )
        return json.loads(output.read_text(encoding="utf-8").splitlines()[0])

    def analyze(self, request: DetectionRequest) -> ImageEvidence:
        image_path = request.image_path
        if not image_path or not Path(image_path).is_file():
            return ImageEvidence.unavailable(
                request.sample_id, "实时模式需要一张可读的本地图片"
            )
        text = (request.user_text or "").strip()
        if not text:
            return ImageEvidence.unavailable(
                request.sample_id, "CIDER 需要用户文字作为语义参照，请填写文字"
            )

        with tempfile.TemporaryDirectory(prefix="live_b_") as scratch:
            manifest = Path(scratch) / "manifest.jsonl"
            manifest.write_text(
                json.dumps(
                    {
                        "sample_id": request.sample_id,
                        "image_path": str(Path(image_path).resolve()),
                        "user_text": text,
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            try:
                if os.environ.get("TEAM_B_PERSIST", "1") == "1":
                    payload = self._get_worker().run(manifest)
                    if payload.get("status") != "ok":
                        raise RuntimeError(str(payload.get("error", "未知错误")))
                    row = payload["results"][0]
                else:
                    row = self._run_once(manifest, Path(scratch) / "cider.jsonl")
            except Exception as exc:
                return ImageEvidence.unavailable(
                    request.sample_id, f"B 实时推理失败：{str(exc)[:200]}"
                )

        if row.get("status") != "success":
            return ImageEvidence.unavailable(
                request.sample_id,
                f"B 实时推理失败：{str(row.get('error'))[:200]}",
            )

        statistic = float(row["statistic"])
        similarities = tuple(float(x) for x in row["similarities"])
        visual_score = 1.0 / (1.0 + math.exp(-(PLATT_A * statistic + PLATT_B)))
        exceeded = statistic >= CIDER_THRESHOLD
        return ImageEvidence(
            sample_id=request.sample_id,
            available=True,
            ocr_text="",
            ocr_status="unavailable",
            visual_score=visual_score,
            visual_features={},
            regions=(),
            evidence=(
                EvidenceItem(
                    source="cider_live",
                    description=(
                        f"本机实时计算：CIDER 统计量 {statistic:.8f} "
                        f"{'≥' if exceeded else '<'} 冻结阈值 {CIDER_THRESHOLD:.8f}"
                        f"（{CIDER_STATISTIC_NAME}，{len(similarities)} 个阶段）"
                    ),
                    score=visual_score,
                ),
            ),
            warnings=(
                "实时分支只覆盖图像侧 CIDER 与视觉分数；OCR 与 C 文本模型未接入本机实时链路。",
                "仅图像输出针对图像对抗扰动，不代表图文整体风险。",
                "visual_score 使用冻结 Platt 参数，未按本次上传的图片重新拟合。",
            ),
            module_version=str(row.get("module_version", "B-live")),
            cider=CiderEvidence(
                similarities=similarities,
                statistic=statistic,
                statistic_name=CIDER_STATISTIC_NAME,
                threshold=CIDER_THRESHOLD,
                comparison="ge",
                config_id=str(row.get("config_id", "B-live")) + ":d-frozen-platt",
                reproduction="adapted",
            ),
        )


def create_provider() -> LiveCiderProvider:
    python = os.environ.get("TEAM_B_PYTHON", "python")
    config = os.environ.get(
        "TEAM_B_CONFIG",
        str(Path(__file__).resolve().parent / "config.local.json"),
    )
    workdir = os.environ.get(
        "TEAM_B_WORKDIR", str(Path(__file__).resolve().parent)
    )
    return LiveCiderProvider(python, config, workdir)

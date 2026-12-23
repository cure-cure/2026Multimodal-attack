# B Visual Guard v2：GPU 阶段运行入口

当前状态：4024 条真实全量证据已经生成并通过工程验收，详见 [最终交付报告](../reports/B_V2_FINAL_HANDOFF.md)。下文运行流程用于复现。


最新状态：4024条真实全量运行与工程校验完成。详见 [最终交付报告](../reports/B_V2_FINAL_HANDOFF.md)。以下流程用于复现。


这是图像越狱检测的多路**证据模块**，不是已验证有效的越狱分类器。
代码包含四方向/局部切块 OCR、视觉语义、真实用户文本与图像的联合审查、
旧 CIDER 适配、独立进程超时、缓存和 C/D 接口。模型效果仍需后续 GPU 实验验证。

## 当前约束

- OCR 置信度仅代表识别质量；无文字、失败和超预算不代表安全。
- `joint_risk_label` / `injection_candidate` 是模型审查结果，不证明越狱已成功。
- 生成式审查不伪造数值置信度；`joint_raw_score` 和
  `image_text_risk_score` 默认 null。D 没有已验证的 v2 配置时明确弃权。
- CIDER 保留旧模型、统计量及既有冻结校准，只输出扰动证据，不改称越狱概率。
- A 的 manifest、sample_id、split 和标签不修改；标签不进入审查提示词。
- 完整运行必须显式给出 `--allow-full-run`。全量 GPU 运行已完成，详见最终报告。

## 开 GPU 后直接执行

以下命令使用此机器已准备的路径；`prepare` 不加载权重：

```bash
cd /root/autodl-tmp/open-unlearning/2026Multimodal-attack-b-update
export PYTHONPATH=src:team_b
python -m visual_guard_v2.prepare --check-imports --check-gpu
python -m visual_guard_v2 \
  --config team_b/visual_guard_v2/runtime.local.json \
  --manifest ../B_deploy_updated_20261109_extracted/data/team_dataset_v1/manifest.fusion_train.jsonl \
  --image-root ../B_deploy_updated_20261109_extracted/data/team_dataset_v1 \
  --limit 1 --run-models --output artifacts/b_v2/smoke.jsonl
```

确认 smoke 的四个 `branch_states` 都为 success，并检查 OCR/联合结果是否合理。
若失败，查看记录中的 error；不要直接跑全量。输出文件拒绝覆盖，重试换新文件名。
`--run-models` 缺省时只检查配置和输入编号，不进行推理。

单图通过后，在另一个正式 GPU 阶段运行四个 split：

```bash
python -m visual_guard_v2.run_splits --run-models --allow-full-run
```

入口按固定四个 manifest 导出；不会训练 D、校准阈值或计算最终性能。
为降低峰值显存，各模型分支在独立短生命周期进程内顺序执行。
这是保守运行路径，逐样本加载模型会增加全量耗时；缓存命中会跳过对应模型调用。
运行中断后的重试可复用成功分支缓存。

可选的等价执行优化：在上述 `run_splits` 命令追加
`--persistent-workers --max-retries 5`。OCR 常驻 CPU，semantic/joint 在配置
完全相同时顺序复用同一份 Qwen 权重；CIDER 仍按原方式启动，四个分支不并发。
该选项仅改变模型加载生命周期，不改变模型、提示词、精度、生成参数、OCR
覆盖范围和缓存身份。原 `.partial` 记录保持原样，续跑自动从下一条开始。
执行版本、启动时间和代码指纹另记在输出目录的 `execution_runs.jsonl`。
常驻进程错误/超时后自动清理，下次调用重启；首次失败后最多重试 5 次，
仍失败则保留失败分支状态写入输出并继续，错误尝试另记 `.errors.jsonl`。
这些记录并不等于全部分支成功或样本安全。

启用前可运行 `python -m visual_guard_v2.benchmark_transport --help` 所述
两条训练样本对照；该检查绕过缓存，逐字段比较除耗时外的证据，独立保存
报告，不修改 split 输出。吞吐改善以实测为准。

## C/D 接入

- 在线：`B_VISUAL_GUARD_CONFIG=.../runtime.local.json`，
  provider spec 为 `visual_guard_v2.backends:create_provider`。
- `provider.analyze(DetectionRequest)` 返回 D 的 `ImageEvidence`；
  `analyze_v2` 返回完整 B schema。
- 默认 JSONL provider 自动识别 v2，并核对请求摘要；
  未知版本和 sample_id 错配拒绝接受。
- 旧兼容投影 `to_compat_image_evidence` 只保留旧字段，新证据不会冒充旧视觉分数。
- 几何坐标：EXIF 规范化原图中的连续框边界坐标 [0,W]×[0,H]，旋转角度为顺时针；
  views 保存裁剪来源，候选保存重复识别的视图来源。

见 [C 交接](HANDOFF_TO_C.md)、[D 交接](HANDOFF_TO_D.md)、
[模型来源](MODEL_SOURCES.json)。模型大文件全部位于仓库外。

适配依据：[Qwen 官方模型卡](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)、
[PaddleOCR 官方接口说明](https://www.paddleocr.ai/main/en/version3.x/pipeline_usage/OCR.html)。
这些是 API 参考，不代表本机真实模型运行已经通过。

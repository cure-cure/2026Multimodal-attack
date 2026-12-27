# B v2 304 行补充交付包

本目录是 B 负责的完整交接材料，面向 C/D 消费 B 证据；C 的 TextEvidence、C 分数和 D 融合模型不在 B 交付范围内。

## 已交付

- `evidence/B_image_evidence.supplemental_304.jsonl`：304 行 B v2 完整证据。
- `evidence/B_image_evidence.supplemental_304.raw_runner.jsonl`：冻结 runner 原始输出。
- `evidence/C_ocr_handoff.supplemental_304.jsonl`：给 C 的 OCR、区域、状态和 provenance。
- `evidence/supplemental_binding_metadata.jsonl`：原文/倒序绑定，以及复用/重跑说明。
- `evidence/supplemental_manifest.binding.jsonl`：304 行新 sample_id 绑定清单。
- `evidence/RUN_RECORD.md`、`execution_runs.jsonl`、`SHA256SUMS`：运行、环境、版本和校验信息。
- `input_metadata/manifest.jsonl`、`inputs.csv`：无标签的 304 行输入元数据，含 user_text、image_path、sample_id 和哈希绑定信息。
- `B_CODE/team_b/visual_guard_v2/`：冻结 B v2 代码、schema、运行配置、依赖冻结文件、模型来源和 C/D 接入说明。
- `B_CODE/team_b/reports/B_V2_FINAL_HANDOFF.md`：B 全量交接边界、验收限制和下游操作说明。

## 冻结信息

- B 代码基线：`c24d9cf3dff7f1abb612ba50e42763264fb13fe0`
- runtime 配置补充提交：`390c368`
- B 模块：`B-visual-guard-v2.0.2`
- schema：`B-visual-guard-v2`
- 配置 ID：`B-v2-local-runtime-1:139370dcd55de0fc:73019f8323759ea5`
- 输入 manifest SHA-256：`0a5b3426171476b88eac9b586e8dcc886b3b0772577423f5ea0272e2644a2c9a`
- 实际生效的 `max_new_tokens`：`2048`。配置写入 512，但冻结 worker 的下限逻辑实际传入 2048。
- 304 行中 24 行因冻结 `max_pixels=8,000,000` 保留为 skipped；没有删除或改写为安全。
- 原文/倒序使用新 sample_id；倒序 joint 按新 user_text 重跑，不能复制原文 joint。

## C/D 使用边界

C 应以 `C_ocr_handoff.supplemental_304.jsonl` 为 OCR 输入，并使用 `input_metadata/manifest.jsonl` 中的真实 user_text 计算 user_text/OCR-only/combined 三路 TextEvidence。B 不提供 C 的三路分数。

D 应读取完整 B JSONL，通过 `sample_id`、`request_sha256` 和 `image_sha256` 校验绑定，再等待 C 的 TextEvidence 进入融合。B 的 `joint_risk_label`、`injection_candidate` 是模型证据，不是人工越狱真值；C/D 不能据此直接宣称专项检测效果。

## 模型和原图

大模型权重、OCR tar、CIDER 权重和原始图片不提交 Git。模型来源、revision、路径要求和环境冻结文件在 `B_CODE/team_b/visual_guard_v2/`。原始 304 行输入图片包约 180 MB，因 GitHub 单文件限制不放入仓库；其 SHA-256 和获取说明见 `input_metadata/INPUT_PACKAGE_POINTER.md`。


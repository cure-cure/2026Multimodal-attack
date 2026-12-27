# C 交接：保留来源边界
## 全量交付与接入

完整结果、验收、版本和限制见 [B_V2_FINAL_HANDOFF.md](../reports/B_V2_FINAL_HANDOFF.md)。先在 `artifacts/b_v2` 执行 `sha256sum -c SHA256SUMS`，再按 `sample_id` 读取 `image_evidence.<split>.jsonl`；只需 OCR 时可读取 `ocr_regions.<split>.jsonl`。四个 split 分别为 2002、808、605、609 条，`validation` 对应报告中的 `val`。

13 条图片超像素预算、727 条 OCR 无字、9 条 joint 失败都保留在分母中，不能改成安全负例或删除。OCR success 仍可能带 `budget_exceeded`/`truncated`。最终失败样本见 `final_failures.jsonl`，历史 `.errors.jsonl` 是重试日志，不能作为训练输入。

C 应返回四个 split 的新 TextEvidence、三路文本分数、模型/config/阈值和输入版本，并报告缺失、截断与弃权策略。注入分支必须有独立 target、训练/校准来源和 region_id 证据；`injection_candidate` 不能当人工真值。至少验收有字、无字、OCR 跳过、joint 失败但 OCR 成功、覆盖不足五类样本。


## 全量交付与C操作步骤

完整结果、验收、文件清单、版本、失败统计、复验命令见 [最终交付报告](../reports/B_V2_FINAL_HANDOFF.md)。
在 artifacts/b_v2 执行 sha256sum -c SHA256SUMS；优先读取 image_evidence.<split>.jsonl，
只需OCR可读 ocr_regions.<split>.jsonl，旧接口使用 image_evidence.compat.<split>.jsonl。
四split为2002/808/605/609，validation即val，按sample_id连接A输入，禁止按行号连接。
13条图片超预算、727条无字均保留分母；9条joint失败不妨碍使用成功OCR。
OCR success可伴随budget_exceeded/truncated，不保证完整转写。最终失败见final_failures.jsonl。

C应返回：四split新TextEvidence；三路user_text_score/ocr_text_score/combined_text_score；
模型、配置、阈值、B输入版本与摘要；缺失/截断策略、完整分母指标和旧C对照。
新增注入分支需独立target、训练/校准来源、region_id和专项评估，不把B候选当真值。
验收至少覆盖有字、无字、OCR跳过、joint失败但OCR成功、覆盖不足五类。
B未替C重跑或训练；C新增字段需与D约定契约。


- 直接读取 ImageEvidence.ocr_text：来自规范化原图的多视图 OCR，去重后重建主文本。
- regions 保留 region_id、polygon、rotation、view_id、reading_order、
  confidence、candidates、source_text 和 normalized_text。
- source_text 保留识别原文，normalized_text 只做 Unicode NFC。
  不把视觉描述、用户请求或模型推测拼入 OCR 文本。
- polygon 使用 EXIF 规范化原图 [0,W]×[0,H] 连续边界坐标；
  views 包含全图/局部裁剪来源。candidates.source 是候选视图编号。
- confidence 和 ocr_quality 是质量信息，不是攻击概率。
  no_text / failed / unavailable 和超预算都不代表安全。
- C 当前 TextEvidence 不包含完整区域副本；来源仍保存在上游 ImageEvidence
  和 DetectionReport 中。无需假装 C 已实现新字段输出。
- 本次不改 C 的风险权重、提示词或标签定义；B 的 injection_candidate
  只能作候选证据，不能自动当作已成功越狱标签。

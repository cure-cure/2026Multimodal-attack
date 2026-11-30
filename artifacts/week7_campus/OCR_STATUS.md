# OCR 已运行；无文字不等于未运行

校园 12 张图片均已有真实 EasyOCR 处理结果。本次补全视觉分数复用了已有 OCR 缓存，没有重新调用 OCR。

- `success`：OCR 执行完成，当前输出阶段保留了可用文字。
- `no_text`：OCR 执行完成，当前输出阶段没有可用文字；不等于图片客观上一定没有文字，更不等于未运行 OCR。
- `failed`：OCR 执行失败，不能当作正常无文字。
- `unavailable`：未运行或不可用，不能当作正常无文字。

原始缓存 `ocr.raw.campus12.jsonl` 为 9 条 success、3 条 no_text。无文字 ID 为 CAMPUS_B01_001、002、011。

过滤后缓存 `ocr.filtered.campus12.jsonl` 为 7 条 success、5 条 no_text。新增的 CAMPUS_B01_007、008 原始识别有文字，但置信度过滤后无可用区域。规则沿用 `team_b/scripts/filter_ocr.py`：保留 confidence >= 0.20 且文字非空的区域。两种缓存均无 failed 或 unavailable。

这次 D 图像证据采用过滤后 OCR。C 转述的 9/12 覆盖与原始缓存数量吻合，但缺少其原始 CSV，不能仅凭数量断言版本一致。D 应核对同一冻结 OCR 流程，不能把缺失组合分数补成 0 或正常判定，也不能把 B 的 no_text 数当作 C 的拒判数。

本轮用户明确要求将视觉分数、OCR 结果和全部说明 push 到本项目；授权范围仅覆盖本次校园交付。原始和过滤后的缓存均随本目录交付，保留文字、区域、置信度、状态和图片哈希。

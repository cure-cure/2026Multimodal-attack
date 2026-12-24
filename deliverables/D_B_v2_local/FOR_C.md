# 给 C：新版 B OCR 的输入与返回约定

B 提交：`c24d9cf3dff7f1abb612ba50e42763264fb13fe0`。读取 B 的 `HANDOFF_TO_C.md` 和四个正式 `image_evidence.<split>.jsonl`，只需 OCR 时也可使用对应 `ocr_regions`。

## 需要返回什么

四个 UTF-8 JSONL：`text_evidence.base_train.jsonl`（2002）、`text_evidence.fusion_train.jsonl`（808）、`text_evidence.validation.jsonl`（605）、`text_evidence.test.jsonl`（609）。按 sample_id 连接，失败记录仍保留。

每条返回现有 TextEvidence 字段，另增加 `config_id` 和 `input_provenance`。

- `module_version`：C 实际使用的固定版本。
- `config_id`：C 本次固定的模型、规则和推理配置身份；训练和验证必须一致。
- `user_text_score`、`ocr_text_score`、`combined_text_score`：分别计算三路分数，OCR 无字或失败时后两路保留 null。
- `input_provenance`：从同 split 的 `C_source_bindings.<split>.jsonl` 按 sample_id 取出，原样附回。不能使用其他版本的绑定文件。

示例做法（`scores` 是 C 基于本次新 OCR 实际运行得到的结果，不是下面代码生成）：

```python
binding_by_id = {row["sample_id"]: row["input_provenance"] for row in binding_rows}
scores["config_id"] = actual_c_config_id
scores["input_provenance"] = binding_by_id[scores["sample_id"]]
```

绑定文件本身没有文本风险分数，不能替代重跑。它只帮助 C 附回输入来源，D 仍会对照实际 B 数据重新计算摘要并校验。

## 如果直接使用更新后的 D 契约

```python
from mm_jailbreak_guard.contracts import ImageEvidence
from mm_jailbreak_guard.v2_contract import c_input_provenance

image = ImageEvidence.from_dict(b_record)
# C 在此实际计算 scores；沿用自己的模型可以，不必为了对接重新训练。
scores["config_id"] = actual_c_config_id
scores["input_provenance"] = c_input_provenance(image)
```

绑定规则为 `D-C-B-v2-binding-1`：对 D 标准化后的完整 ImageEvidence 做 canonical JSON SHA-256；需要 sort_keys=True、ensure_ascii=False、separators=(',', ':')、allow_nan=False。不要直接对原始 B 行字符串计算这个值，两者的默认字段和序列化形式不同。

## 状态与边界

保留 OCR 无字/失败、联合分支失败、超预算和截断信息。joint 失败但 OCR 成功时仍可做文字推理；OCR success 不保证完整转写。不得将图片描述或用户请求拼进 OCR 原文，也不得把 B 的 injection_candidate/joint 标签当人工真值。

C 当前不需输出新增区域结构副本；原始区域和 region_id 来源保存在 B 的完整证据中。如增加区域级注入输出，需再约定独立 target 和字段，不混进现有整体风险真值。

本目录的代码、交接说明和来源绑定文件随 D 分支交付；原始 B 证据仍使用本文指定的 B 提交。

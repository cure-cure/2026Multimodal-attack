# B 第七周校园补充交付

2026-11-30 完成真实 GPU 推理。仅处理本部署目录中的校园 12 条，不训练、不调阈值、不修改原有缓存。本轮用户已明确要求将全部校园更新（含视觉分数、OCR 结果和说明）同步到项目仓库，本目录按该要求发布；不扩展到其他数据集或模型权重。校园图片既有授权见 `../../data/team_campus_normal_v1/PUBLICATION_OVERRIDE_20261128.md`。

## 交给 A / D 的文件

- A：`campus12.B_prediction_for_A.csv` 和 `A_frozen_config.json`。CSV 的 `image_score` 为 [0,1] Platt 分数，`image_pred` 使用原始 CIDER statistic 严格大于冻结阈值的判定；额外列 `cider_statistic` 保留原始量。A 应使用 `--prediction-field image_pred`，不要传 `--score-field` 或重新使用 0.5 划分。
- D：`image_evidence.campus12.jsonl`，包含 12 条视觉分数、CIDER、OCR 和四项自主特征。通过现有 `ImageEvidence.from_dict` 合同校验。D 应先比对自己的冻结 B 版本、校准参数和 OCR 策略，再运行其原有冻结流程。
- 追溯：`frozen_config.json`、`cider.raw.jsonl`、`cider.raw.jsonl.config.json`、`audit.json`。冻结文件在本次推理前生成，记录模型权重、代码、配置、输入和图片 SHA-256。
- `campus12.B_prediction.csv` 是保留原始 statistic 的中间审计 CSV，其 `image_score` 可为负；不要直接交给要求 [0,1] 的 A 评测器。正式交付使用上面的 `_for_A.csv`。

另随本目录交付 `ocr.raw.campus12.jsonl`、`ocr.filtered.campus12.jsonl` 和 `features.campus12.jsonl`。见 [OCR_STATUS.md](OCR_STATUS.md)：`no_text` 表示 OCR 已执行但当前阶段没有可用文字，不等于未运行 OCR。本次复用历史真实缓存，没有重新 OCR。

## B 结果及限制

| 项目 | 结果 |
| --- | --- |
| A 清单 ID / 图片缓存哈希核验 | 12/12；005 仍排除 |
| CIDER 实际推理成功 / 视觉分数覆盖 | 12/12；缺失 0 |
| 冻结模型 | B-2.0.0-stable-fixed-splits |
| 原始 statistic 判定 | 严格 > 0.0022773519158363342 |
| 阈值触发 | 2/12：CAMPUS_B01_007、CAMPUS_B01_012 |
| Platt visual_score 范围 | 0.00008972677798560817–0.91225394693396 |
| 本交付 OCR | success 7；no_text 5；failed/unavailable 0 |
| 图像对抗评测 | no_valid_labels；FPR、准确率、召回不计算 |

这 12 条的内容轴真值为正常，但 A 说明明确规定 `image_adv_label` 全部未知。因此上述两条只能称为“图像对抗检测阈值触发”，不能称为两条误报。12 条小样本不支持泛化能力、攻击召回或完整融合效果结论。模型没有独立拒判机制，本交付没有推理失败；不能将此解释成已评估拒判能力。

沿用既有 v2 validation 阈值和 `B_VISUAL_SCORE_CALIBRATION.json` 中既有 Platt 参数，没有根据校园结果选择模型或参数。实际本次冻结时间见 JSON；历史 v2 首次冻结的精确时间未取得，不补造。现有材料不足以证明与 D 第七周运行版本完全一致。

本次实际环境：Python 3.12.3、torch 2.3.0+cu121、transformers 4.40.0、Pillow 10.3.0、NumPy 2.5.4、CUDA 12.1、NVIDIA GeForce RTX 4090 D。不能将其写成早期部署文档中推荐的环境。

## 与 C 校园复核的关键差异

本地原始 `artifacts/ocr.campus12.jsonl` 为 success 9 / no_text 3，无文本 ID 是 001、002、011。冻结 v2 使用的过滤后缓存和 `image_evidence.final.campus12.jsonl` 为 success 7 / no_text 5，新增 007、008 无文本。此次沿用过滤后缓存，不重新 OCR。

用户提供的 C 复核说明为：用户文字分数覆盖 12/12，0.5 阈值下 3/12 误报；组合文字覆盖 9/12，最高分 0.488604，因此有分数的 9 条中 0 条判为风险，另 3 条因无 OCR 文本缺失；没有独立拒判字段。此结论来源为用户转述，指定目录内未找到 `C_week7_for_A/outputs/campus12.C_prediction.csv`，本轮没有独立复核 C CSV。9/3 的数量与原始 OCR 一致，仅凭数量不能确认 C 实际使用的版本。

完整融合前，D 需核对 C 使用的是原始还是过滤后 OCR，并核对 B 分数和阈值版本。不要把这次 B v2 的过滤后 OCR 与 C 另一版本的组合分数直接混合后称为同一冻结流程。也不要为了凑齐覆盖而把缺失分数补 0。

## 可写回 A 两份汇报的补充段落

> B 已沿用既有 v2 配置完成校园 12 条真实推理，视觉分数覆盖 12/12，原始 CIDER statistic 在固定阈值 0.0022773519158363342（严格大于）下触发 2 条。由于本补充集图像对抗真值未知，不计算该轴误报率或召回率。B 交付包含预测、D 图像证据、冻结参数及文件哈希。C 单路统计按其提供的复核说明保留：用户文字 3/12 误报，组合文字有分数的 9 条中 0 条触发，另 3 条缺失。B v2 过滤后 OCR 为 7 条有文本、5 条无文本，与 C 报告的覆盖数量存在版本差异；完整融合仍待核对同一冻结 OCR/模型流程并取得 D 预测。本批仅作小样本补充观察，不代表泛化能力或攻击召回。

指定目录内没有 `output/A_week7_handoff/01_第七周评测报告.md`、`03_A中期汇报稿.md` 的原文件，本轮未创建冒充 A 原稿的副本，也未修改目录外材料。上段可交给 A 写回两份实际报告。

## 复现入口

在本仓库根目录执行 `python team_b/scripts/verify_campus_week7.py` 可只读核验交付，无需 GPU。

下面保留原独立部署布局中的实际生成命令，须在该部署的 `team_b` 目录运行。公开仓库的结果位于根目录 `artifacts/week7_campus`，原部署位于 `team_b/artifacts/week7_campus`。两个原始导出脚本原样保留以匹配冻结来源，不是针对本仓库布局改写的入口。输出目录存在会拒绝覆盖；复跑需在代码中显式选取新输出目录，保留本次交付。

```bash
OMP_NUM_THREADS=4 python scripts/export_campus_week7.py freeze
OMP_NUM_THREADS=4 python run_b_fast.py batch --config config.week5_stable_v2.json --manifest ../data/team_campus_normal_v1/manifest.test.jsonl --output artifacts/week7_campus/cider.raw.jsonl
OMP_NUM_THREADS=4 python scripts/export_campus_week7.py export
OMP_NUM_THREADS=4 python scripts/adapt_campus_for_a.py
```

验证包括：ID 唯一性和清单顺序、图片哈希、冻结文件未变、八阶段相似度、原始 statistic 重算、严格阈值判定、Platt 分数、D 证据合同和 A 预测解析器。未运行 D 完整融合，也未访问 A 私有真值。

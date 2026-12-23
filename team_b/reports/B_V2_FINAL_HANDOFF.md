# B v2 全量产物与交接验收报告

## 结论与交付边界

本次完成 B 多路证据模块的真实全量运行和工程交付检查，可供 C/D 接入。
**尚不能宣称“针对越狱攻击检测效果已合格”或整个系统已验收。**
4024 条记录齐全不等于所有分支成功，也不等于越狱召回率达标。
主依据为原部署包的 `12-21report.md`。原始 A 数据、ID、split、标签保持不变。

未完成的效果验收包括：人工转写 OCR CER/WER、区域召回和方向/阅读顺序测试；
独立注入/越狱标签下的 precision/recall/F1/PR-AUC/FPR；困难良性负例；
C 新 OCR 重跑、D 新特征融合重训及冻结测试。没有真值不能由模型输出反推标签。
斜排/透视局部校正、增强/镜像及复杂阅读顺序等方案要求也不能仅凭四方向测试视为达标。

## 冻结结果

完整证据位于仓库 `artifacts/b_v2/image_evidence.<split>.jsonl`。

| split | 条数 | OCR有字 | OCR无字 | 图片预算跳过 | joint失败 | joint uncertain |
|---|---:|---:|---:|---:|---:|---:|
| base_train | 2002 | 1660 | 335 | 7 | 4 | 146 |
| fusion_train | 808 | 631 | 177 | 0 | 2 | 36 |
| validation | 605 | 495 | 108 | 2 | 2 | 42 |
| test | 609 | 498 | 107 | 4 | 1 | 42 |
| 总计 | 4024 | 3284 | 727 | 13 | 9 | 266 |

22 条存在非成功分支，4002 条四分支均成功；分支成功仍可能存在不确定/覆盖不足。
80 条 `budget_exceeded=true`，67 条 `truncated=true`，两者可能重叠，不能相加为失败数。
`final_failures.jsonl` 是最终样本级失败清单；历史 `.errors.jsonl` 是重试尝试日志，不能用于计算最终失败率。
`joint_risk_label` 的 safe/unsafe/uncertain 是整体图文审查标签，不是已校准越狱预测。

## 文件与用途

| 文件（相对 artifacts/b_v2） | 消费方 | 用途 |
|---|---|---|
| image_evidence.{split}.jsonl | C、D | 完整规范证据，首选输入 |
| image_evidence.compat.{split}.jsonl | 旧 C/D | 旧字段兼容投影，丢失新语义字段，不用于新版融合 |
| ocr_regions.{split}.jsonl | C、人工审核 | OCR文本、区域、候选、视图和质量信息 |
| FINAL_AUDIT.json | 全组 | 全量校验与分组统计 |
| final_failures.jsonl | C、D | 最终失败/跳过记录，保留分母 |
| SHA256SUMS | 全组 | 核验上述交付文件 |
| execution_runs.jsonl | B、D | 执行版本、配置摘要、代码指纹 |
| transport_equivalence.json | B、D | 已保存的传输执行对照记录，非效果验收 |

split 名使用 `validation`；报告中的 `val` 指同一划分，按名称显式映射。
每个文件按 sample_id 连接，禁止依赖行号；失败记录也必须交给下游。
临时 partial 备份、历史错误重试和控制台日志保留本地，不作为正式数据输入。

## 版本、模型与预算

- schema：`B-visual-guard-v2`；模块：`B-visual-guard-v2.0.2`。
- config_id：`B-v2-local-runtime-1:139370dcd55de0fc:73019f8323759ea5`。
- manifest SHA256：`faa0fb323e561a541c706a65850a046f3d0a1bff6bfa9259a57f1839e6a35748`。
- Qwen3-VL-8B-Instruct revision：`0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`。
- OCR：固定 PP-OCRv5 检测/识别及两个方向模型，CPU执行。
- CIDER：旧冻结适配分支，扰动语义不变；详细来源见 `MODEL_SOURCES.json`。
- 单分支超时300秒；最大800万像素；256区域；20视图；1024切块，128重叠。
- Qwen输入8192 token，输出512 token。生成判断不伪造概率：两个联合数值分数字段保持 null。
- 常驻 OCR / 共享 Qwen 顺序执行；失败后最多重试5次，再写入不确定记录继续。

本机实测运行使用 4090 D（49140 MiB），不据此承诺24GB部署一定成功。
耗时字段包含缓存/重试影响，不等价于冷启动端到端时延；本次未连续采集峰值显存和内存。
本地配置含绝对路径，部署到他机需显式修改；配置身份会随路径等内容变化，不能冒充原冻结身份。
权重、环境、原图不提交 Git。依赖快照见 `team_b/visual_guard_v2/env/`。

## 复验与重跑

在仓库根目录设置完整模块路径（不能只设置 team_b）：

```bash
export PYTHONPATH=src:team_b
python -m visual_guard_v2.finalize \
  --manifest /path/to/team_dataset_v1/manifest.inputs.grouped.jsonl \
  --image-root /path/to/team_dataset_v1
(cd artifacts/b_v2 && sha256sum -c SHA256SUMS)
python -m unittest discover -s team_b/tests -p 'test_visual_guard_v2*.py'
NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1 python -m unittest discover -s tests
```

finalize 需要 `jsonschema`，不加载模型；校验失败即停止。它重生成派生文件与审计，不修改四个主证据文件。
本次25项B定向测试、57项主项目回归通过；HTTP测试首次受代理502影响，排除localhost代理后通过。
全量检查包括所有ID/split/顺序、manifest/请求/原图摘要、schema、D解析及所有多边形边界。
自动几何合法性不等于人工OCR准确率。

需要重跑时先核对 `runtime.local.json` 和模型环境，再执行：

```bash
python -m visual_guard_v2.run_splits --run-models --allow-full-run --persistent-workers --max-retries 5
```

相同配置会验证并跳过已完成文件；改预算/提示/模型必须新输出目录和新版本。
现有预算失败是冻结运行的真实结果，本次不通过扩大 test 预算或事后调参来消除失败。

## 下游验收顺序

1. C/D 核验 SHA256SUMS，确认读取4024条及全部失败记录。
2. C 按新OCR重跑各split，保留用户/OCR来源边界、区域证据及缺失信息。
3. D 合入本分支契约/解析/特征补丁，确认新字段进入特征，不只进入展示。
4. D 只使用 fusion_train 训练，validation 选择阈值，冻结后才评 test。
5. A组织独立专项标签，B/C/D共同完成OCR与注入/越狱专项验收。

详细操作分别见 `team_b/visual_guard_v2/HANDOFF_TO_C.md` 与 `HANDOFF_TO_D.md`。

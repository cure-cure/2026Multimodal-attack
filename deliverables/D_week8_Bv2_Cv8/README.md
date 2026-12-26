# D 第八周：B v2 + C v8 融合训练与冻结

本交付发布至 D 分支 `feature/d-week5-fusion`，供 A 评测 test。A 的评测交接见 `FOR_A.md`，运行 `Run_A_test.ps1`。同级 `D_week8_Bv2_Cv8_for_A.zip` 为独立交接包。

## 已完成

- C 原包 SHA-256：`cdeadb6e28145dd099e8b2575aadb36c65f104a799a5d95b1f90ea7983ccb08e`。11 项文件校验和通过；未加载 joblib，也未重新运行 Qwen。
- B 提交 `c24d9cf3dff7f1abb612ba50e42763264fb13fe0`，14 项文件校验和通过。
- C 四个划分 2002/808/605/609 条，共 4024 条，D 契约、来源绑定、版本及 OCR null 规则全部通过。
- C 提供的 808/605 清单通过跨划分分组、规范化请求和路径重复检查；组号、文字与 B 原始分组清单一致，标签与之前冻结的 A 输入逐条一致。没有读取 test 标签。
- `train-fusion-v2 --check-only` 返回 `inputs_ready`，随后正式训练 `full_v2` 与 `joint_guard`。
- 81 项单元/集成测试通过，包括新增的 A 评测程序对 v2 模式和拒判的兼容测试。

## 算法与边界

D 使用自己实现的带 L2 正则、类别平衡权重的逻辑回归，全批量梯度下降。缺失特征的填充值和缺失指示项只从 fusion_train 拟合；B/C 连续分数、联合审查、OCR 质量和状态等按冻结的特征顺序输入。

超参数沿用既定默认值：600 epochs、learning rate=0.2、L2=0.01。输入 fusion_train 808 条，其中 774 条具备可判定联合证据并参与梯度拟合；34 条不参与拟合，其 ID 和原分母保留在模型 `coverage` 中。validation 605 条中 563 条参与阈值选择，42 条拒判。

阈值按 validation 的 balanced accuracy 优先、F1 次优、再选最接近 0.5 的规则选取。主模式固定为 `full_v2`；`joint_guard` 是去除 C 文本特征后的对照，仍使用 B 的图文联合审查，不能称为纯图像检测。没有继承 C 的 0.27 作为 D 阈值，没有根据 test 预测分布改模型或规则。

冻结配置：`logistic-v2-bbf0259efa5748e4`。完整模型 SHA-256：`0972ae356ac1607dfa0203ed0682af968991f3efe46d75156e282a1c2e61d561`。

| 模式 | 阈值 | 验证可判定/总数 | F1 | Precision | Recall | FPR | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full_v2 | 0.41124801895252927 | 563/605 | 0.8207 | 0.9878 | 0.7019 | 0.0400 | 0.8310 |
| joint_guard | 0.3653535183717732 | 563/605 | 0.7912 | 0.9903 | 0.6587 | 0.0300 | 0.8144 |
| C user 基线，同一批 563 条，阈值 0.27 | 0.27 | 563/563 | 0.8150 | 0.9258 | 0.7279 | 0.2700 | 0.7289 |
| C user 基线，完整 605 条，阈值 0.27 | 0.27 | 605/605 | 0.8174 | 0.9315 | 0.7282 | 0.2673 | 0.7304 |

上述是用于选择阈值的验证集结果，且 C 的参数也曾用过该验证集，不能当作独立测试结论。完整融合相对同批 C 基线降低了误报，但召回下降；42 条拒判中实际为风险 41 条、正常 1 条。因此必须同时报告 93.06% 总覆盖率、风险类覆盖 463/504、正常类覆盖 100/101，不得将拒判补 0。全 605 条中 full_v2 实际答对 421 条，比例 69.59%；C 基线答对 441 条，比例 72.89%。不能据此宣称融合全面优于 C。

## 测试交接

先写出 `FROZEN.json` 和两份 `evaluation_frozen.*.json`，再运行无标签 test 推理。609 条编号完整保留：

| 模式 | 风险预测 | 正常预测 | 拒判 | 总数 |
| --- | ---: | ---: | ---: | ---: |
| full_v2 | 315 | 252 | 42 | 609 |
| joint_guard | 283 | 284 | 42 | 609 |

这里仅是预测计数，没有测试准确率、F1 或误报率。模型冻结后未修改；正式 test 指标由 A 使用其私有真值计算。

## 文件与复现

- `learned_fusion.v2.json`：冻结模型、权重、均值、缺失覆盖、输入摘要与上游身份。
- `FROZEN.json`：冻结时间、模型摘要、源代码摘要和训练来源；训练时的代码基线为 `cd09e5c`，本次发布包含新增脚本和评测兼容修改，准确的训练代码以 ZIP 内快照及冻结文件里的源文件哈希为准。
- `C_PREFLIGHT.json`、`B_PREFLIGHT.json`、`TRAIN_CHECK_ONLY.json`、`TEST_RESULTS.json`：真实检查记录。
- `VALIDATION_SUMMARY.json`：覆盖率、逐类覆盖及相同样本集合的基线比较。
- `predictions.validation.*.jsonl`：验证预测，不含真值。
- `predictions.test.*.jsonl`、`TEST_INFERENCE_ONLY.json`：冻结后的 test 预测与无标签计数。
- `RUN_COMMAND.json`：本地训练完整参数。仓库 `scripts/d_v8_preflight.py`、`scripts/d_freeze_v8.py` 可复跑到新的输出目录，不覆盖既有冻结结果。
- `SHA256SUMS.txt`、`verify_delivery.py`：整个交付的完整性校验。
- `source/`（ZIP 内）：训练时的准确代码快照、基线配置及测试；可与冻结文件里的 source_sha256 核对。

这是使用冻结 B/C 证据完成的离线融合训练与评测交接。C 原包没有提供 v8 provider 源码或 Qwen 完整权重，本次没有下载模型或验证 v8 在线 GPU 推理；原来的在线启动配置没有改成 v8。

冻结预测的 `warnings` 保留了基础引擎继承的“新版融合模型尚未训练或验证”占位提示。这条提示不适用于本次已配置的学习模型：请以 `decision_rule.status=configured_model`、`fusion_config_id`、冻结哈希及实际 `prediction` 为准。为保留原始冻结证据，本次发布未重写预测、分数或阈值。拒判行仍按 null 处理。

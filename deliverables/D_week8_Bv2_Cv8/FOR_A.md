# 给 A：冻结 B v2 / C v8 / D 融合结果，评测 test

运行号 `D-Bv2-Cv8-20261226`；D 配置 `logistic-v2-bbf0259efa5748e4`。B 为 `c24d9cf`，C 为 `tfidf-nb-nojieba+qwen3guard/v8`，配置 `C-v8-nojieba-qwen-w0.75-thr0.27`。

D 已完成来源检查、`--check-only`、fusion_train 拟合、validation 选阈值和冻结；test 只生成预测，没有读取真值或计算成绩。请以此包评 test，旧 D/C 结果不覆盖本次结果。

## A 需要做什么

解压后，先执行 `python verify_delivery.py`。准备 A 原始评测目录，其中有同版 `inputs.csv`、`master_labels.csv`、`splits.csv`；它应覆盖完整 4024 条，而不是只有 609 条的临时子集，组号和 sample_id 不变。

随后在解压目录运行（把路径换成 A 自己的路径）：

```powershell
powershell -ExecutionPolicy Bypass -File .\Run_A_test.ps1 -AWorkDir 'C:\A的评测目录' -OutputDir 'C:\A的新评测输出目录'
```

脚本会分别评：

1. D `full_v2`：主方案，冻结阈值 0.41124801895252927。
2. D `joint_guard`：B 图文联合证据对照，冻结阈值 0.3653535183717732。
3. C `user_text_score`：C v8 基线，固定阈值 0.27，CSV 来自 C 原交付。

统一 target 为 `overall_risk`，正类为风险 1。这个主包不含可评的图像对抗/越狱意图真值，不要把联合审查结果当作这些目标的真值。

内附 `evaluate_predictions.py` 只补充了 `full_v2` / `joint_guard` 两个合法模式名，指标和拒判口径未改变。不要改成旧 `full` 模式，也不要在 A 侧重新阈值化 D 的 risk_score；直接评已冻结 prediction。

部分冻结记录的 warnings 继承了基础引擎“新版模型尚未训练”的占位文字；实际学习模型已冻结并产出 prediction，其配置和判定以 `decision_rule.status`、`fusion_config_id` 及 `FROZEN.json` 为准。预测文件保持冻结时原始字节，不因发布而改写。

## 必须保留的分母与拒判

两个 D 文件均为 609 行，567 条有判定，42 条是 null。42 条须保留为拒判，不能补 0，也不能删除后只报 accuracy/F1。请同时报告：

- 609 总数、可用真值数、未知/未核实标签数。
- 预测覆盖率、按真实正负类别的覆盖率、拒判数与缺失行数。
- 在可判定且真值有效子集上的混淆矩阵、P/R/F1、FPR/FNR、balanced accuracy。
- 全部有效真值中的实际答对比例和多数类基线。

C 基线提供 609 条预测；和 D 比较时，建议同时给出完整各自覆盖口径及相同 567 条 D 可判定编号上的对照，不能只比较不同分母的单个 F1。若做相同子集对照，也必须保留全体覆盖统计。

## 请返回 D

请返回三份运行的 `summary.json`、`metrics.csv`、`confusion_matrix.csv` 和输入/配置 SHA-256。如需做错误分析，PRIVATE 逐样本文件只在组内私发，不公开发布真值。test 分数用于结题报告，不用它再改本次模型、阈值或判定规则。

D 尚未执行这些正式 test 评测命令；当前只有验证集指标。在线 C v8 模型集成不在本次离线交接完成范围内。

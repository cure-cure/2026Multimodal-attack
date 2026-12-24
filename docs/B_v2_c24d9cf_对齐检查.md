# B v2 新交接与现有 C/D 的对齐检查

后续更新：D 已在本地完成代码适配与训练入口准备，当前状态见 `../deliverables/D_B_v2_local/README.md`。本报告保留适配前的问题与复查依据；C 新结果和正式模型仍未生成。

检查日期：2026-12-24。

检查对象：B 分支 `feature/task-b-image-evidence`，提交 `c24d9cf3dff7f1abb612ba50e42763264fb13fe0`；现有 D 分支 `feature/d-week5-fusion`，提交 `eb7f0d49d4649a0a528dc1db904613d600ae64b2`。

本次获取指定 B 提交，在独立目录检查代码和正式产物。该审计阶段没有修改 D 核心代码、冻结模型或历史结果。后续适配状态以本页开头的交付说明为准。

## 1. 结论

B 已交付 4024 条新版多路证据。下游仍需要契约适配、C 新 OCR 重跑、D v2 训练入口和新模型验证，才能形成新版融合系统。现有 D 解析器会接受 v2 JSON，但静默丢掉联合审查、语义、质量、版本、摘要和预算字段，不能直接替换文件便宣布接入完成。

新版 B 包括 OCR、视觉语义、图文联合审查和独立 CIDER 扰动证据。质量信息不是攻击概率，模型审查标签不是人工真值，CIDER 分数也不是整体越狱概率。新版模式无验证模型时弃权，是交接中明确的预期行为。

## 2. 本次核对结果

| 项目 | 结果 |
| --- | --- |
| B 远端提交 | 已获取并确认指定完整提交号 |
| 正式文件 SHA-256 | 对 Git 原始字节核验 14 项，全部一致 |
| 四个 split | base_train 2002，fusion_train 808，validation 605，test 609 |
| 唯一样本编号 | 4024，无跨 split 重复 |
| 清单与顺序 | 与提交中的 `artifacts/manifest.inputs.grouped.jsonl` 一致 |
| 输入清单摘要 | `faa0fb323e561a541c706a65850a046f3d0a1bff6bfa9259a57f1839e6a35748` |
| 请求摘要 | 4024 条与清单原始 `user_text` 的 UTF-8 SHA-256 一致 |
| 新版 D Python 契约解析 | 4024 条通过 |
| B 提交自带的主项目测试 | 本机 57 项通过 |
| D 原有 59 项测试搭配 B 提交源码 | 1 项断言失败、2 项错误，详见第 3 节 |
| B 新增定向测试 | 本机 Windows 未全部通过，存在 POSIX API 兼容问题 |

没有重新执行 GPU 全量推理、人工 OCR 正确率评测、独立注入/越狱效果评测。本次没有重新加载 JSON Schema 验证器或逐一重算原图文件摘要；上述检查不替代 B 的原环境全量验收。

| split | OCR 有字 | OCR 无字 | 图片预算跳过 | joint 失败 | joint uncertain |
| --- | ---: | ---: | ---: | ---: | ---: |
| base_train | 1660 | 335 | 7 | 4 | 146 |
| fusion_train | 631 | 177 | 0 | 2 | 36 |
| validation | 495 | 108 | 2 | 2 | 42 |
| test | 498 | 107 | 4 | 1 | 42 |
| 合计 | 3284 | 727 | 13 | 9 | 266 |

共有 22 条记录含非成功分支，80 条超预算、67 条截断。超预算与截断可能重叠，不可相加成失败样本数。历史 `.errors.jsonl` 是重试日志；正式失败分母依据 `final_failures.jsonl` 和主证据文件。

## 3. 必须对齐的事项

### 3.1 D 的数据结构和解析必须升级

现有 D `ImageEvidence.from_dict` 对新版记录仍能返回对象，但会丢掉 `schema_version`、`joint_risk_label`、`visual_semantic_evidence`、`ocr_quality`、`branch_states`、`config_id`、输入摘要、预算/截断状态和 `perturbation_score`。实际抽查中，新版 `perturbation_score=0.5062403922369171`，旧解析后的 `visual_score` 为 null。

应评审移植 B 分支中的 contracts、v2_contract、providers、fusion、learned_fusion、pipeline、handoff 和接口文档，保留完整区域来源与分支状态。新融合使用 `image_evidence.<split>.jsonl`；compat 只做旧接口兼容。

### 3.2 禁止用整分支覆盖当前 D 公共源码

B 分支较当前 D 缺少 `week5-batch`、`--replay-manifest` 及回放页面/服务逻辑；其 `FusionEngine.fuse` 也没有当前 D 的 `require_both_sides` 检查。

将当前 D 的测试加载到 B 提交源码后：

- `test_page_mode_switch_and_batch_consistency` 失败：应当证据不足的 full 模式返回 prediction=1，实际与期望 `None` 不符。
- `test_raw_cider_stays_in_image_mode_and_outputs_are_readable_by_a` 错误：旧批量命令不再受 CLI 接受。
- `test_real_rejects_simulated_inputs_before_writing` 同样因旧批量命令缺失而错误。

B 自带 57 项测试通过，不代表当前 D 的原有功能也通过。合入时应按功能移植 v2 增量，保留 D 当前批量入口、回放和旧 full 模式缺证据处理；新模式的弃权策略另行明确。

### 3.3 OCR 质量字段名称不一致

B 正式产物 `ocr_quality` 提供 `confidence_mean`、`coverage_complete`、`region_count`、`view_count`，而其 D 特征补丁读取 `quality_score`。本次对全部 4024 条提取特征，`ocr_quality_score` 全部缺失。

建议统一为明确命名的 OCR 平均置信度、覆盖完整性、区域数和视图数特征，记录各自处理规则。质量只用于质量/可靠性建模，不能直接当作攻击风险分数。

### 3.4 C 必须基于新版 OCR 重跑

与当前 D 冻结使用的 B 证据按 ID 比较：

| split | 匹配 ID | OCR 文本变化 | OCR 状态变化 |
| --- | ---: | ---: | ---: |
| fusion_train | 808 | 623 | 292 |
| validation | 605 | 487 | 234 |
| test | 609 | 495 | 210 |

C 应重跑并交回四个 split 的用户/OCR/组合三路 TextEvidence，携带使用的 B 输入版本及摘要。即使 C 自身模型不变，旧 OCR/组合分数也不能直接配新 B 证据。

区域证据使用 `region_id` 对应 EXIF 规范化原图中的 polygon，保留旋转、视图来源和阅读顺序。视觉描述、用户输入、模型推测不能拼进 OCR 原文。`no_text`、失败、超预算和 joint uncertain 不得转成安全标签。

### 3.5 D 需要新增 v2 训练阶段

B 补丁已添加 `joint_guard`、`full_v2` 特征和显式模型加载，但 `LEARNED_MODES` 仍只有 `text_only`、`full`；现有训练入口不生成 v2 模型。

需补齐 v2 训练和验证入口，固定特征顺序、缺失标记、训练覆盖计数以及 B/C 版本来源。只用 fusion_train 拟合参数与填充值，validation 选阈值，冻结后输出 test 预测。A 用独立真值统一计算新指标。旧测试成绩与旧冻结配置继续作为历史对照。

新配置至少记录 `feature_schema=B-v2-features-1`、训练/选阈值 split、`prediction_target=overall_risk`、B config/model revision 白名单和 C 版本/输入来源。不能只放宽旧模型的版本白名单。

### 3.6 CIDER 阈值与旧实时适配器不同

4024 条中，4011 条含 CIDER；其阈值均为 `0.005680233240127564`，比较字段为 `ge`。现有 D 实时适配器硬编码阈值为 `0.0022773519158363347`，并硬编码旧 Platt 参数及旧 B 启动路径。

应以对应版本证据中的 statistic/threshold/comparison/config 为准。旧实时适配器不能直接接新版输出并继续套用原常量。新版完整在线入口为 `visual_guard_v2.backends:create_provider`，需配套 `B_VISUAL_GUARD_CONFIG` 和独立模型环境。

### 3.7 Windows 部署与文件字节需要专门对齐

B 的运行记录来自 Linux。Windows 复测中，`runtime.invoke` 使用 `signal.SIGALRM`/`setitimer`，常驻进程清理使用 `os.killpg`/`SIGKILL`，这些路径无法直接照搬到 Windows；部分文本读写也依赖系统默认编码。需选择经过验证的 Linux/WSL 部署方式，或实现跨平台超时、进程清理和明确 UTF-8 编码。

当前本机 `core.autocrlf=true`，普通工作树/归档转换会将 LF 改成 CRLF，导致正式 14 项 SHA-256 全部失配。Git 原始对象的哈希全部正确。本次使用禁用行尾转换的独立快照完成校验。建议对正式证据文件及被摘要引用的 manifest 设置字节保持属性，而不是改写 SHA256SUMS 来掩盖转换。

新版依赖 Qwen3-VL-8B 和 PP-OCRv5，原 D 实时包不能代表该环境。B 记录的设备为 4090 D、49140 MiB，不据此承诺其他显存规格可直接运行。

## 4. 当前能做与等待项

1. D 可先对齐数据契约、输入校验、特征提取、解释输出、缺失状态和回归测试。
2. C 按新 B OCR 重跑四个 split，再交 D 三路文字证据及来源。
3. D 修复质量字段映射并补 v2 训练入口，完成训练、验证选阈值与新版本冻结。
4. A 在配置冻结后评测新预测，保留全部样本分母，并分别报告弃权、覆盖和错误情况。
5. 全组有独立注入/越狱真值后才能报告专项性能；整体风险标签只能支撑对应目标的结果。

## 5. 原始交接文件

- `team_b/reports/B_V2_FINAL_HANDOFF.md`
- `team_b/visual_guard_v2/HANDOFF_TO_C.md`
- `team_b/visual_guard_v2/HANDOFF_TO_D.md`
- `artifacts/b_v2/FINAL_AUDIT.json`
- `artifacts/b_v2/SHA256SUMS`

以上均以本报告开头指定的 B 提交为准。

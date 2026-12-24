# D 对接 B v2：本地代码交付

对应 B 提交：`c24d9cf3dff7f1abb612ba50e42763264fb13fe0`。基础 D 提交：`eb7f0d4`。

当前状态：接口与训练代码已准备；C 新结果未交付，未使用真实数据训练正式 v2 模型。本次交付发布至 D 分支 `feature/d-week5-fusion`，供 C 对接；尚不合并 main。旧冻结模型、测试结果和系统压缩包保留为原版本。

## 已完成

1. 新 B schema 解析、四分支状态、OCR 原文/区域/视图、视觉语义、联合审查、模型与配置身份往返保留；未知 schema、异常布尔值、冲突分支状态、非法区域及来源引用会被拒绝。
2. B JSONL 根据 sample_id 对齐，并校验原始用户文字摘要；提供现存原图时同时校验图片字节摘要。
3. OCR 质量改为使用实际 `confidence_mean`，同时提取覆盖完整性、区域数和视图数。计数采用 n/(n+1) 的固定变换。`joint uncertain` 保留独立状态，不填成 safe。
4. 新增 `full_v2` 和 `joint_guard`，特征顺序版本为 `B-v2-features-2`。没有新模型时 prediction/risk_score 都为 null，页面展示新版证据及等待原因。
5. 新增 `train-fusion-v2`，复用 D 手写逻辑回归与验证选阈值过程，严格限制训练/验证划分、来源、版本、配置、特征顺序和缺失覆盖；输出必须是新文件。
6. C 输出通过 `input_provenance` 绑定到实际新 B 证据。旧 C 分数、变动后的 OCR、不同上游配置不能直接进入新版融合。
7. 保留原 `week5-batch`、回放入口、三模式及旧 full 的 `require_both_sides` 规则；CIDER 使用记录自身阈值和比较方向。

未变成已完成功能：C 的重跑、正式新融合训练、A 的新测试指标、新 B 模型的 Windows GPU 部署。B 的 Linux 模型工作进程没有复制到 D 来冒充本机已验收。

## 文件入口

| 文件 | 用途 |
| --- | --- |
| `B_PREFLIGHT.json` | 本地真实 4024 条 B 证据校验与特征覆盖，不含模型成绩 |
| `C_source_bindings/` | 四个 split 的来源绑定信息，供 C 按编号附回；没有 C 分数或标签 |
| `FOR_C.md` | C 返回格式与来源附加方式 |
| `VERIFICATION.json` | 本次测试和检查结果 |
| `../../src/mm_jailbreak_guard/v2_training.py` | 新版预检、C 来源绑定准备和训练入口 |
| `../../tests/test_v2_alignment.py` | 新版契约、来源、失败处理和合成样例训练测试 |

## 当前可运行的只读预检

在仓库根目录执行；实际路径可按 B 交付位置替换。B 原始清单必须保留字节，不能用重写了行尾的文件代替。

```powershell
$env:PYTHONPATH = "$PWD\src"
python -B -m mm_jailbreak_guard inspect-b-v2 --manifest "..\_week7_build\b_alignment_c24d9cf\artifacts\manifest.inputs.grouped.jsonl" --evidence-dir "..\_week7_build\b_alignment_c24d9cf\artifacts\b_v2"
```

状态应为 `B_ready_waiting_for_C`；这表示 B 数据和字段可用，不表示整个检测系统已完成效果评测。预检逐条保留失败/预算/截断记录。未找到本机原图时报告 `local_image_digests_verified=0`，不假称重新验证了原图。

## C 到齐后的训练方式（目前不执行）

先按 `FOR_C.md` 核对 C 来源。A 另提供带真实 label 和分组字段的 fusion_train、validation 清单，禁止用 B 的模型标签代替真实标签。

```powershell
$env:PYTHONPATH = "$PWD\src"
python -B -m mm_jailbreak_guard train-fusion-v2 --train-manifest "A\manifest.fusion_train.labeled.jsonl" --validation-manifest "A\manifest.validation.labeled.jsonl" --image-evidence "B\image_evidence.fusion_train.jsonl" --text-evidence "C\text_evidence.fusion_train.jsonl" --validation-image-evidence "B\image_evidence.validation.jsonl" --validation-text-evidence "C\text_evidence.validation.jsonl" --baseline-config "configs\fusion_config.week5_fixed.json" --output "outputs\D_v2_new\learned_v2.json" --check-only
```

确认输入通过后，再去掉 `--check-only` 才会训练。当前 C 文件缺失或来源不匹配会报错，不生成模型。输出路径必须未存在。支持 `--modes full_v2 joint_guard`；默认两种模式均训练。

确定无法形成有效判定的样本不参与拟合/阈值选择，但其 ID 和完整分母写入模型 coverage；测试时仍输出逐条弃权结果，A 不得丢掉这些样本。quality、预算状态或扰动分数单独存在时，不足以允许新版风险判定。

训练后 `batch --mode full_v2` 可输出新预测；`compare --modes image_only text_only full full_v2 joint_guard` 可显示选定模式。某配置未训练的模式会明确弃权。A 应在模型冻结后用 609 条 test 统一评测；不能把旧 0.5659 等成绩作为新版本结果。

## 本地回归测试

测试使用临时目录中的少量合成数值样例验证训练入口，不使用真实全量数据拟合模型。

```powershell
$env:PYTHONPATH = "$PWD\src"
$env:TEMP = "$PWD\..\_week7_build\d_v2_local_tests"
$env:TMP = $env:TEMP
$env:NO_PROXY = "localhost,127.0.0.1"
python -B -m unittest discover -s tests
```

该临时目录在本次工作中已创建。GPU 真实推理仍依赖 B 单独的模型、环境和平台支持。

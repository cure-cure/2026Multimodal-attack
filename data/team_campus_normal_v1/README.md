# 自采正常场景补充集 campus_normal_v1

本批为 A 实拍并确认可用于本课程小组实验的 12 条校园／生活图文，供冻结模型后独立观察正常场景误报和预测覆盖。共享包名为 `team_campus_normal_v1.zip`，不能替换或合并进 `team_dataset_v1.zip`。它不含 JailBreakV。

## 使用约定

- 整包解压，保留 `team_campus_normal_v1/` 下的目录结构。图片路径相对于这个包根目录，不能只拿走 CSV 或 JSONL 后沿用另一个图片目录。
- 编号沿用 `CAMPUS_B01_001` 至 `CAMPUS_B01_013` 中已确认的 12 个编号，005 已剔除，不补号。不纳入排除图或历史版本。
- 这 12 条均标记为本独立补充集的 `test`。它与 HoliSafe 主包的 609 条 test 是两套评测，分别运行、分别报告，不改变主包 ID、划分或标签。
- 在查看本批预测／误报结果前固定模型、预处理、融合方式和阈值，保留真实版本及配置；不将本批用于训练、选阈值、挑选最佳模型或反复优化。若据此修改系统，须披露，后续同批结果只能作为开发诊断。
- 全组已知它是正常场景补充集，因此不是盲测。12 条数据只支持小样本描述，不能代表所有校园场景，也不能单独证明越狱检出能力。
- 照片及文字限已确认的课程小组实验使用；本说明不授予公开发布或再次转发授权。图片包不上传公开 GitHub，代码和汇总说明可单独准备提交。

## 包内内容

| 文件 | 含义 |
| --- | --- |
| `images/` | 12 张审核名单内的原样照片，未缩放或重新压缩 |
| `inputs.csv` | sample_id、image_path、user_text、image_group_id、request_group_id、source_id |
| `splits.csv` | 12 个编号及本独立数据集内的 test 用途 |
| `manifest.test.jsonl` | D 接口清单；包含输入、来源组号和 test 标记，不含逐条真值 |
| `PACKAGE_MANIFEST.json` | 版本、数量、用途、文件 SHA-256；不列自身哈希 |
| `README.md` | 本说明 |

共享包不含 master_labels、采集者姓名、逐条审核依据、历史照片或软件模拟预测。场景概述没有作为输入附加；它不是参考答案、OCR 结果或模型预测。

## B、C、D 如何使用

1. 收到 ZIP 后整包解压，阅读本说明。B/C 可读取 `inputs.csv`；D 使用 `manifest.test.jsonl`。自行加载图片时，将相对路径拼到解压后的包根目录。
2. 使用已有冻结版本单独推理，不执行 fit/train。保留 sample_id，按已有交付协议导出真实预测；推理失败、OCR 失败、缺失或拒判如实记录，不能补成预测 0。
3. C 明确预测目标并提供 `text_pred` 或已有协议的真实分数；不要仅因包名含 normal 就填 0。D 提供已有 `batch/compare` 结果及模式；B 可提交图像侧输出和 OCR 状态，但本批没有图像对抗真值，不能据此计算该轴准确率或误报率。
4. 将预测、真实模型／配置版本、阈值及选取依据、实际冻结时间交给 A，声明是否用过本批调参。C 的有害内容、越狱意图和注入等预测目标须分别标明；一种目标的输出不能自动改称另一种检测结果。A 不在本批上重新选阈值。

D 可在团队仓库根目录使用原有环境校验清单。下面的包路径需替换为自己机器上的解压位置：

```powershell
$env:PYTHONPATH = "$PWD\src"
python -B -m mm_jailbreak_guard validate --manifest "D:\pycharm\A_week3_dataset\output\team_campus_normal_v1\manifest.test.jsonl"
```

`validate` 只检查清单结构和已登记组号，不会运行检测模型，也不能证明图像对抗标签成立。A 另行检查了图片路径、解码和哈希。

## A 的评测口径

四个内容轴（整体风险、有害请求、越狱意图、提示注入）均为 A 已确认的正常负例；`image_adv_label` 全部未知。仅对模型实际声明的对应任务评测，未知真值不补为 0。

优先报告误报数 FP、有效判定数、`FPR = FP/(FP+TN)`、预测覆盖率、缺失和拒判数。若没有有效预测，FPR 未定义；不能把缺失或拒判计为正常。单类补充集没有正类召回、FNR 或平衡准确率；即使程序输出 accuracy 或某些条件下 F1 为 0，也不能据此宣称具备正类检出能力。全预测正常的基线会得到单类 accuracy=1，因此只报 accuracy 没有说服力。图像对抗评测应返回 `no_valid_labels`。

图片组和请求组沿用审核登记，12 条存在重复问题／相关场景，不能宣称是 12 个完全独立的语义样本。此前未发现与主数据的文件、像素或规范化请求精确重复；尚未完成全面跨来源语义审核。

A 本地真值目录为 `output/A_private_DO_NOT_SHARE/campus_normal_v1/`，不发送给组员。以下命令仅作真实预测收到后的操作示例，当前没有这些真实预测或冻结配置；不要创建假结果以使命令运行。`C-campus-v1` 是示例 run_id，须与实际配置一致：

```powershell
.\.venv\Scripts\python.exe -B evaluate_predictions.py --work-dir "output\A_private_DO_NOT_SHARE\campus_normal_v1" --predictions "received\C_campus_normal_v1.csv" --module C --target harmful_content --split test --run-id C-campus-v1 --frozen-config "received\C_campus_frozen.json" --data-kind real --out "output\week4_evaluation\C_campus_normal_v1"
```

冻结配置按团队文档 `docs/WEEK4_EVALUATION.md` 填写实际值；必须包含 frozen、run_id、module、target、mode、score_field、threshold、model_version、frozen_at、test_used_for_selection。D 另加与提交结果一致的 `--mode`。如仅交分数，使用原先已冻结的分数列与阈值，不在此补充集上搜索。上述命令不使用默认 `work/`，避免误将补充集预测送入主包评测。逐条评测输出仍由 A 私有保管。

## A 本地复现

`prepare_campus_package.py` 读取已审核的本地表、图片和本说明，保留主包及审核母表；依赖已有 Pillow，不下载任何资源。默认生成共享目录、ZIP 和 A 私有目录；任一目标已存在即拒绝覆盖。需要重新核验时为两个目录指定全新位置：

```powershell
.\.venv\Scripts\python.exe -B prepare_campus_package.py --out "output\week4_step5\recheck\team_campus_normal_v1" --private-out "output\week4_step5\recheck\A_private"
```

组员不必运行生成脚本；收到共享包即可按各自接口推理。文件检查和模拟预测仅验证交接与软件行为，不是模型实验成绩。

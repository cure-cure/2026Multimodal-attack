# D 第七周交付（2026-11-29）

本目录提供第七周代码、展示材料、A 的冻结主测试指标和实际接口检查记录。完整实时系统压缩包 `D_week7_full_live_package.zip` 由文件持有人另行提供，不纳入 Git；大型 B GPU 权重与环境同样不纳入仓库。本次更新发布至 `feature/d-week5-fusion`，不修改 `main`。

## 文件入口

| 文件 | 用途 |
| --- | --- |
| `D_week7_中期系统展示_已填A指标.pptx` | 已填 A 主测试指标的 6 页展示材料，优先使用 |
| `D_A_RESULTS_BRIEFING.md` | 主测试结果、指标归因和演示口径 |
| `FINAL_TEST_RESULTS_FROM_A.csv` | 609 条冻结主测试对应的四组指标 |
| `A_主测试对照图.png` | A 提供的主测试对照图 |
| `D_week7_system_package.zip` | 约 2.1 MB 的冻结证据回放包，解压即可运行 |
| `../D_week7_live_local/` | 实时链路代码、启动与打包脚本、6 项接口复测记录 |
| `DEMO_REHEARSAL.md` | 演示流程与问答 |
| `demo_backup.html`、`DEMO_BACKUP.md` | 离线演示备用材料 |
| `RECOVERY_ACCEPTANCE.md` | 恢复验收记录，以其最新日期更新为准 |
| `SHA256SUMS.txt` | 本目录交付物校验值，含另传实时包的校验值 |

`D_week7_中期系统展示模板.pptx`、`FINAL_RESULTS_PLACEHOLDER.csv` 为历史模板，最终数值使用上表中已填 A 指标的版本。`WEEK7_DELIVERY_STATUS.md`、`RECOVERY_ACCEPTANCE.md` 和实时目录的 `LIVE_MODE.md` 保留了阶段性记录；较早的“尚未接通实时链路”“等待 A 指标”“尚未推送”不代表本次交付状态。以本页、`D_A_RESULTS_BRIEFING.md` 和 `../D_week7_live_local/integration_retest/summary.json` 为当前入口。

## 冻结回放演示

解压 `D_week7_system_package.zip`，进入 `D_week7_system` 目录，在安装 Python 3.10+ 的 Windows PowerShell 中运行：

```powershell
powershell -ExecutionPolicy Bypass -File start_demo.ps1
```

浏览器打开 `http://127.0.0.1:8000/`。回放使用已冻结的真实证据，不对新图文重新推理。样例编号：`S0259059B680F`、`S03CEC96B0D85`。

## 完整实时演示（压缩包另传）

取得 `D_week7_full_live_package.zip` 后解压，按包内 README 运行 `live/start_full_live.ps1`。包中包含 D 系统、B OCR 权重、C v3 模型和补充依赖；接收方仍需准备 B CIDER 的大型权重、GPU Python 环境及主 Python 依赖。仅克隆本仓库不能独立启动完整实时链路。本机原有配套目录齐全时，也可使用 `../D_week7_live_local/start_full_live.ps1`。

另传文件：`D_week7_full_live_package.zip`，215528597 字节，SHA-256：

```text
eaa90e4fffb6106cc511a9fa5c7835ee69ad6658bac7531ed9092ef97a9ed576
```

保存的接口实测覆盖真实图文、无 OCR 文字、中文与 emoji、完整模式缺图、损坏图片、审计日志，共 6 项通过。另有独立解压后的 HTTP 验收记录。真实图文单次请求约 40–42 秒；新实时链路尚无对应的 609 条主测试准确率，不能将冻结版本指标写成实时版本成绩。

本周没有重新训练、调整冻结阈值或改动冻结预测。课程知识对应的课件页码仍待核验。

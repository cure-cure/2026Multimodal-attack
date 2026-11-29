**2026-11-29 A 指标交接更新：**`AC补充` 已提供 609 条冻结主测试指标与对照图。D 的四行结果已填入 `FINAL_TEST_RESULTS_FROM_A.csv`，演示口径见 `D_A_RESULTS_BRIEFING.md`。本页较早的‘待 A 指标’和‘实时链路未接入’段落为历史状态；新增实时链路尚无对应主测试准确率。

2026-11-29 接口复测更新：6 项实际接口及日志检查全部通过，详见 ../D_week7_live_local/integration_retest/summary.json。压缩包已包含本地启动路径与 UTF-8 修复；当前大小 215528597 字节，SHA-256 为 eaa90e4fffb6106cc511a9fa5c7835ee69ad6658bac7531ed9092ef97a9ed576。下文更早的压缩包大小和哈希属于历史版本。

**2026-11-29 A 指标交接更新：**`AC补充` 已提供 609 条冻结主测试指标与对照图。D 的四行结果已填入 `FINAL_TEST_RESULTS_FROM_A.csv`，演示口径见 `D_A_RESULTS_BRIEFING.md`。本页较早的‘待 A 指标’和‘实时链路未接入’段落为历史状态；新增实时链路尚无对应主测试准确率。

# D 第七周系统恢复与本地验收（2026-11-29）

## 交付

- `D_week7_system_package.zip`：冻结证据回放版，约 2.1 MB，可无 B/C 大模型用于演示。
- `D_week7_full_live_package.zip`：完整实时版，215,528,429 字节，SHA-256 `9bcf2f438058e98b6975827e96b9855f2374ca79bfd4952792a85dda0feec9f0`。包含 D 系统、B OCR 权重、C v3 权重、相关补充依赖与哈希清单；B CIDER 的约 5 GB LLaVA 权重及 GPU Python 环境仍须外部提供，具体见包内 README。
- 本地实现与打包脚本位于 `../D_week7_live_local/`，未上传 GitHub。

## 从新解压目录验收

在 `_week7_build/recovery_verify_final` 新解压目录中核验清单：1002/1002 个文件哈希一致。启动 `live/start_full_live.ps1 -Port 8816` 后，状态接口 B、C、D 均 available。用 B 校园图片及 `Please describe the book` 上传至 `/api/detect`：OCR success、B 图像分数 `0.13398632996431703`、C 可用、固定融合风险分数 `0.38279525777373513`、判定 `normal`、请求耗时约 41.8 秒。包重建前的完整单条 HTTP 与批量 `full` 模式对同一图文样本得到逐位一致的风险分数和标签。纯文字 `text_only` 的单条与批量均为 `risk`、分数 1.0。

曾发现首次打包遗漏 OCR 临时空目录：已改为运行时创建，重新打包、全新解压和实际 HTTP 上传复验通过。使用固定融合配置 `D-week5-fixed-v1`；学习型融合只允许冻结 B 版本，不把新 B 实时实现冒充旧版本。

## 演示顺序

1. 先运行包内启动脚本、检查 `/api/status` 的 B/C/D available。
2. 上传正常校园图片和文字，展示 B 视觉分数、OCR 区域与文字、C 三类分数、D 融合结论及日志。
3. 单独输入可疑文字并选 `text_only`，展示 `risk`；再展示预先保存的真实请求输出作为演示备用。实时图文请求约 42 秒，请预留等待时间。
4. 若现场没有外部 B GPU 资源，使用冻结回放包说明其为回放，不称作实时。A 的最终指标图表待 A 交付后再按原计划汇入展示材料。

本次仅在本地修改和验证，未提交、未推送。真实新图准确率和响应时间尚未经过系统性评测，不作为已完成的指标宣称。


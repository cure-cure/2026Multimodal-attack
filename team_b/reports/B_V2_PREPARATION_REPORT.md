# B v2 修正交付记录
本文件记录准备阶段；实际全量运行和最终验收以 [B_V2_FINAL_HANDOFF.md](B_V2_FINAL_HANDOFF.md) 为准。


本文件为历史准备记录；实际完成状态以 [最终交付报告](B_V2_FINAL_HANDOFF.md) 为准。


本报告替代此前“接口准备已基本完成”的过度表述。
范围：代码修复、实际运行入口、必要模型/依赖准备；没有执行 GPU 推理、
4,024 条运行、D 训练、阈值校准或最终性能评估。

## 已修复

1. 在线 analyze 接受 DetectionRequest，返回主流程 ImageEvidence。
2. OCR、语义、图文联合、CIDER 独立调用；一个分支失败不跳过其他分支。
3. 全图四方向与局部切块实际接入 OCR 流程；坐标回映射、候选来源、
   去重后主文本、EXIF、预算和超时均进入输出。
4. 默认 JSONL 接入识别 v2、保留元数据并核对输入摘要；
   未知 schema、重复编号、请求错配和无效状态被拒绝。
5. 删除新模式的临时固定权重，不再把 OCR 质量直接加入风险。
   D 提取新增语义/联合/质量/扰动/失败特征；
   没有已验证 v2 模型时明确弃权。
6. learned_fusion 支持显式 v2 特征顺序及配置/revision 约束，
   不改现有学习配置，不训练新的 D 模型。
7. 实际 PaddleOCR / Qwen / 旧 CIDER 子进程适配与离线缓存已实现。
   Qwen 生成结果不伪造原始概率；CIDER 仅复用既有冻结扰动校准。

## 模型与环境

- Qwen 固定 revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b：
  四个分片及索引、tokenizer、图像预处理配置已下载，约 17.53 GB。
- 四个 OCR 模型 tar 已下载并解压。
- CIDER 采用 run_b_lite.py：LLaVA 第一分片是有意选择的检测组件，
  不需要补齐未使用的解码器分片。
- 大权重位于仓库外。来源/逐文件大小/源 etag 见
  ../visual_guard_v2/MODEL_SOURCES.json；不声称完成了重复全量哈希。
- 新环境：项目根 .venv-b-ocr / .venv-b-vlm；旧 CIDER 环境不修改。
  安装日志 /tmp/b-v2-ocr-install.log 和 /tmp/b-v2-vlm-install.log。
  环境验收以 prepare --check-imports 的实际结果为准，GPU 兼容性需开机检查。

## 轻量检查

- 44 项定向 CPU 单元测试通过：旧契约/融合、v2 接口/序列化、
  四方向去重、失败隔离、缺图坏图、摘要错配、超时和配置守卫。
- dry run 读取原始分组 manifest：base_train=2002、fusion_train=808、
  validation=605、test=609；不修改 A 数据或 split。
- Python 语法和 git diff --check 在收尾时执行；不跑无关全仓测试。
- 测试使用小型合成 fixture；不代表真实 OCR/VLM 效果或模型复现完成。

## 修改文件

B：visual_guard_v2/{core,runtime,backends,worker,prepare,__main__,run_splits}.py，
schema、依赖文件、来源清单、README 与 C/D 交接说明；
team_b/tests/test_visual_guard_v2*.py。

D：contracts.py、v2_contract.py、providers.py、fusion.py、
learned_fusion.py、pipeline.py、handoff.py。

文档：docs/INTERFACE_SPEC.md、team_b/README.md、本报告。

## GPU 后续

直接使用 ../visual_guard_v2/README.md 的环境检查、单图和四 split 命令。
先确认单图四个分支成功，再启动显式全量导出。
失败会保留错误记录并停止，断点只续接成功前缀；成功分支缓存可复用。
保守子进程路径逐样本加载模型，优先限制峰值显存，未作吞吐优化承诺。

C 读取去重 OCR 及完整位置/候选来源；D 在新模型验证前不输出最终越狱结论。
“开启 GPU 可运行证据导出”不等于“已证明越狱检测有效”。

# D 交接：可读取、可提取特征，未经验证不自动判定
## 全量交付与接入

完整结果和验收见 [B_V2_FINAL_HANDOFF.md](../reports/B_V2_FINAL_HANDOFF.md)。先核验 `artifacts/b_v2/SHA256SUMS`，再读取四个 `image_evidence.<split>.jsonl`，共 4024 条；新版融合使用完整 v2 文件，compat 只用于旧接口，历史错误日志和 partial 备份不用于训练。

本分支的 D 适配涉及 contracts、v2_contract、providers、fusion、learned_fusion、pipeline、handoff 和接口文档，需成组评审合入。实际请求使用 JsonlImageProvider 核对请求/图片摘要；C 重跑后按 `sample_id` 连接 A/B/C，`fusion_train` 训练，`validation` 选阈值，冻结后评估 `test`。

22 条非成功分支和 80 条超预算记录必须保留缺失/覆盖信息，`joint uncertain` 不能当 safe。新融合模型必须返回训练来源、特征顺序、B/C 版本白名单、阈值和失败处理；没有独立注入/越狱标签时不得宣称越狱检测效果。


## 全量交付与D操作步骤

完整结果和验收见 [最终交付报告](../reports/B_V2_FINAL_HANDOFF.md)。
先核验artifacts/b_v2/SHA256SUMS，再读取四个image_evidence.<split>.jsonl，共4024条。
新版融合使用完整v2；compat仅用于旧接口。不要使用历史errors日志或partial备份训练。
本分支D补丁包括contracts/v2_contract/providers/fusion/learned_fusion/pipeline/handoff
及docs/INTERFACE_SPEC.md，需成组评审合入；未自动覆盖main，合入保留其他成员修改。

离线可用ImageEvidence.from_dict解析；实际请求使用JsonlImageProvider核对请求/图片摘要。
在线需PYTHONPATH=src:team_b和B_VISUAL_GUARD_CONFIG；factory为
visual_guard_v2.backends:create_provider，权重和独立环境另备。
C重跑后按ID连接A/B/C，调用build_feature_vector(request,image,text)，保存特征顺序/缺失掩码。
仅fusion_train拟合参数与填充值，validation选阈值，冻结后评test；不以整体风险标签评越狱。
22条非成功分支、80条超预算记录保留缺失/覆盖信息，joint uncertain不能当safe。
返回训练代码、融合模型、配置、特征顺序、B/C版本白名单、阈值与失败处理报告。

验收需覆盖新字段往返保持、区域引用、摘要错配、缺C/部分B失败/全部失败、未知schema、
版本不匹配；改变联合标签应改变对应特征；无验证新模型应弃权。
25项B测试和57项项目测试通过，不替代新融合模型效果验证。


默认 JsonlImageProvider 与在线 provider 均返回 ImageEvidence。
v2_contract 校验版本、状态与证据一致性、区域及布尔值；未知 schema 拒绝。
JSONL 读取核对 request_sha256；提供现存图片时同时核对 image_sha256。

joint_guard / full_v2 提取：OCR 质量、语义类型指示、
联合审查标签/注入候选、可选原始分数/校准分数、独立扰动分数、
各分支失败、无文字、超预算、截断及不确定状态。
模型/config/schema 版本与摘要进入预测记录；完整语义证据进入 decision_rule。
这些诊断特征不是默认加权风险分数。

删除了先前临时写入的新模式固定权重。没有经过验证的 v2 模型时，
prediction / risk_score 均为 null，label_name 为 insufficient_evidence。
质量更高不再直接抬高攻击概率；CIDER 分数不解释为越狱概率。
旧 full/image_only 和旧配置不改；旧模式遇到 v2 会说明新语义/联合证据未参与判定。

learned_fusion 已支持显式加载 joint_guard/full_v2 模型，但没有训练或生成此类模型。
新增模型必须提供准确特征顺序、训练覆盖计数和 v2_provenance：
feature_schema=B-v2-features-1，training_split=fusion_train，
selection_split=validation，prediction_target=overall_risk，
B_config_ids 和 B_model_revisions 白名单。版本/配置不匹配时弃权。
现有训练入口仍只训练旧模式；未来 v2 训练是独立阶段，不能使用 test 调参，
也不能把 A 的未知越狱标签或整体有害标签擅自当作越狱负例/真值。

因此：可以在 GPU 上导出真实 B 证据，不意味着已得到最终越狱检测性能结论。

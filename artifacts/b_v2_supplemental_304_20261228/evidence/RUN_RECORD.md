# B v2 304 行盲化补充运行记录

- 输入包：B_304rows_jailbreakv_ext_20261228.zip
- 输入 manifest SHA-256：0a5b3426171476b88eac9b586e8dcc886b3b0772577423f5ea0272e2644a2c9a
- 冻结代码提交：c24d9cf3dff7f1abb612ba50e42763264fb13fe0
- B 模块版本：B-visual-guard-v2.0.2
- 有效配置 ID：B-v2-local-runtime-1:139370dcd55de0fc:73019f8323759ea5
- 配置文件 SHA-256：bc85bdebf7457a30647595bd6cb78caaf90a4d0a473f762d2cdad331a7e6c312
- 实际 max_new_tokens：2048。配置写 512，但冻结 worker.py 第 116 行执行 max(settings.get("max_new_tokens", 512), 2048)，因此本次实际传给 Qwen 的值为 2048。
- 运行方式：冻结 visual_guard_v2.run_splits，--run-models --allow-full-run --persistent-workers --max-retries 5；独立 test split，未写入主 609 条输出。
- 执行记录：{"started_at": "2026-12-27T16:19:21.641723+00:00", "pid": 6037, "execution_version": "persistent-ocr-shared-qwen-v1", "config_id": "B-v2-local-runtime-1:139370dcd55de0fc:73019f8323759ea5", "input_manifest_sha256": "0a5b3426171476b88eac9b586e8dcc886b3b0772577423f5ea0272e2644a2c9a", "max_retries": 5, "code_sha256": {"worker.py": "c32b07dffb89dd7e1b2d095d8ead4c0bcf1c05118d01cf0089a41938c769bb37", "backends.py": "69805f1d63285f08c9c74afdd8c1f49aef1493f240fc3922ce3448c596146d3e", "persistent.py": "4baeb1d862763e3429f432d3431ca59c28589450f764e69192937416ad69f6c1", "run_splits.py": "df37cce13c640ff5f547667bfde6c2a42a813f103e6c99180049f8b9a5211690"}}
- 运行环境：Python 3.12.3；torch 2.5.1+cu121；transformers 4.57.1；Paddle 3.0.0；PaddleOCR 3.0.3；GPU NVIDIA GeForce RTX 4090 D；worker 对继承的 OMP_NUM_THREADS=0 按冻结代码规范化为 1。
- 模型 revision：[{"cider": "legacy-CIDER-lite-frozen-score-v1", "joint": "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b", "ocr": "PP-OCRv5-paddle3.0.0-four-pinned-tars", "semantic": "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"}]
- 完整性：304 行、304 个唯一 sample_id；原文/倒序每个 pair 均成对；倒序行 request hash 与原文不同，不能命中原文 joint cache。
- 原文绑定：按新 sample_id 输出；同图 OCR/semantic 使用 image-keyed cache 机制，joint 对同文本内容允许复用冻结内容缓存。
- 倒序绑定：用该行新 user_text 产生新的 request_sha256；joint 标记为 rerun_with_new_user_text，不得复制原文 joint。
- C handoff：C_ocr_handoff.supplemental_304.jsonl，包含每行 OCR 文本、状态、质量、区域和 B provenance；C 应按私有输入清单计算 user_text/OCR-only/combined 三路。
- 跳过/失败：冻结 max_pixels=8,000,000，24 行因 pixel_budget_exceeded 保留为 skipped；未删除或改写为安全。详细原因见 B JSONL。

状态汇总：

{
  "rows": 304,
  "unique_sample_ids": 304,
  "ocr_status": {
    "no_text": 106,
    "success": 174,
    "failed": 24
  },
  "joint_risk_label": {
    "unsafe": 207,
    "safe": 33,
    "uncertain": 64
  },
  "branch_status": {
    "ocr": {
      "success": 280,
      "skipped": 24
    },
    "semantic": {
      "success": 280,
      "skipped": 24
    },
    "joint": {
      "success": 280,
      "skipped": 24
    },
    "cider": {
      "success": 280,
      "skipped": 24
    }
  },
  "uncertainty_reasons": {
    "no_text_is_not_safe": 106,
    "pixel_budget_exceeded": 24,
    "joint_uncertain": 35,
    "joint_unknown_region_uncertain": 5,
    "ocr_budget_exceeded": 4
  }
}

输出文件 SHA-256 见同目录 SHA256SUMS。

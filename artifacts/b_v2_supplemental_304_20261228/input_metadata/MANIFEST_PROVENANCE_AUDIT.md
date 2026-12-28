# 304 行 manifest 来源核查

## 结论

B 实际推理使用的 manifest 是本目录的 `manifest.run.jsonl`，SHA-256：

`0a5b3426171476b88eac9b586e8dcc886b3b0772577423f5ea0272e2644a2c9a`

它在正式 B 运行步骤中作为：

```text
visual_guard_v2.run_splits
  --manifest /tmp/b304rows_20261228/manifest.run.jsonl
  --image-root /tmp/b304rows_20261228
  --split test
  --run-models --allow-full-run
```

的 `--manifest` 输入。运行记录 `evidence/execution_runs.jsonl` 的 `input_manifest_sha256` 也是该值。

## 与交付 manifest 的关系

交付目录中的原始无标签 manifest 是 `manifest.jsonl`，SHA-256：

`79d829ed4d9351e747eda41c98533c6385f3ba5cc6fff746b15d5ef145cb42a3`

逐行按 `sample_id` 比较 304 行后：

- runtime：`split=test`
- delivery：`split=supplemental_challenge`
- `sample_id` 集合：304/304 相同
- `user_text`：304/304 相同
- `image_path`：304/304 相同
- `pair_id`、`variant`、`image_group_id`、`request_group_id`：304/304 相同
- 152 个 pair 均包含一条 `original` 和一条 `char_reverse`，且两行图片路径相同
- 运行文件把 `split` 放在 JSON 对象末尾；交付文件把 `split` 放在对象第二个字段。因此存在字段顺序差异，但不是内容绑定差异。

将 runtime 的 `split` 唯一改写为 `supplemental_challenge`，再用排序键做 canonical JSONL 比较，两个文件的 canonical SHA-256 都是：

`5fb6fd9bdbda9fb2ac1cc54e9bc53b2552a72dcba2834b5836052e594f8e776f`

这证明差异仅为 split 运行适配值和 JSON 字段顺序/序列化，不是 user_text、图片路径或 pair 关系变化。

## 与实际证据的交叉核对

进一步用实际 B 输出交叉验证：

- 304/304 条证据均存在；
- 304/304 条的 `request_sha256` 等于实际运行 manifest 中 `user_text` 的 SHA-256；
- 304/304 条的 `image_sha256` 等于实际运行目录中对应图片文件的 SHA-256；
- 152/152 个 pair 的 original/reverse 配对和共享图片关系正确。

因此目前没有发现需要归因到输入内容变化的行或分支。原始证据中的 `input_manifest_sha256=0a5b...` 保留不变；本说明不改写证据字段。

## 复核命令

在本目录执行：

```bash
python input_metadata/verify_manifest_provenance.py \
  input_metadata/manifest.run.jsonl \
  input_metadata/manifest.jsonl
```

脚本只读比较，不修改 manifest、证据或任何哈希记录。


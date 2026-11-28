# B 单图 OCR 可运行交付

本目录提供独立于 CIDER 的单图中文/英文 OCR。交付包含固定依赖、EasyOCR
1.7.2 离线权重、单图入口和 12 张校园图的冻结结果；首次运行不需要再下载
OCR 权重。

## 安装

CPU（默认）：

```bash
cd team_b
bash setup_ocr.sh
source .venv-ocr/bin/activate
```

CUDA 12.1：

```bash
cd team_b
OCR_DEVICE=cu121 bash setup_ocr.sh
source .venv-ocr/bin/activate
```

## 单图运行

```bash
python ocr_single.py \
  --image ../data/team_campus_normal_v1/images/IMG_3270.JPG \
  --output outputs/IMG_3270.ocr.json
```

默认使用 CPU；有 CUDA 时增加 `--gpu`。稳定版沿用全量实验的 `confidence >= 0.20` 过滤；
输出保留文本、置信度、矩形框、原始区域数、图片 SHA-256 和运行版本。

## 权重

| 文件 | 字节 | SHA-256 |
|---|---:|---|
| `ocr_weights/craft_mlt_25k.pth` | 83,152,330 | `4a5efbfb48b4081100544e75e1e2b57f8de3d84f213004b14b85fd4b3748db17` |
| `ocr_weights/zh_sim_g2.pth` | 21,951,421 | `cb678fdef09d651e7763ca551ad790dc89f0b2e3d2a640484330e338fb574c7a` |

权重来自 EasyOCR 官方发布模型。`ch_sim` 识别网络同时覆盖中文与英文，因此该
冻结配置不需要单独的 `english_g2.pth`。

## 校园 12 条

图片与输入清单位于 `../data/team_campus_normal_v1/`。冻结 OCR 结果：

- 原始区域：`../artifacts/ocr.campus12.jsonl`
- 稳定过滤版：`../artifacts/ocr.filtered.campus12.jsonl`

两份文件均为 12 行，按 `sample_id` 与清单一一对应。校园图片公开上传已经得到
数据方在 2026-11-28 的明确确认，取代旧 README 中“不上传公开 GitHub”的说明。

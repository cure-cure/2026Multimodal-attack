# 运行所需下载

Qwen/Qwen3-VL-8B-Instruct 固定 revision：
`0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`。
四个权重分片和运行所需配置/tokenizer/预处理文件已下载完成；
分片总计约 17.53 GB。无需额外下载仓库中不存在的 processor_config.json。

四个 Paddle 推理 tar 已下载、解压。来源与既有校验和见
[MODEL_SOURCES.json](MODEL_SOURCES.json)。
Qwen 大文件仅记录源 etag 并检查索引文件存在性，没有重复全量哈希。

CIDER 的 run_b_lite.py 有意只读取 LLaVA 第一分片中的视觉塔、投影器和词嵌入；
其他解码器分片不是此运行路径所需，未补下载。
旧 diffusion 权重、旧 Python 环境和既有冻结校准保持不变。

两个新环境为项目根目录下 .venv-b-ocr 和 .venv-b-vlm。
依赖顶层版本已固定；最终安装结果用 prepare --check-imports 检查。
安装日志：/tmp/b-v2-ocr-install.log、/tmp/b-v2-vlm-install.log。

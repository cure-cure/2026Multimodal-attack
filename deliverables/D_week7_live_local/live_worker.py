"""常驻 CIDER-lite 推理进程：模型只加载一次，按请求逐条计算。

用法：python live_worker.py --config config.local.json
stdin 每行一个任务清单路径，stdout 每行返回该清单全部结果（JSON 数组）。

该进程只做本机检测，不生成攻击样本。
"""
import argparse
import json
import sys
from pathlib import Path

import run_b
from run_b_fast import FastLiteDetector


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = run_b.load_config(args.config)
    detector = FastLiteDetector(cfg)
    print(json.dumps({"status": "ready", "config_id": cfg["config_id"]}), flush=True)

    for line in sys.stdin:
        path = line.strip()
        if not path:
            continue
        if path == "__stop__":
            break
        try:
            samples = run_b.rows(Path(path))
            results = []
            for row in samples:
                try:
                    results.append(detector.analyze(row))
                except Exception as exc:
                    results.append({
                        "sample_id": row.get("sample_id"),
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                    })
            payload = {"status": "ok", "results": results}
        except Exception as exc:
            payload = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(payload, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

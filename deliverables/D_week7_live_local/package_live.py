"""Build a portable D+B OCR+C live bundle; CIDER GPU environment is external."""
from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUTPUT = HERE.parent / "D_week7_local" / "D_week7_full_live_package.zip"
STAGE = ROOT / "_week7_build" / "D_week7_full_live_bundle"


def copy(src: Path, dst: Path, *, ignore=None):
    if not src.exists():
        raise FileNotFoundError(src)
    shutil.copytree(src, dst, ignore=ignore)


def main():
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)
    copy(ROOT / "_week7_build" / "D_week7_system", STAGE / "system",
         ignore=shutil.ignore_patterns("outputs", "__pycache__", "*.pyc"))
    (STAGE / "live").mkdir()
    names = ("start_full_live.ps1", "live_full_provider.py", "live_c_provider.py",
             "live_b_provider.py", "live_worker.py", "c_worker.py",
             "run_b_ocr_unicode.py", "FULL_LIVE_READINESS.md")
    for name in names:
        shutil.copy2(HERE / name, STAGE / "live" / name)
    support = STAGE / "support"
    support.mkdir()
    copy(ROOT / "_b_latest" / "team_b" / "ocr_weights", support / "team_b" / "ocr_weights")
    for name in ("ocr_single.py", "OCR_SINGLE_HANDOFF.md", "requirements-ocr.txt"):
        shutil.copy2(ROOT / "_b_latest" / "team_b" / name, support / "team_b" / name)
    copy(ROOT / "BC模型" / "C_week7_for_D_v3", support / "C_week7_for_D_v3",
         ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ("ocr_deps", "c_deps"):
        copy(ROOT / "_week7_build" / name, support / name,
             ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "bin", "*.dist-info"))
    copy(ROOT / "_week7_build" / "vendor_easyocr" / "easyocr",
         support / "vendor_easyocr" / "easyocr",
         ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(ROOT / "_week7_build" / "vendor_easyocr" / "LICENSE",
                 support / "vendor_easyocr" / "LICENSE")
    (support / "pip_tmp").mkdir()
    (STAGE / "README.md").write_text(
        "# D 第七周完整实时系统包\n\n"
        "在 Windows PowerShell 中运行 `live/start_full_live.ps1 -Port 8814 "
        "-TeamBWorkdir <B的team_b目录> -TeamBPython <B的GPU Python路径>`。"
        "B CIDER 的 LLaVA 权重约 5 GB，GPU Python 环境更大，需按 B 的冻结配置另行放置；"
        "B 工作目录须有 run_b_fast.py、run_b.py 和 config.local.json。"
        "主 Python 3.12 环境还须已有 torch、torchvision、numpy、opencv-python、Pillow、"
        "scipy、scikit-learn、joblib、PyYAML。OCR、C v3 模型及其补充依赖随包提供。\n\n"
        "首次启动或换机请先核验 `SHA256SUMS.txt` 和外部 B 权重配置。"
        "若暂时没有 B 的 GPU 资源，`system/start_demo.ps1` 可运行冻结回放演示，"
        "不可将回放标为实时。详情见 `live/FULL_LIVE_READINESS.md`。\n",
        encoding="utf-8",
    )
    lines = []
    for path in sorted(STAGE.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS.txt":
            lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(STAGE).as_posix()}")
    (STAGE / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="ascii")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUTPUT, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=6, allowZip64=True) as archive:
        for path in sorted(STAGE.rglob("*")):
            if path.is_file():
                archive.write(path, arcname=path.relative_to(STAGE).as_posix())
    print(f"{OUTPUT}: {OUTPUT.stat().st_size} bytes, {len(lines)} verified files")


if __name__ == "__main__":
    main()

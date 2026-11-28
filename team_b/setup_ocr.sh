#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python -m venv .venv-ocr
source .venv-ocr/bin/activate
python -m pip install --upgrade pip

if [[ "${OCR_DEVICE:-cpu}" == "cu121" ]]; then
  python -m pip install torch==2.3.0 torchvision==0.18.0 \
    --index-url https://download.pytorch.org/whl/cu121
elif [[ "${OCR_DEVICE:-cpu}" == "cpu" ]]; then
  python -m pip install torch==2.3.0 torchvision==0.18.0 \
    --index-url https://download.pytorch.org/whl/cpu
else
  echo "OCR_DEVICE must be cpu or cu121" >&2
  exit 2
fi

python -m pip install -r requirements-ocr.txt
python -m pip check
python -c 'from pathlib import Path; import easyocr; root=Path("ocr_weights"); assert (root/"craft_mlt_25k.pth").is_file(); assert (root/"zh_sim_g2.pth").is_file(); print("EasyOCR", easyocr.__version__, "ready")'

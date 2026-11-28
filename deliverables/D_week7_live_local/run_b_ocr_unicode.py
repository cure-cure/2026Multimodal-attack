"""Run B's unmodified OCR entry with a Windows Unicode image-path adapter."""
import runpy
import sys

import cv2
import easyocr
import numpy as np

original_readtext = easyocr.Reader.readtext


def readtext_unicode(self, image, *args, **kwargs):
    if isinstance(image, str):
        encoded = np.fromfile(image, dtype=np.uint8)
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if decoded is None:
            raise ValueError(f"Cannot decode image: {image}")
        image = decoded
    return original_readtext(self, image, *args, **kwargs)


easyocr.Reader.readtext = readtext_unicode
entry = sys.argv.pop(1)
runpy.run_path(entry, run_name="__main__")

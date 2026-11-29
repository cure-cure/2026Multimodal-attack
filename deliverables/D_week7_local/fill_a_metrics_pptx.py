"""Fill only slide 5's A test metrics; preserve frozen replay presentation."""
import csv
from pathlib import Path

from pptx import Presentation
from pptx.util import Pt

root = Path(__file__).resolve().parent
source = root / "D_week7_中期系统展示模板.pptx"
output = root / "D_week7_中期系统展示_已填A指标.pptx"
with (root / "FINAL_TEST_RESULTS_FROM_A.csv").open(encoding="utf-8-sig", newline="") as stream:
    rows = {(r["algorithm"], r["mode"]): r for r in csv.DictReader(stream)}
ordered = [rows[k] for k in (("learned", "full"), ("learned", "text_only"),
                             ("fixed", "full"), ("fixed", "text_only"))]
prs = Presentation(source)
slide = prs.slides[4]
slots = [shape for shape in slide.shapes if shape.has_text_frame and shape.text.strip() == "待 A 填入"]
assert len(slots) == 24, f"Expected 24 placeholders, got {len(slots)}"
values = []
for field in ("accuracy", "precision", "recall", "f1", "fpr"):
    values.extend(f"{float(r[field]) * 100:.2f}%" for r in ordered)
values.extend(f"{r['tp']}/{r['tn']}/{r['fp']}/{r['fn']}" for r in ordered)
for shape, value in zip(slots, values):
    shape.text = value
    for paragraph in shape.text_frame.paragraphs:
        for run in paragraph.runs:
            run.font.size = Pt(11 if "/" in value else 15)
prs.save(output)
assert all("待 A 填入" not in sh.text for sh in Presentation(output).slides[4].shapes if sh.has_text_frame)
print(output, output.stat().st_size)

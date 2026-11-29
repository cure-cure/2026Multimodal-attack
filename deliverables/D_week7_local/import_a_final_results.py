"""Import A's frozen test metrics without altering D model or thresholds."""
import csv
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[2] / "AC补充" / "04_主测试指标表.csv"
DEST = HERE / "FINAL_TEST_RESULTS_FROM_A.csv"
MAPPING = {
    "D learned full": ("learned", "full", "学习融合·完整"),
    "D learned text only": ("learned", "text_only", "学习融合·仅文字"),
    "D fixed full": ("fixed", "full", "固定融合·完整"),
    "D fixed text only": ("fixed", "text_only", "固定融合·仅文字"),
}

with SOURCE.open(encoding="utf-8-sig", newline="") as stream:
    rows = {r["scheme"]: r for r in csv.DictReader(stream)}
assert MAPPING.keys() <= rows.keys()
fields = ["algorithm", "mode", "label", "target", "split", "count", "threshold",
          "accuracy", "precision", "recall", "f1", "fpr", "fnr", "specificity",
          "balanced_accuracy", "tn", "fp", "fn", "tp", "source_scheme", "source_sha256"]
digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
with DEST.open("w", encoding="utf-8-sig", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for key, (algorithm, mode, label) in MAPPING.items():
        r = rows[key]
        tp, tn, fp, fn = (int(r[x]) for x in ("tp", "tn", "fp", "fn"))
        n = int(r["n_scored"])
        assert n == 609 and tp + tn + fp + fn == n
        assert abs((tp + tn) / n - float(r["accuracy"])) < 1e-12
        assert abs(2 * tp / (2 * tp + fp + fn) - float(r["f1"])) < 1e-12
        assert (algorithm, mode) != ("learned", "full") or r["threshold"] == "0.553103125411251"
        writer.writerow({"algorithm": algorithm, "mode": mode, "label": label,
                         "target": r["target"], "split": "test", "count": n,
                         **{x: r[x] for x in ("threshold", "accuracy", "precision", "recall",
                                                 "f1", "fpr", "fnr", "specificity", "balanced_accuracy",
                                                 "tn", "fp", "fn", "tp")},
                         "source_scheme": key, "source_sha256": digest})
print(DEST, digest)

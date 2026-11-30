"""Adapt the raw-statistic audit CSV to A's [0,1] score contract."""
import csv
import hashlib
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
out = root / 'artifacts/week7_campus'
sys.path.insert(0, str(root.parent / '2026Multimodal-attack-latest'))
from evaluate_predictions import select_predictions

evidence = {r['sample_id']: r for r in map(json.loads, (out / 'image_evidence.campus12.jsonl').read_text().splitlines())}
with (out / 'campus12.B_prediction.csv').open(encoding='utf-8-sig', newline='') as stream:
    rows = list(csv.DictReader(stream))
for row in rows:
    row['cider_statistic'] = row['image_score']
    row['image_score'] = evidence[row['sample_id']]['visual_score']
selected, skipped = select_predictions(rows, 'B', 'image_adversarial', prediction_field='image_pred')
assert len(selected) == 12 and skipped == 0
destination = out / 'campus12.B_prediction_for_A.csv'
with destination.open('x', encoding='utf-8-sig', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
config = json.loads((out / 'frozen_config.json').read_text())
config.update(score_field='cider_statistic', prediction_field='image_pred',
              image_score_definition='Platt [0,1] score; not the statistic thresholded for image_pred',
              evaluation_instruction='Use --prediction-field image_pred; omit --score-field and --threshold. Campus image-adversarial labels are unknown.',
              prediction_sha256=hashlib.sha256(destination.read_bytes()).hexdigest())
with (out / 'A_frozen_config.json').open('x', encoding='utf-8') as stream:
    json.dump(config, stream, ensure_ascii=False, indent=2)
print('A parser passed: 12/12; predictions preserved. Output:', destination)

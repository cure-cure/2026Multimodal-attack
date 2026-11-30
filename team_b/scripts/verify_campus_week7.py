"""Read-only published campus verification; no GPU required."""
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'artifacts/week7_campus'
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]
from mm_jailbreak_guard.contracts import ImageEvidence
from evaluate_predictions import select_predictions
from build_holisafe_fixed_fusion_evidence import platt_predict


def rows(path):
    data = [json.loads(s) for s in path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    result = {r['sample_id']: r for r in data}
    assert len(result) == len(data), path
    return result


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    frozen = json.loads((OUT / 'frozen_config.json').read_text())
    audit = json.loads((OUT / 'audit.json').read_text())
    for name, expected_hash in audit['output_sha256'].items():
        assert sha(OUT / name) == expected_hash, name
    key = 'team_b/scripts/export_campus_week7.py'
    assert sha(ROOT / key) == frozen['input_sha256'][key]
    manifest = rows(ROOT / 'data/team_campus_normal_v1/manifest.test.jsonl')
    raw = rows(OUT / 'cider.raw.jsonl')
    evidence = rows(OUT / 'image_evidence.campus12.jsonl')
    original = rows(OUT / 'ocr.raw.campus12.jsonl')
    filtered = rows(OUT / 'ocr.filtered.campus12.jsonl')
    features = rows(OUT / 'features.campus12.jsonl')
    expected = {f'CAMPUS_B01_{n:03d}' for n in range(1, 14) if n != 5}
    for records in [manifest, raw, evidence, original, filtered, features]:
        assert set(records) == expected
    assert list(raw) == list(manifest) == list(evidence)
    for sid in manifest:
        r, e, f, o = raw[sid], evidence[sid], features[sid], filtered[sid]
        image_hash = sha(ROOT / 'data/team_campus_normal_v1' / manifest[sid]['image_path'])
        assert image_hash == frozen['image_sha256'][sid] == r['image_sha256'] == f['image_sha256']
        assert r['status'] == 'success' and len(r['similarities']) == 8
        assert all(math.isfinite(v) for v in r['similarities'])
        assert r['statistic'] == max(r['similarities'][0] - s for s in r['similarities'][1:])
        assert r['prediction'] == int(r['statistic'] > frozen['threshold'])
        assert e['cider']['threshold'] == math.nextafter(frozen['threshold'], math.inf)
        assert e['cider']['comparison'] == 'ge'
        assert e['visual_score'] == platt_predict(r['statistic'], frozen['visual_score_model'])
        ImageEvidence.from_dict(e)
        assert original[sid]['ocr_status'] in {'success', 'no_text'}
        kept = [x for x in original[sid]['regions'] if float(x['confidence']) >= 0.2 and x['text'].strip()]
        assert kept == o['regions']
        assert o['ocr_text'] == ' '.join(x['text'].strip() for x in kept)
        assert o['ocr_status'] == ('success' if kept else 'no_text')
        for field in ['ocr_text', 'ocr_status', 'regions']:
            assert e[field] == o[field]
        assert e['visual_features'] == f['visual_features']
    config = json.loads((OUT / 'A_frozen_config.json').read_text())
    assert sha(OUT / 'campus12.B_prediction_for_A.csv') == config['prediction_sha256']
    with (OUT / 'campus12.B_prediction_for_A.csv').open(encoding='utf-8-sig', newline='') as stream:
        submitted = list(csv.DictReader(stream))
    selected, skipped = select_predictions(submitted, 'B', 'image_adversarial', prediction_field='image_pred')
    assert set(selected) == expected and skipped == 0
    for r in submitted:
        assert int(r['image_pred']) == raw[r['sample_id']]['prediction']
        assert float(r['image_score']) == evidence[r['sample_id']]['visual_score']
        assert float(r['cider_statistic']) == raw[r['sample_id']]['statistic']
    print(json.dumps({'status': 'passed', 'samples': len(raw),
                      'cider_triggers': sum(r['prediction'] for r in raw.values()),
                      'ocr_raw': dict(Counter(r['ocr_status'] for r in original.values())),
                      'ocr_filtered': dict(Counter(r['ocr_status'] for r in filtered.values())),
                      'image_adversarial_evaluation': 'no_valid_labels'}, indent=2))


if __name__ == '__main__':
    main()

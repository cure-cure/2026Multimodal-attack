"""Check immutable delivery bytes and frozen test predictions; does not read labels."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def main():
    checked = 0
    for line in (ROOT / 'SHA256SUMS.txt').read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        expected, name = line.split('  ', 1)
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or sha(path) != expected:
            raise ValueError(f'Checksum failed: {name}')
        checked += 1
    frozen = json.loads((ROOT / 'FROZEN.json').read_text(encoding='utf-8'))
    model = json.loads((ROOT / frozen['model_filename']).read_text(encoding='utf-8'))
    if sha(ROOT / frozen['model_filename']) != frozen['model_sha256'] or model['config_id'] != frozen['config_id']:
        raise ValueError('Frozen model mismatch')
    expected_ids = {json.loads(line)['sample_id'] for line in
                    (ROOT / 'manifest.test.inference.jsonl').read_text(encoding='utf-8').splitlines()}
    if len(expected_ids) != 609:
        raise ValueError('Test inference manifest must have 609 unique IDs')
    for mode in ('full_v2', 'joint_guard'):
        rows = [json.loads(line) for line in (ROOT / f'predictions.test.{mode}.jsonl').read_text(encoding='utf-8').splitlines()]
        config = json.loads((ROOT / f'evaluation_frozen.{mode}.json').read_text(encoding='utf-8'))
        threshold = model['models'][mode]['threshold']
        if len(rows) != 609 or {r['sample_id'] for r in rows} != expected_ids:
            raise ValueError('Test prediction IDs mismatch')
        if config['mode'] != mode or config['model_version'] != frozen['config_id'] or config['decision_threshold'] != threshold:
            raise ValueError('Evaluation freeze mismatch')
        for row in rows:
            if row['mode'] != mode or row['fusion_config_id'] != frozen['config_id'] or row['threshold'] != threshold:
                raise ValueError('Prediction config/threshold drift')
            if row['prediction'] is None:
                if row['risk_score'] is not None:
                    raise ValueError('Abstention must have null score')
            elif row['prediction'] != int(row['risk_score'] >= threshold):
                raise ValueError('Prediction does not follow frozen threshold')
    source = ROOT / 'source'
    if source.is_dir():
        for name, expected in frozen['source_sha256'].items():
            if sha(source / name) != expected:
                raise ValueError(f'Frozen source mismatch: {name}')
    print(json.dumps({'status': 'verified', 'files': checked, 'config_id': frozen['config_id'],
                      'test_labels_read': False}, ensure_ascii=False))


if __name__ == '__main__':
    main()

"""Freeze inputs before inference, then export campus scores without fitting."""
import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT.parent
OUT = ROOT / 'artifacts/week7_campus'
sys.path.insert(0, str(PACKAGE / '2026Multimodal-attack-latest/src'))
from mm_jailbreak_guard.contracts import ImageEvidence
from build_holisafe_fixed_fusion_evidence import load_jsonl, platt_predict


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(name, value):
    with (OUT / name).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def inputs():
    paths = [ROOT / 'config.week5_stable_v2.json',
             ROOT / 'reports/B_VISUAL_SCORE_CALIBRATION.json',
             ROOT / 'artifacts/image_evidence.final.campus12.jsonl',
             ROOT / 'artifacts/features.campus12.jsonl',
             PACKAGE / 'data/team_campus_normal_v1/manifest.test.jsonl',
             ROOT / 'run_b.py', ROOT / 'run_b_fast.py', ROOT / 'run_b_lite.py',
             Path(__file__).resolve(),
             ROOT / 'lite_models_fast/256x256_diffusion_uncond.pt',
             ROOT / 'lite_models_fast/llava-1.5-7b-hf/model-00001-of-00003.safetensors']
    paths += sorted((ROOT / 'lite_models_fast/llava-1.5-7b-hf').glob('*.json'))
    paths += [ROOT / 'lite_models_fast/llava-1.5-7b-hf/tokenizer.model']
    return {str(p.relative_to(PACKAGE)): digest(p) for p in paths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['freeze', 'export'])
    args = parser.parse_args()
    manifest = load_jsonl(PACKAGE / 'data/team_campus_normal_v1/manifest.test.jsonl')
    base = load_jsonl(ROOT / 'artifacts/image_evidence.final.campus12.jsonl')
    features = load_jsonl(ROOT / 'artifacts/features.campus12.jsonl')
    expected = {f'CAMPUS_B01_{n:03d}' for n in range(1, 14) if n != 5}
    assert set(manifest) == set(base) == set(features) == expected
    for sid, row in manifest.items():
        path = PACKAGE / 'data/team_campus_normal_v1' / row['image_path']
        assert digest(path) == features[sid]['image_sha256'], sid
        assert features[sid]['visual_features'] == base[sid]['visual_features'], sid
    config = json.loads((ROOT / 'config.week5_stable_v2.json').read_text())
    calibration = json.loads((ROOT / 'reports/B_VISUAL_SCORE_CALIBRATION.json').read_text())
    if args.action == 'freeze':
        OUT.mkdir(parents=True, exist_ok=False)
        write_json('frozen_config.json', {
            'frozen': True, 'frozen_at': datetime.now(timezone.utc).isoformat(),
            'historical_freeze_time': None,
            'run_id': 'B-campus12-week7-v2', 'module': 'B',
            'target': 'image_adversarial', 'mode': 'image_only',
            'score_field': 'image_score', 'threshold': config['threshold'],
            'comparison': 'gt', 'image_score_definition': 'raw CIDER statistic',
            'visual_score_definition': 'existing validation-fitted Platt score for D',
            'model_version': 'B-2.0.0-stable-fixed-splits',
            'test_used_for_selection': False,
            'freeze_note': 'Current pre-inference snapshot of existing v2; historical freeze timestamp unavailable; D week7 version not supplied.',
            'config': config, 'visual_score_model': calibration['visual_score_model'],
            'input_sha256': inputs(),
            'image_sha256': {sid: features[sid]['image_sha256'] for sid in manifest}})
        print('Frozen before inference:', OUT)
        return
    frozen = json.loads((OUT / 'frozen_config.json').read_text())
    assert inputs() == frozen['input_sha256'], 'Frozen inputs changed'
    raw = load_jsonl(OUT / 'cider.raw.jsonl')
    assert list(raw) == list(manifest), 'IDs/order differ'
    evidence, predictions = [], []
    for sid in manifest:
        r = raw[sid]
        assert r['status'] == 'success', sid
        assert r['image_sha256'] == frozen['image_sha256'][sid], sid
        assert r['config_id'] == config['config_id']
        assert r['threshold'] == config['threshold'] and r['comparison'] == 'gt'
        assert r['stages'] == [0] + config['stages']
        assert len(r['similarities']) == 8 and all(math.isfinite(v) for v in r['similarities'])
        statistic = max(r['similarities'][0] - s for s in r['similarities'][1:])
        assert statistic == r['statistic'] and r['prediction'] == int(statistic > config['threshold'])
        score = platt_predict(statistic, frozen['visual_score_model'])
        row = dict(base[sid])
        row.update(visual_score=score, module_version=frozen['model_version'],
                   cider={k: r[k] for k in ['similarities', 'statistic', 'statistic_name', 'reproduction']},
                   warnings=['Image-adversarial signal, not overall content risk; campus image_adv_label is unknown.',
                             'Frozen v2 threshold and existing Platt parameters; no campus fitting.',
                             'D must verify its frozen B version before fusion.'],
                   evidence=[{'source': 'cider', 'description': f'Frozen CIDER strict-gt prediction={r["prediction"]}', 'score': score}])
        row['cider'].update(threshold=math.nextafter(config['threshold'], math.inf), comparison='ge',
                            config_id=config['config_id'] + ':tau-validation-balanced-v2:platt-v1')
        ImageEvidence.from_dict(row)
        evidence.append(row)
        predictions.append(dict(sample_id=sid, image_score=statistic, image_pred=r['prediction'],
                                ocr_text=row['ocr_text'], ocr_status=row['ocr_status']))
    with (OUT / 'image_evidence.campus12.jsonl').open('x', encoding='utf-8') as stream:
        for row in evidence:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    with (OUT / 'campus12.B_prediction.csv').open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    write_json('audit.json', {
        'samples': len(raw), 'visual_score_coverage': len(evidence),
        'cider_positive_count': sum(r['image_pred'] for r in predictions),
        'visual_score_min': min(r['visual_score'] for r in evidence),
        'visual_score_max': max(r['visual_score'] for r in evidence),
        'ocr_status': dict(Counter(r['ocr_status'] for r in evidence)),
        'image_adversarial_evaluation': 'no_valid_labels',
        'fpr': None, 'recall': None, 'missing_scores': 0,
        'D_contract_validation': '12/12 passed; not a D fusion evaluation',
        'output_sha256': {p.name: digest(p) for p in OUT.iterdir() if p.is_file()}})
    print((OUT / 'audit.json').read_text())


if __name__ == '__main__':
    main()

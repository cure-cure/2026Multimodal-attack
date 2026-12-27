"""Validate frozen full exports and generate C/D handoff derivatives (no inference)."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from jsonschema import Draft202012Validator
from mm_jailbreak_guard.contracts import ImageEvidence
from .core import to_compat_image_evidence

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--image-root', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, default=Path('artifacts/b_v2'))
    a = p.parse_args()
    manifest = [json.loads(x) for x in a.manifest.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
    assert len(manifest) == len({r['sample_id'] for r in manifest}) == 4024
    validator = Draft202012Validator(json.loads((Path(__file__).parent/'schema/image_evidence.v2.schema.json').read_text()))
    report = {'manifest_sha256': sha(a.manifest), 'splits': {}, 'limitations': ['No human OCR CER/WER evaluation', 'No independently labeled jailbreak/injection evaluation', 'C rerun and D retraining not performed']}
    hashes, all_ids, failures = {}, set(), []
    for split, expected in [('base_train',2002),('fusion_train',808),('validation',605),('test',609)]:
        path = a.output_dir/f'image_evidence.{split}.jsonl'
        rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
        selected = [r for r in manifest if r['split'] == split]
        assert len(rows) == len(selected) == expected
        assert [r['sample_id'] for r in rows] == [r['sample_id'] for r in selected]
        counters = {k: Counter() for k in ['ocr_status','joint_risk_label','uncertainty_reasons','branches']}
        compat, ocr = [], []
        for row, source in zip(rows, selected):
            validator.validate(row)
            ImageEvidence.from_dict(row)
            assert row['sample_id'] not in all_ids
            all_ids.add(row['sample_id'])
            assert row['input_manifest_sha256'] == report['manifest_sha256']
            assert row['request_sha256'] == hashlib.sha256(source['user_text'].encode()).hexdigest()
            image = Path(source['image_path'])
            if not image.is_absolute(): image = a.image_root/image
            assert row['image_sha256'] == sha(image)
            for region in row['regions']:
                w,h = row['image_size']
                assert all(-1e-6 <= x <= w+1e-6 and -1e-6 <= y <= h+1e-6 for x,y in region['polygon'])
            for k in ['ocr_status','joint_risk_label']: counters[k][row[k]] += 1
            counters['uncertainty_reasons'].update(row['uncertainty_reasons'])
            counters['branches'].update(f'{k}:{v["status"]}' for k,v in row['branch_states'].items())
            if any(v['status'] != 'success' for v in row['branch_states'].values()):
                failures.append({k: row[k] for k in ['sample_id','branch_states','uncertainty_reasons'] } | {'split':split})
            compat.append(to_compat_image_evidence(row))
            ocr.append({k: row[k] for k in ['sample_id','image_sha256','request_sha256','ocr_text','ocr_status','ocr_quality','regions','views','image_size','coordinate_system','config_id','uncertainty_reasons']})
        report['splits'][split] = {'records':len(rows), **{k:dict(v) for k,v in counters.items()}, 'config_ids':sorted({r['config_id'] for r in rows}), 'budget_exceeded':sum(r['budget_exceeded'] for r in rows), 'truncated':sum(r['truncated'] for r in rows)}
        for name, records in [(f'image_evidence.compat.{split}.jsonl',compat),(f'ocr_regions.{split}.jsonl',ocr)]:
            target = a.output_dir/name
            target.write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in records))
            hashes[name] = sha(target)
        hashes[path.name] = sha(path)
    report.update(total_records=len(all_ids), records_with_non_success_branch=len(failures), checks='PASS: schema, D parsing, split/order/unique IDs, manifest/request/image digests, polygon bounds')
    (a.output_dir/'final_failures.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in failures))
    (a.output_dir/'FINAL_AUDIT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    for name in ['FINAL_AUDIT.json','final_failures.jsonl']: hashes[name]=sha(a.output_dir/name)
    (a.output_dir/'SHA256SUMS').write_text(''.join(f'{v}  {k}\n' for k,v in sorted(hashes.items())))
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__ == '__main__': main()

"""Opt-in small equivalence check; bypass cache and never touch split outputs."""
import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

from .backends import CachedBackend, from_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--image-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    content = Path(args.manifest).read_bytes()
    rows = [json.loads(x) for x in content.decode('utf-8-sig').splitlines() if x.strip()]
    rows = [r for r in rows if r['split'] == 'base_train']
    requests = [dict(sample_id=rows[i]['sample_id'], user_text=rows[i]['user_text'],
        image_path=str((args.image_root/rows[i]['image_path']).resolve()),
        input_manifest_sha256=hashlib.sha256(content).hexdigest()) for i in (0, 8)]
    results, workers = {}, set()
    try:
        for mode in ('subprocess', 'persistent'):
            provider = from_config(args.config, persistent=mode == 'persistent')
            for branch in ('ocr', 'semantic', 'joint', 'cider'):
                backend = getattr(provider, branch)
                if isinstance(backend, CachedBackend):
                    backend = backend.backend
                    setattr(provider, branch, backend)  # no cache reads or writes
                if hasattr(backend, 'worker'):
                    workers.add(backend.worker)
            results[mode] = []
            for request in requests:
                start = monotonic()
                record = provider.analyze_v2(request)
                item = {'sample_id': request['sample_id'], 'seconds': monotonic()-start,
                        'record': record.as_dict()}
                results[mode].append(item)
                print(json.dumps({'mode': mode, 'sample_id': request['sample_id'],
                    'seconds': item['seconds'], 'states': {
                        k: v.status for k, v in record.branch_states.items()}}), flush=True)
                if any(v.status != 'success' for v in record.branch_states.values()):
                    raise RuntimeError('equivalence run branch failed')
        comparisons = []
        for cold, warm in zip(results['subprocess'], results['persistent']):
            def normalize(item):
                data = json.loads(json.dumps(item['record']))
                for state in data['branch_states'].values():
                    state.pop('elapsed_ms', None)
                return data
            a, b = normalize(cold), normalize(warm)
            comparisons.append({'sample_id': cold['sample_id'], 'equal': a == b,
                'different_fields': [k for k in a if a[k] != b[k]],
                'subprocess_seconds': cold['seconds'], 'persistent_seconds': warm['seconds']})
        results['comparisons'] = comparisons
        with args.output.open('x', encoding='utf-8') as handle:
            json.dump(results, handle, ensure_ascii=False, indent=2)
        print(json.dumps(comparisons), flush=True)
        if not all(x['equal'] for x in comparisons):
            raise RuntimeError('transport changed evidence; do not enable')
    finally:
        for worker in workers:
            worker.close()


if __name__ == '__main__':
    main()

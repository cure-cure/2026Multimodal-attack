"""Transport lifecycle tests: no real models or downloads."""
import sys
import unittest

from visual_guard_v2.persistent import PersistentWorker


FAKE = '''
import json, os, sys, time
from pathlib import Path
count = 0
for line in sys.stdin:
    command = json.loads(line)
    payload = json.loads(Path(command['source']).read_text())
    if payload.get('sleep'):
        time.sleep(payload['sleep'])
    if payload.get('crash'):
        sys.exit(7)
    count += 1
    response = {'ok': not payload.get('error'), 'error': 'injected failure',
                'result': {'sample_id': payload['sample_id'], 'count': count, 'pid': os.getpid()}}
    output = Path(command['output'])
    pending = output.with_suffix('.pending')
    pending.write_text(json.dumps(response))
    os.replace(pending, output)
'''


class FakeWorker(PersistentWorker):
    def command(self):
        return [sys.executable, '-u', '-c', FAKE]


class PersistentTests(unittest.TestCase):
    def setUp(self):
        self.worker = FakeWorker(sys.executable)
        self.addCleanup(self.worker.close)

    def test_reuse_without_response_leak(self):
        first = self.worker.call({'sample_id': 'first'}, 2)
        second = self.worker.call({'sample_id': 'second'}, 2)
        self.assertEqual(first['pid'], second['pid'])
        self.assertEqual(second['sample_id'], 'second')
        self.assertEqual(second['count'], 2)

    def test_timeout_kills_then_restarts(self):
        with self.assertRaises(TimeoutError):
            self.worker.call({'sample_id': 'slow', 'sleep': 2}, .1)
        self.assertIsNone(self.worker.process)
        result = self.worker.call({'sample_id': 'retry'}, 2)
        self.assertEqual(result['count'], 1)

    def test_error_or_crash_starts_fresh(self):
        for failure in ('error', 'crash'):
            with self.assertRaises(RuntimeError):
                self.worker.call({'sample_id': 'bad', failure: True}, 2)
            self.assertIsNone(self.worker.process)
            result = self.worker.call({'sample_id': 'retry'}, 2)
            self.assertEqual(result['count'], 1)


if __name__ == '__main__':
    unittest.main()

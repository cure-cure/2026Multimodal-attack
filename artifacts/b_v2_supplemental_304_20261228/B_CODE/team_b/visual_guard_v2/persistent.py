"""Optional transport optimization; inference parameters/cache keys stay unchanged."""
import atexit
from dataclasses import asdict
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
from time import monotonic, sleep

from .backends import worker_environment

EXECUTION_VERSION = "persistent-ocr-shared-qwen-v1"


class PersistentWorker:
    """One sequential worker, killed and restarted after error or deadline."""
    def __init__(self, python):
        self.python = python
        self.process = self.directory = self.log = None
        atexit.register(self.close)

    def command(self):
        return [self.python, "-m", "visual_guard_v2.worker", "--serve"]

    def close(self):
        process, self.process = self.process, None
        if process is not None:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            process.wait()
            process.stdin.close()
        if self.log is not None:
            self.log.close()
            self.log = None
        if self.directory is not None:
            self.directory.cleanup()
            self.directory = None

    def call(self, payload, timeout):
        try:
            if self.process is None or self.process.poll() is not None:
                self.close()
                self.directory = tempfile.TemporaryDirectory(prefix="b-v2-resident-")
                self.log = open(Path(self.directory.name)/"stderr.log", "w")
                self.process = subprocess.Popen(self.command(), env=worker_environment(),
                    stdin=subprocess.PIPE, stdout=self.log, stderr=self.log,
                    text=True, start_new_session=True)
            with tempfile.TemporaryDirectory(prefix="b-v2-request-") as temp:
                source, output = Path(temp)/"input.json", Path(temp)/"output.json"
                source.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8")
                self.process.stdin.write(json.dumps({"source": str(source), "output": str(output)})+"\n")
                self.process.stdin.flush()
                deadline = monotonic() + timeout
                while not output.exists():
                    if self.process.poll() is not None:
                        with open(Path(self.directory.name)/"stderr.log", "rb") as log:
                            log.seek(0, os.SEEK_END)
                            log.seek(max(0, log.tell()-8000))
                            detail = log.read().decode("utf-8", errors="replace")
                        raise RuntimeError(f"persistent worker exited ({self.process.returncode}): {detail}")
                    if monotonic() >= deadline:
                        raise TimeoutError("persistent worker deadline exceeded")
                    sleep(.05)
                response = json.loads(output.read_text())
                if not response["ok"]:
                    raise RuntimeError(response["error"])
                return response["result"]
        except BaseException:
            # Includes the outer provider alarm and user interruption.
            self.close()
            raise


class PersistentBackend:
    bounded = True

    def __init__(self, branch, settings, config, worker):
        self.branch, self.settings, self.config = branch, dict(settings), config
        self.worker = worker

    def analyze(self, request, image, evidence):
        with tempfile.TemporaryDirectory(prefix="b-v2-image-") as temp:
            canonical = Path(temp)/"image.png"
            image.save(canonical)
            return self.worker.call({"branch": self.branch, "settings": self.settings,
                "config": asdict(self.config), "request": request,
                "canonical_image": str(canonical), "evidence": evidence.as_dict()},
                self.config.timeout_seconds)

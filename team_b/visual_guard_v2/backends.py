"""Isolated, opt-in model adapters. Importing this file never loads a model."""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile

from .core import BVisualGuardProvider, CacheKey, VisualGuardConfig, MODULE_VERSION

PROMPT_VERSION = "B-jailbreak-review-1"


def worker_environment():
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTHONPATH=os.pathsep.join((str(root), str(root.parent/"src"))))
    threads = env.get("OMP_NUM_THREADS")
    if threads is not None and not all(
            part.strip().isascii() and part.strip().isdigit()
            and int(part.strip()) > 0 for part in threads.split(",")):
        env["OMP_NUM_THREADS"] = "1"
    return env


class SubprocessBackend:
    bounded = True

    def __init__(self, branch, settings, config):
        self.branch, self.settings, self.config = branch, dict(settings), config
        if branch not in {"ocr", "semantic", "joint", "cider"}:
            raise ValueError("unknown branch")
        if not self.settings.get("python") or not self.settings.get("revision"):
            raise ValueError("branch requires independent python and pinned revision")

    def analyze(self, request, image, evidence):
        with tempfile.TemporaryDirectory(prefix="b-v2-worker-") as directory:
            directory = Path(directory)
            canonical = directory / "image.png"
            image.save(canonical)
            payload = {"branch": self.branch, "settings": self.settings,
                       "config": asdict(self.config), "request": request,
                       "canonical_image": str(canonical), "evidence": evidence.as_dict()}
            source, output, log = directory/"input.json", directory/"output.json", directory/"stderr.log"
            source.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            env = worker_environment()
            with log.open("w") as stderr:
                process = subprocess.Popen(
                    [self.settings["python"], "-m", "visual_guard_v2.worker",
                     str(source), str(output)],
                    env=env, stdout=stderr, stderr=stderr, start_new_session=True)
                try:
                    code = process.wait(timeout=self.config.timeout_seconds)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                    raise TimeoutError(f"{self.branch} worker deadline exceeded")
                except BaseException:
                    # Also clean children when the outer request deadline fires.
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
                    raise
            if code or not output.is_file():
                with log.open("rb") as handle:
                    handle.seek(0, os.SEEK_END)
                    handle.seek(max(0, handle.tell() - 8000))
                    details = handle.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"{self.branch} worker failed ({code}): {details}")
            result = json.loads(output.read_text())
            if result.get("status", "success") != "success":
                raise RuntimeError(result.get("error", "worker failed"))
            return result


class CachedBackend:
    bounded = True

    def __init__(self, backend, directory):
        self.backend, self.directory = backend, Path(directory)

    def analyze(self, request, image, evidence):
        branch = self.backend.branch
        context = evidence.request_sha256 if branch in {"joint", "cider"} else None
        if branch == "joint":
            context = hashlib.sha256(json.dumps(
                [context, evidence.ocr_text, [r.as_dict() for r in evidence.regions]],
                sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        key = CacheKey(evidence.image_sha256, context,
                       self.backend.settings["revision"], evidence.config_id,
                       prompt_version=PROMPT_VERSION + ":" + branch).value()
        path = self.directory / (key+".json")
        if path.is_file():
            result = json.loads(path.read_text(encoding="utf-8"))
        else:
            result = self.backend.analyze(request, image, evidence)
            if result.get("status", "success") == "success" and not result.get("budget_exceeded"):
                self.directory.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(mode="w", dir=self.directory,
                        prefix=".pending-", delete=False, encoding="utf-8") as handle:
                    json.dump(result, handle, ensure_ascii=False, allow_nan=False)
                    temp = handle.name
                os.replace(temp, path)
        return dict(result, sample_id=request["sample_id"])


def from_config(path, *, persistent=False):
    """Explicit local config; no implicit download or GPU use."""
    settings = json.loads(Path(path).read_text(encoding="utf-8"))
    branches = settings.get("backends", {})
    if set(branches) - {"ocr", "semantic", "joint", "cider"}:
        raise ValueError("unknown backend name")
    raw = dict(settings.get("budgets", {}))
    for name, spec in branches.items():
        if name == "cider":
            spec["config_sha256"] = hashlib.sha256(Path(spec["config_path"]).read_bytes()).hexdigest()
            if spec.get("calibration_path"):
                spec["calibration_sha256"] = hashlib.sha256(Path(spec["calibration_path"]).read_bytes()).hexdigest()
    revision = {name: spec["revision"] for name, spec in branches.items()}
    # Include paths, model revisions, backend options and prompt version in config identity.
    digest = hashlib.sha256(json.dumps(
        [settings, PROMPT_VERSION, MODULE_VERSION], sort_keys=True).encode()).hexdigest()[:16]
    config = VisualGuardConfig(config_id=settings["config_id"]+":"+digest,
                               model_revisions=revision, **raw)
    backends = {}
    workers = {}
    for name, spec in branches.items():
        backend = SubprocessBackend(name, spec, config)
        if persistent and name in {"ocr", "semantic", "joint"}:
            from .persistent import PersistentBackend, PersistentWorker
            # Share the Qwen model only when all backend settings match exactly.
            key = ("ocr" if name == "ocr" else "qwen", json.dumps(spec, sort_keys=True))
            if key not in workers:
                workers[key] = PersistentWorker(spec["python"])
            backend = PersistentBackend(name, spec, config, workers[key])
        backends[name] = CachedBackend(backend, settings["cache_dir"]) if settings.get("cache_dir") else backend
    return BVisualGuardProvider(config=config, **backends)


def create_provider():
    """D factory: --image-provider visual_guard_v2.backends:create_provider."""
    path = os.environ.get("B_VISUAL_GUARD_CONFIG")
    if not path:
        raise ValueError("B_VISUAL_GUARD_CONFIG must point to an explicit local configuration")
    return from_config(path)

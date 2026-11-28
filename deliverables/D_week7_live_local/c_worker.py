"""Run C's original provider in its own import namespace and emit one JSON record."""
import json
import sys

from mm_jailbreak_guard.contracts import DetectionRequest, ImageEvidence
from mm_jailbreak_guard.rule_classifier_provider import create_provider

payload = json.load(sys.stdin)
request = DetectionRequest(**payload["request"])
image = ImageEvidence.from_dict(payload["image"])
result = create_provider().analyze(request, image)
print(json.dumps(result.as_dict(), ensure_ascii=False, allow_nan=False))

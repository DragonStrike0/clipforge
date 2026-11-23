"""Per-video work directory and step markers, so a re-run skips finished steps."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any


def url_key(url: str) -> str:
    return hashlib.sha1(url.strip().encode("utf-8")).hexdigest()[:12]


class Job:
    def __init__(self, data_dir: Path, url: str):
        self.url = url
        self.key = url_key(url)
        self.dir = data_dir / "jobs" / self.key
        self.dir.mkdir(parents=True, exist_ok=True)
        self._steps_file = self.dir / "steps.json"

    def path(self, *parts: str) -> Path:
        p = self.dir.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def _steps(self) -> dict[str, Any]:
        if self._steps_file.is_file():
            return json.loads(self._steps_file.read_text(encoding="utf-8"))
        return {}

    def done(self, step: str) -> bool:
        return step in self._steps()

    def mark(self, step: str, **info: Any) -> None:
        steps = self._steps()
        steps[step] = {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), **info}
        self._steps_file.write_text(json.dumps(steps, indent=2), encoding="utf-8")

    def reset(self, step: str) -> None:
        steps = self._steps()
        steps.pop(step, None)
        self._steps_file.write_text(json.dumps(steps, indent=2), encoding="utf-8")

    def write_json(self, name: str, obj: Any) -> Path:
        p = self.path(name)
        p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
        return p

    def read_json(self, name: str) -> Any:
        return json.loads(self.path(name).read_text(encoding="utf-8"))

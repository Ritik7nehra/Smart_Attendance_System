"""A file-based model registry with a promotion gate.

A new version is only promoted to production if it beats the current production model
on the chosen metric. Files are stored with their SHA-256 and checked on every load.
"""
from __future__ import annotations

import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

from ..zoo import sha256_of
from .tracking import git_commit

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


class ModelRegistry:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.index_path = self.root / "registry.json"

    def _read(self) -> dict:
        if not self.index_path.exists():
            return {}
        return json.loads(self.index_path.read_text())

    def _write(self, index: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        temporary = self.index_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(index, indent=2))
        os.replace(temporary, self.index_path)

    def register(self, name: str, file: Path, metrics: dict, params: dict | None = None,
                 data: str = "unspecified") -> int:
        if not _NAME.match(name):
            raise ValueError("Model names use letters, digits, '.', '_' and '-' only.")
        file = Path(file)
        index = self._read()
        versions = index.setdefault(name, [])
        version = 1 + max((v["version"] for v in versions), default=0)
        destination = self.root / name / f"v{version}" / file.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, destination)
        versions.append(
            {
                "version": version,
                "file": str(destination.relative_to(self.root)),
                "sha256": sha256_of(destination),
                "metrics": metrics,
                "params": params or {},
                "data": data,
                "git_commit": git_commit(),
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "stage": "candidate",
            }
        )
        self._write(index)
        return version

    def versions(self, name: str) -> list[dict]:
        return self._read().get(name, [])

    def _find(self, name: str, version: int) -> dict:
        for entry in self.versions(name):
            if entry["version"] == version:
                return entry
        raise ValueError(f"{name} has no version {version}")

    def production(self, name: str) -> dict | None:
        return next((v for v in self.versions(name) if v["stage"] == "production"), None)

    def promote(self, name: str, version: int, metric: str, higher_is_better: bool = True,
                min_gain: float = 0.0, current_score: float | None = None) -> tuple[bool, str]:
        """``current_score`` is production re-measured on the candidate's data; without it,
        versions evaluated on different data are not comparable and are rejected."""
        candidate = self._find(name, version)
        if metric not in candidate["metrics"]:
            raise ValueError(f"Version {version} has no metric {metric!r}")
        current = self.production(name)
        if current and current["version"] != version:
            if current_score is None:
                if current["data"] != candidate["data"]:
                    return False, "Rejected: evaluated on different data than production."
                if metric not in current["metrics"]:
                    return False, f"Rejected: production has no metric {metric!r} to compare."
                current_score = current["metrics"][metric]
            gain = candidate["metrics"][metric] - current_score
            if not higher_is_better:
                gain = -gain
            if gain <= min_gain:
                return False, f"Rejected: {metric} improved by {gain:.4f}, need > {min_gain}."
        index = self._read()
        for entry in index[name]:
            if entry["version"] == version:
                entry["stage"] = "production"
            elif entry["stage"] == "production":
                entry["stage"] = "archived"
        self._write(index)
        return True, f"Version {version} is now production."

    def path(self, name: str, version: int | None = None) -> Path:
        """The verified file of a version (default: production)."""
        entry = self._find(name, version) if version else self.production(name)
        if entry is None:
            raise ValueError(f"{name} has no production version")
        path = self.root / entry["file"]
        if sha256_of(path) != entry["sha256"]:
            raise RuntimeError(f"{path} does not match its registered checksum.")
        return path

    def model_card(self, name: str, version: int) -> str:
        entry = self._find(name, version)
        lines = [f"# {name} v{version}", "", f"- Stage: {entry['stage']}",
                 f"- Created: {entry['created_at']}", f"- Code: {entry['git_commit']}",
                 f"- Data: {entry['data']}", f"- SHA-256: `{entry['sha256']}`", "",
                 "## Metrics", "", "| metric | value |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in entry["metrics"].items()]
        lines += ["", "## Parameters", ""]
        lines += [f"- {k}: {v}" for k, v in entry["params"].items()] or ["- none recorded"]
        lines += ["", "## Limits", "",
                  "Metrics describe the data named above only. Before using a face model on "
                  "people, evaluate it on consented data from the intended setting, including "
                  "error rates across the groups who will be subject to it.", ""]
        return "\n".join(lines)

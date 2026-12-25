"""Experiment tracking: plain JSON lines always, MLflow as well if asked.

Set ``SA_MLFLOW_URI`` (for example ``sqlite:///mlflow.db``) to mirror runs to MLflow.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path


def git_commit() -> str:
    try:
        root = Path(__file__).resolve().parent
        head = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True,
            text=True, timeout=5, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True,
            timeout=5, check=True,
        ).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


class Run:
    def __init__(self, experiment: str, params: dict | None = None, root: Path | str = "runs"):
        stamp = f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
        self.directory = Path(root) / experiment / stamp
        self.directory.mkdir(parents=True, exist_ok=True)
        self.params = {"git_commit": git_commit(), **(params or {})}
        (self.directory / "params.json").write_text(
            json.dumps(self.params, indent=2, default=str)
        )
        self._metrics = (self.directory / "metrics.jsonl").open("a", encoding="utf-8")
        self._mlflow = None
        uri = os.environ.get("SA_MLFLOW_URI")
        if uri:
            import mlflow

            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment(experiment)
            mlflow.start_run()
            mlflow.log_params({k: str(v)[:500] for k, v in self.params.items()})
            self._mlflow = mlflow

    def log(self, metrics: dict, step: int | None = None) -> None:
        self._metrics.write(json.dumps({"step": step, **metrics}) + "\n")
        self._metrics.flush()
        if self._mlflow:
            numeric = {
                k.replace("@", "_at_").replace("=", "_"): float(v)
                for k, v in metrics.items()
                if isinstance(v, (int, float))
            }
            self._mlflow.log_metrics(numeric, step=step or 0)

    def close(self) -> None:
        self._metrics.close()
        if self._mlflow:
            self._mlflow.end_run()
            self._mlflow = None

    def __enter__(self) -> Run:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

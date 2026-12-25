"""Run the audit and the forecast against the stored data. Used by the command line, the
API and the assistant tools. Nothing here writes to the database."""
from __future__ import annotations

from datetime import date

from .. import factory
from ..config import Settings
from ..db import Database


def embedding_model(settings: Settings, backend: str | None = None) -> tuple[str, float]:
    """(name the templates are stored under, match threshold) for a backend."""
    backend = backend or settings.backend
    if backend == "sface":  # no need to load the network to read stored vectors
        return "sface", settings.match_threshold
    embedder = factory.make_embedder(settings, backend)
    if embedder.metric != "cosine":
        raise ValueError(f"The audit compares cosine embeddings; {embedder.name} does not.")
    return embedder.name, embedder.default_threshold


def run_audit(settings: Settings, method: str | None = None, backend: str | None = None,
              database: Database | None = None) -> dict:
    audit = factory.lab_module("insights.audit")
    method = method or audit.DEFAULT_KIND
    if method not in audit.KINDS:
        raise ValueError(f"Unknown audit method {method!r}; choose from {audit.KINDS}")
    database = database or Database(settings.db_path, read_only=True)
    name, threshold = embedding_model(settings, backend)
    entries = database.gallery(name)
    model = None
    if method != "threshold" and len(entries) >= 2:
        model = audit.load_or_train(method, settings.model_dir)
    return {"method": method, "embedding_model": name,
            **audit.audit_gallery(entries, threshold, model)}


def run_forecast(settings: Settings, day: str | None = None,
                 database: Database | None = None) -> dict:
    forecast = factory.lab_module("insights.forecast")
    target = None
    if day:
        try:
            target = date.fromisoformat(day)
        except ValueError:
            raise ValueError(f"Dates use YYYY-MM-DD, got {day!r}") from None
    database = database or Database(settings.db_path, read_only=True)
    return forecast.forecast(database.people(), database.attendance(), target)

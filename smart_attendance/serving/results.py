"""The lab's measured results, shaped for the dashboard's Results page.

Read from docs/results, so the page shows the same numbers as docs/RESULTS.md. Every one of
them was measured on synthetic data.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..config import PROJECT_DIR

RESULTS_DIR = PROJECT_DIR / "docs" / "results"
GRAPH_MODELS = {"GCN", "GraphSAGE", "GAT"}
GENERATORS = {
    "vae": "VAE", "gan": "GAN", "diffusion_ddim50": "Diffusion (DDIM, 50 steps)",
    "flow_matching": "Flow matching", "latent_diffusion": "Latent diffusion",
    "realnvp_on_latents": "RealNVP on latents", "vqvae_transformer": "VQ-VAE + Transformer",
    "autoencoder_from_prior": "Autoencoder, sampled blindly",
}


def _chart(title: str, note: str, unit: str, digits: int, rows: list[dict],
           kind: str = "bar") -> dict:
    return {"title": title, "note": note, "unit": unit, "digits": digits, "kind": kind,
            "rows": rows}


def _by_value(rows, highest_first: bool = False) -> list[dict]:
    return sorted(rows, key=lambda row: row["value"], reverse=highest_first)


def lab_results(directory: Path = RESULTS_DIR) -> dict:
    """The charts that can be drawn. A file that is not there, as in the Docker image,
    only removes its chart."""

    def load(name: str) -> dict:
        try:
            return json.loads((Path(directory) / f"{name}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    charts = []
    if backbones := load("recognition").get("backbones"):
        charts.append(_chart(
            "Face recognition: error rate by backbone",
            "Equal error rate on unseen drawn faces. Lower is better.", "%", 2,
            _by_value({"label": name, "value": m["eer"] * 100}
                      for name, m in backbones["result"]["models"].items())))
    if runtimes := load("inference").get("runtimes"):
        charts.append(_chart(
            "Speed: time to embed one face",
            "The same network on one laptop, by runtime. Lower is better.", " ms", 2,
            [{"label": name, "value": m["batch_1"]["p50_ms"]}
             for name, m in runtimes["result"]["rows"].items()]))
    if forecasting := load("sequences").get("forecasting"):
        charts.append(_chart(
            "Predicting absence",
            "AUC in a simulated school with friend groups; 0.50 is guessing. Highlighted models "
            "pass messages between friends. Higher is better; the axis does not start at zero.",
            "", 3,
            _by_value(({"label": name, "value": m["auc"]["mean"], "error": m["auc"]["std"],
                        "highlight": name in GRAPH_MODELS}
                       for name, m in forecasting["result"]["models"].items()
                       if m["auc"]["mean"] > 0.5), highest_first=True), kind="dot"))
    generative = load("generative")
    if generative:
        charts.append(_chart(
            "Generated faces: distance from real ones",
            "Fréchet distance on drawn faces (not FID). Lower is better.", "", 1,
            _by_value({"label": GENERATORS.get(name, name),
                       "value": section["result"]["frechet_distance"]}
                      for name, section in generative.items()
                      if "frechet_distance" in section["result"])))
    if gate := load("app_features").get("quality_gate"):
        caught = gate["result"]["models"]["realnvp"]["caught"]
        charts.append(_chart(
            "Face-quality gate: spoiled faces it rejects",
            "RealNVP trained on drawn faces. It misses blur and darkness, which enrollment "
            "checks separately. Higher is better.", "%", 1,
            _by_value(({"label": name, "value": share * 100} for name, share in caught.items()),
                      highest_first=True)))
    return {"charts": charts}

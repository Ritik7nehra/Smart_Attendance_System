"""Draw the README's figures from docs/results/*.json, so no number is retyped.

    python scripts/readme_figures.py

Each figure is an SVG in a light and a dark version, written to docs/assets/readme/.
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path
from xml.sax.saxutils import escape

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "docs" / "results"
OUT = REPO / "docs" / "assets" / "readme"

# Text and line colours match GitHub's two themes; the blue passes both of them.
THEMES = {
    "light": {"ink": "#1f2328", "muted": "#59636e", "line": "#d1d9e0", "mark": "#257de0",
              "other": "#9aa4af"},
    "dark": {"ink": "#f0f6fc", "muted": "#9198a1", "line": "#3d444d", "mark": "#338ced",
             "other": "#656d76"},
}
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
WIDTH, LEFT, RIGHT, ROW, TOP = 760, 230, 76, 30, 62


def load(name: str, key: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))[key]["result"]


def text(x, y, value, fill, size=13, anchor="start", weight=400) -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" fill="{fill}" font-size="{size}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{escape(value)}</text>\n')


def document(height: int, title: str, note: str, body: str, colour: dict) -> str:
    head = (text(0, 18, title, colour["ink"], 16, weight=600)
            + text(0, 40, note, colour["muted"], 12))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
            f'viewBox="0 0 {WIDTH} {height}" font-family="{FONT}" role="img">\n'
            f"<title>{escape(title)}. {escape(note)}</title>\n{head}{body}</svg>\n")


def bars(title: str, note: str, rows: list[tuple[str, float]], shown, colour: dict) -> str:
    """One horizontal bar per row, from zero, each with its value written at the end."""
    scale = (WIDTH - LEFT - RIGHT) / max(value for _, value in rows)
    body = ""
    for i, (label, value) in enumerate(rows):
        y, end = TOP + i * ROW, LEFT + max(value * scale, 3)
        round_ = min(4, end - LEFT)
        body += (f'<path d="M{LEFT},{y + 7} H{end - round_:.1f} q{round_},0 {round_},{round_} '
                 f'v{14 - 2 * round_} q0,{round_} -{round_},{round_} H{LEFT} Z" '
                 f'fill="{colour["mark"]}"/>\n')
        body += text(LEFT - 12, y + 19, label, colour["ink"], anchor="end")
        body += text(end + 8, y + 19, shown(value), colour["muted"], 12)
    height = TOP + len(rows) * ROW + 8
    body += (f'<line x1="{LEFT}" y1="{TOP}" x2="{LEFT}" y2="{height - 8}" '
             f'stroke="{colour["line"]}"/>\n')
    return document(height, title, note, body, colour)


def dots(title: str, note: str, rows: list[tuple[str, float, float, bool]], domain, ticks,
         colour: dict) -> str:
    """Mean and one standard deviation per row. Position, not length, carries the value,
    so the axis may start at chance instead of zero."""
    low, high = domain

    def x(value: float) -> float:
        return LEFT + (value - low) / (high - low) * (WIDTH - LEFT - RIGHT)

    top = TOP + 24  # room for the legend
    bottom = top + len(rows) * 26
    body = ""
    for offset, name, fill in ((0, "passes messages between friends", colour["mark"]),
                               (240, "does not", colour["other"])):
        body += f'<circle cx="{LEFT + offset + 5}" cy="{TOP + 2}" r="5" fill="{fill}"/>\n'
        body += text(LEFT + offset + 16, TOP + 6, name, colour["muted"], 12)
    for tick in ticks:
        body += (f'<line x1="{x(tick):.1f}" y1="{top}" x2="{x(tick):.1f}" y2="{bottom}" '
                 f'stroke="{colour["line"]}" stroke-width="1"/>\n')
        body += text(x(tick), bottom + 17, f"{tick:.2f}", colour["muted"], 11, "middle")
    for i, (label, mean, std, graph) in enumerate(rows):
        y = top + i * 26 + 13
        fill = colour["mark"] if graph else colour["other"]
        body += (f'<line x1="{x(mean - std):.1f}" y1="{y}" x2="{x(mean + std):.1f}" y2="{y}" '
                 f'stroke="{fill}" stroke-width="2"/>\n'
                 f'<circle cx="{x(mean):.1f}" cy="{y}" r="5" fill="{fill}"/>\n')
        body += text(LEFT - 12, y + 4, label, colour["ink"], anchor="end")
        body += text(WIDTH - RIGHT + 14, y + 4, f"{mean:.3f}", colour["muted"], 12)
    body += text(LEFT, bottom + 36, "AUC (0.50 is guessing, the score of the school-wide average)",
                 colour["muted"], 11)
    return document(bottom + 46, title, note, body, colour)


# Names used in the result files, as a reader would write them.
GENERATORS = {
    "vae": "VAE", "gan": "GAN", "diffusion_ddim50": "Diffusion (DDIM, 50 steps)",
    "flow_matching": "Flow matching", "latent_diffusion": "Latent diffusion",
    "realnvp_on_latents": "RealNVP on latents", "vqvae_transformer": "VQ-VAE + Transformer",
    "autoencoder_from_prior": "Autoencoder, sampled blindly",
}


def percent(share: float) -> str:
    return f"{share * 100:.1f}".removesuffix(".0") + "%"


def gate_tiles() -> list[tuple[str, str, str]]:
    """(label, verdict, base64 PNG) for one drawn face and the ways it was spoiled."""
    import cv2

    sys.path.insert(0, str(REPO))
    from smart_attendance.datasets.synthetic_faces import make_faces
    from smart_attendance.generative import anomaly

    gate = load("app_features", "quality_gate")["models"]["realnvp"]
    # The same unseen faces that scripts/evaluate_app_features.py tests on.
    faces = make_faces(100, 4, anomaly.SIZE, 1, first_identity=100_000)[0]
    good = anomaly.to_input(faces[:16])
    spoiled = anomaly.corruptions(good)

    def png(tensor) -> str:
        rgb = ((tensor + 1) * 127.5).round().clamp(0, 255).permute(1, 2, 0).byte().numpy()
        large = cv2.resize(rgb, (96, 96), interpolation=cv2.INTER_NEAREST)
        return base64.b64encode(cv2.imencode(".png", large[:, :, ::-1])[1].tobytes()).decode()

    tiles = [("good face", f"✓ {percent(gate['good_faces_turned_away'])} rejected", png(good[0]))]
    for name, label in (("half covered", "half covered"), ("noisy", "noisy"),
                        ("not a face (shuffled tiles)", "not a face"), ("blurred", "blurred"),
                        ("too dark", "too dark")):
        caught = gate["caught"][name]
        mark = "✓" if caught >= 0.5 else "✗"
        tiles.append((label, f"{mark} {percent(caught)} caught", png(spoiled[name][0])))
    return tiles


def gate_strip(tiles, colour: dict) -> str:
    body, step = "", 127
    for i, (label, verdict, data) in enumerate(tiles):
        x = i * step
        body += (f'<image x="{x}" y="{TOP}" width="96" height="96" '
                 f'href="data:image/png;base64,{data}"/>\n')
        body += text(x + 48, TOP + 116, label, colour["ink"], 13, "middle")
        body += text(x + 48, TOP + 135, verdict, colour["muted"], 12, "middle")
    return document(TOP + 146, "What the face-quality gate catches",
                    "RealNVP trained on drawn faces, at the 32 px it sees. It misses blur and "
                    "darkness, which enrollment checks separately.", body, colour)


def figures() -> dict:
    """Name -> function of a theme's colours."""
    recognition = load("recognition", "backbones")
    runtimes = load("inference", "runtimes")["rows"]
    forecast = load("sequences", "forecasting")["models"]
    generative = json.loads((RESULTS / "generative.json").read_text(encoding="utf-8"))
    frechet = {name: section["result"]["frechet_distance"]
               for name, section in generative.items() if "frechet_distance" in section["result"]}
    real = generative["reference"]["result"]["real_vs_real"]["frechet_distance"]
    graph = {"GCN", "GraphSAGE", "GAT"}
    ranked = sorted(((n, m["auc"]["mean"], m["auc"]["std"], n in graph)
                     for n, m in forecast.items() if m["auc"]["mean"] > 0.5),
                    key=lambda row: -row[1])
    sizes = [runtimes[f"ONNX Runtime CPU, {kind}"]["file_mb"] for kind in ("FP32", "INT8 static")]
    tiles = gate_tiles()

    return {
        "recognition": lambda c: bars(
            "Face recognition: error rate by backbone, lower is better",
            f"Equal error rate after {recognition['epochs']} epochs. "
            f"{recognition['test'].capitalize()}.",
            sorted(((n, m["eer"] * 100) for n, m in recognition["models"].items()),
                   key=lambda row: row[1]),
            lambda v: f"{v:.2f}%", c),
        "inference": lambda c: bars(
            "Speed: milliseconds to embed one face, lower is better",
            f"resnet_nano on one laptop. INT8 shrinks the ONNX file from {sizes[0]} MB to "
            f"{sizes[1]} MB with the same error rate.",
            [(n, m["batch_1"]["p50_ms"]) for n, m in runtimes.items()],
            lambda v: f"{v:.2f} ms", c),
        "forecast": lambda c: dots(
            "Who will be absent: graph networks use friendships",
            "Simulated school of 240 students with friend groups, 3 seeds. Mean and one "
            "standard deviation.", ranked, (0.55, 0.69), (0.55, 0.60, 0.65), c),
        "generative": lambda c: bars(
            "Generated faces: distance from real ones, lower is better",
            f"Fréchet distance on drawn faces (not FID). Two sets of real ones score {real:.1f}.",
            sorted(((GENERATORS.get(n, n), v) for n, v in frechet.items()),
                   key=lambda row: row[1]), lambda v: f"{v:.1f}", c),
        "quality-gate": lambda c: gate_strip(tiles, c),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, draw in figures().items():
        for theme, colour in THEMES.items():
            (OUT / f"{name}-{theme}.svg").write_text(draw(colour), encoding="utf-8")
    print(f"wrote {len(figures()) * len(THEMES)} figures to {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()

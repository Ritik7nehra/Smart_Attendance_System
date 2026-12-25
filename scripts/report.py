"""Build docs/RESULTS.md from docs/results/*.json, so no number is ever retyped.

    python scripts/report.py
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "docs" / "results"

lines: list[str] = []


def out(*text: str) -> None:
    lines.extend(text or ("",))


def table(headers: list[str], rows: list[list]) -> None:
    out("| " + " | ".join(headers) + " |", "|" + "---|" * len(headers))
    for row in rows:
        out("| " + " | ".join("—" if v is None else str(v) for v in row) + " |")
    out()


def load(name: str) -> dict:
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else {}


def source(section: dict) -> None:
    made = section["produced"]
    out(f"<sub>`{made['command']}` · {made['device']} · {made['date']}</sub>", "")


def recognition() -> None:
    data = load("recognition")
    if not data:
        return
    out("## Recognition: backbones, loss heads, normalisation", "")
    if "backbones" in data:
        r = data["backbones"]["result"]
        out(f"Trained on {r['train_images']} images of {r['train_identities']} synthetic people "
            f"for {r['epochs']} epochs with ArcFace; tested on {r['test']}.", "")
        table(["backbone", "parameters", "EER", "AUC", "TAR@FAR=1e-3", "train s",
               "CPU ms/image (p50)"],
              [[n, f"{m['parameters']:,}", m["eer"], m["auc"], m["tar@far=1e-3"],
                round(m["train_seconds"]), round(m["cpu_latency_ms_p50"], 2)]
               for n, m in r["models"].items()])
        out("Receptive field of the last feature map at a 128 px input: the side of the region "
            "with any influence, and of the centred square holding 95% of the gradient.", "")
        table(["backbone", "support (trained)", "effective, untrained", "effective, trained"],
              [[n, m["receptive_field"]["trained"]["support"],
                m["receptive_field"]["untrained"]["effective_95"],
                m["receptive_field"]["trained"]["effective_95"]]
               for n, m in r["models"].items()])
        out("Registry promotion gate during this run (lower EER wins):", "")
        out(*[f"- {d}" for d in r["promotion_gate"]], "")
        source(data["backbones"])
    if "heads" in data:
        r = data["heads"]["result"]
        out(f"### Loss head ({r['backbone']}, {r['epochs']} epochs)", "")
        table(["head", "EER", "AUC", "TAR@FAR=1e-3"],
              [[n, m["eer"], m["auc"], m["tar@far=1e-3"]] for n, m in r["models"].items()])
        source(data["heads"])
    if "norms" in data:
        r = data["norms"]["result"]
        out(f"### Normalisation ({r['backbone']}, {r['head']}, {r['train_images']} images, "
            f"{r['epochs']} epochs, lr {r['lr_rule']})", "",
            "Compare rows with the same batch size: a smaller batch also means more optimiser "
            "steps for the same number of epochs.", "")
        table(["norm @ batch size", "EER", "AUC", "final loss"],
              [[n, m.get("eer"), m.get("auc"), m.get("final_train_loss", "diverged")]
               for n, m in r["models"].items()])
        source(data["norms"])


def transfer() -> None:
    data = load("transfer")
    for key, section in data.items():
        r = section["result"]
        origin = "identity recognition" if key == "from_identity" else "ImageNet"
        out(f"## Transfer learning from {origin}", "",
            f"Attribute accuracy on {r['test_images']} images of unseen people.", "")
        groups = list(r["always_guess_the_commonest"])
        rows = [["guess the commonest", "—", *r["always_guess_the_commonest"].values()]]
        for count, strategies in r["accuracy_by_labelled_images"].items():
            rows += [[name, count, *[scores[g] for g in groups]]
                     for name, scores in strategies.items()]
        table(["strategy", "labelled images", *groups], rows)
        source(section)


def forecasting() -> None:
    data = load("sequences")
    if "forecasting" not in data:
        return
    r = data["forecasting"]["result"]
    split = ", ".join(f"{k} days {a}-{b - 1}" for k, (a, b) in r["split_by_day"].items())
    out("## Forecasting absence: sequences and graphs", "",
        f"{r['data'].capitalize()}. Split by time: {split}. Mean ± standard deviation.", "")
    table(["model", "AUC", "log loss", "parameters"],
          [[n, f"{m['auc']['mean']:.4f} ± {m['auc']['std']:.4f}",
            f"{m['log_loss']['mean']:.4f} ± {m['log_loss']['std']:.4f}",
            m.get("parameters")] for n, m in r["models"].items()])
    source(data["forecasting"])


def text() -> None:
    data = load("text")
    if "intent_routing" in data:
        r = data["intent_routing"]["result"]
        out("## Intent routing: Transformer classifier vs keyword router", "",
            f"{r['training_questions']} templated training questions "
            f"({r['accuracy_on_training_templates']:.0%} accuracy on them); "
            f"{r['paraphrase_questions']} separately written paraphrases for testing. "
            "Small, and written by the router's author: illustrative only.", "")
        keys = list(r["keyword_router"])
        table(["intent", "Transformer", "keyword router"],
              [[k, r["transformer_classifier"][k], r["keyword_router"][k]] for k in keys])
        source(data["intent_routing"])
    if "tiny_gpt" in data:
        r = data["tiny_gpt"]["result"]
        out(f"## TinyGPT and the KV cache ({r['parameters']:,} parameters, "
            f"{r['threads']} CPU threads, {r['new_tokens']} new tokens)", "")
        table(["decoding", "tokens per second"],
              [[n, m["tokens_per_second"]] for n, m in r["speed"].items()])
        out("Samples at temperature 0.8: " + "; ".join(f"“{s}”" for s in r["samples"]), "")
        source(data["tiny_gpt"])


def multimodal() -> None:
    data = load("multimodal")
    if "retrieval_and_zero_shot" not in data:
        return
    r = data["retrieval_and_zero_shot"]["result"]
    out("## Multimodal: image and caption embeddings", "",
        f"{r['train_pairs']} training pairs; {r['test_images']} images of unseen people; "
        f"{r['candidate_captions']} candidate captions.", "")
    table(["recall@1", "recall@5", "recall@10"],
          [[r["recall@1"], r["recall@5"], r["recall@10"]]])
    table(["attribute (zero-shot)", "accuracy", "chance"],
          [[n, m["accuracy"], m["chance"]] for n, m in r["zero_shot"].items()])
    scores = r["clip_style_score"]
    out("CLIPScore formula on this model's own embeddings: "
        + ", ".join(f"{k} {v}" for k, v in scores.items()) + ".", "")
    source(data["retrieval_and_zero_shot"])


def generative() -> None:
    data = load("generative")
    if not data:
        return
    out("## Generative models (32 px synthetic faces)", "",
        "The Fréchet distance uses features from a small attribute network trained on the same "
        "synthetic data. It is **not FID** and is only comparable within this table. Lower is "
        "better; precision is realism, recall is coverage.", "")
    order = ("vae", "gan", "diffusion_ddim50", "flow_matching", "autoencoder_from_prior",
             "latent_diffusion", "realnvp_on_latents", "vqvae_transformer")
    rows = []
    if "reference" in data:
        r = data["reference"]["result"]
        references = (("*real vs real*", "real_vs_real"), ("*uniform noise*", "uniform_noise"))
        for label, key in references:
            if r.get(key):
                m = r[key]
                rows.append([label, m["frechet_distance"], m["precision"], m["recall"], None,
                             None, None])
    for name in order:
        if name in data:
            m = data[name]["result"]
            rows.append([name, m["frechet_distance"], m["precision"], m["recall"],
                         m.get("sampling_ms_per_image"), m.get("train_seconds"),
                         f"{m['parameters']:,}" if "parameters" in m else None])
    table(["model", "Fréchet", "precision", "recall", "sampling ms/image", "train s",
           "parameters"], rows)
    if "vae" in data:
        source(data["vae"])
    if "samplers" in data:
        out("### Diffusion samplers (same network, fewer images)", "")
        table(["sampler", "samples", "Fréchet", "precision", "recall", "ms/image"],
              [[n, m["samples"], m["frechet_distance"], m["precision"], m["recall"],
                m["sampling_ms_per_image"]]
               for n, m in data["samplers"]["result"].items()])
    if "classifier_free_guidance" in data:
        out("### Classifier-free guidance", "",
            "Share of requested attributes the judge network finds in the samples.", "")
        r = data["classifier_free_guidance"]["result"]
        groups = list(next(iter(r.values()))["attribute_agreement"])
        table(["guidance", *groups, "Fréchet", "recall"],
              [[g, *[m["attribute_agreement"][k] for k in groups], m["frechet_distance"],
                m["recall"]] for g, m in r.items()])
    pictures = [("real", "Real"), *((n, n) for n in order),
                ("diffusion_guidance_1", "Diffusion, asked for attributes, guidance 1.0"),
                ("diffusion_guidance_3", "Diffusion, the same requests, guidance 3.0"),
                ("vae_reconstructions", "Top: real. Middle: VAE. Bottom: spatial autoencoder")]
    for name, label in pictures:
        if (REPO / "docs" / "assets" / f"gen_{name}.png").exists():
            out(f"**{label}**", "", f"![{label} samples](assets/gen_{name}.png)", "")


def inference() -> None:
    data = load("inference")
    if not data:
        return
    out("## Inference optimisation", "")
    if "runtimes" in data:
        r = data["runtimes"]["result"]
        out(f"{r['model']}, 64 px. ONNX vs PyTorch maximum output difference: "
            f"{r['onnx_parity_max_abs_difference']:.1e}.", "")
        table(["runtime", "file MB", "EER", "batch 1 p50 / p95 ms", "batch 32 images/s"],
              [[n, m["file_mb"], m["eer"], f"{m['batch_1']['p50_ms']:.2f} / "
                f"{m['batch_1']['p95_ms']:.2f}", m["batch_32"]["items_per_second"]]
               for n, m in r["rows"].items()])
        source(data["runtimes"])
    if "vit_dynamic_int8" in data:
        out("### Dynamic INT8 on the ViT", "")
        table(["variant", "file MB", "EER", "batch 1 p50 ms", "batch 32 images/s"],
              [[n, m["file_mb"], m["eer"], round(m["batch_1"]["p50_ms"], 2),
                m["batch_32"]["items_per_second"]]
               for n, m in data["vit_dynamic_int8"]["result"].items()])
    if "pruning" in data:
        r = data["pruning"]["result"]
        out(f"### Pruning ({r['method']})", "",
            "Zeros shrink the compressed file; dense hardware runs no faster.", "")
        table(["sparsity", "EER", "gzip KB"],
              [[n, m["eer"], m["gzip_kb"]] for n, m in r["rows_by_sparsity"].items()])
    if "distillation" in data:
        r = data["distillation"]["result"]
        out(f"### Distillation into a quarter-width student ({r['student_epochs']} epochs)", "")
        table(["model", "parameters", "EER", "CPU p50 ms"],
              [[n, f"{m['parameters']:,}", m["eer"], round(m["cpu_ms_p50"], 2)]
               for n, m in r["rows"].items()])
    if "product_models" in data:
        out("### The two models the app runs", "")
        table(["model and runtime", "p50 ms", "p95 ms"],
              [[n, round(m["p50_ms"], 2) if "p50_ms" in m else m.get("error"),
                round(m["p95_ms"], 2) if "p95_ms" in m else None]
               for n, m in data["product_models"]["result"].items()])
        source(data["product_models"])


def distributed() -> None:
    data = load("distributed")
    if not data:
        return
    out("## Data-parallel training on one machine (Gloo, CPU)", "")
    sections = sorted(data.values(), key=lambda s: s["result"]["processes"])
    table(["processes", "threads each", "images/s"],
          [[s["result"]["processes"], s["result"]["threads_per_process"],
            s["result"]["images_per_second"]] for s in sections])
    source(sections[-1])


def liveness() -> None:
    data = load("liveness")
    if "train_liveness" not in data:
        return
    r = data["train_liveness"]["result"]
    out("## Liveness on simulated head motion", "",
        f"{r['data']}; {r['test_clips']} test clips. “Noisier” adds landmark noise not seen "
        "in training. No real attack has been tested.", "")
    table(["method", "AUC", "AUC, noisier", "parameters"],
          [["geometry only", r["geometry_auc"], r["geometry_auc_noisier_landmarks"], None],
           ["LSTM", r["lstm_auc"], r["lstm_auc_noisier_landmarks"], r["lstm_parameters"]],
           ["Transformer", r["transformer_auc"], r["transformer_auc_noisier_landmarks"],
            r["transformer_parameters"]]])
    source(data["train_liveness"])


def app_features() -> None:
    data = load("app_features")
    if not data:
        return
    out("## Lab models inside the app", "")
    if "audit" in data:
        r = data["audit"]["result"]
        out("### Enrolment audit: finding double enrolments and wrong samples", "",
            f"{r['galleries_per_test']} small galleries per test with faults planted in them. "
            "`threshold` is the similarity rule with no learning; `mlp` learns from the same "
            "edge features as the graph networks but passes no messages. The networks train "
            "only on simulated galleries, so the last test is the one they have not seen.", "")
        tests = list(next(iter(r["methods"].values())))
        for test in tests:
            out(f"**Test: {test}**", "")
            table(["method", "duplicates precision", "recall", "F1", "wrong samples precision",
                   "recall", "F1"],
                  [[name, *[m[test][kind][key] for kind in ("duplicates", "suspects")
                            for key in ("precision", "recall", "f1")]]
                   for name, m in r["methods"].items()])
        source(data["audit"])
    if "quality_gate" in data:
        r = data["quality_gate"]["result"]
        out("### Face-quality gate: seven generative models", "",
            f"Each learns from {r['train_faces']} good drawn faces and is tested on "
            f"{r['test_faces']} unseen ones, clean and spoiled. AUROC 0.5 is guessing. A score "
            "is the distance from a typical good face in either direction.", "")
        models = r["models"]
        kinds = list(models["classic sharpness check"]["auroc"])
        table(["model", *kinds, "good faces turned away", "CPU ms/face", "train s"],
              [[n, *[m["auroc"][k] for k in kinds], m.get("good_faces_turned_away"),
                m.get("cpu_ms_per_face"), m.get("train_seconds")] for n, m in models.items()])
        out("The same models if only a high raw measurement (error or negative likelihood) "
            "counted as bad. Blurred and dark pictures are easier than real faces to "
            "reconstruct, so several models would have preferred them:", "")
        table(["model", *kinds],
              [[n, *[m["auroc_if_only_high_is_bad"][k] for k in kinds]]
               for n, m in models.items() if "auroc_if_only_high_is_bad" in m])
        source(data["quality_gate"])
    if "absence_forecast" in data:
        r = data["absence_forecast"]["result"]
        out("### Absence forecast in the app", "",
            f"{r['schools']} simulated schools; each method is scored on the latest fifth of "
            "the days. The app picks the best one per school on those same days, so the "
            "chosen method's score is a little optimistic. The simulator has friend groups "
            "by construction, so a graph has something to find.", "")
        table(["method", "log loss (mean ± std)"],
              [[n, f"{m['mean']:.4f} ± {m['std']:.4f}"] for n, m in r["log_loss"].items()])
        out("Chosen: " + ", ".join(r["chosen_each_time"]) + ".", "")
        source(data["absence_forecast"])
    if "pipeline" in data:
        r = data["pipeline"]["result"]
        out("### `finetune` then `optimize`", "",
            f"{r['data']}; training took {r['train_seconds']} s.", "")
        table(["model", "EER", "file MB", "CPU p50 ms", "registry decision"],
              [[n, m["eer"], m["file_mb"],
                round(m["cpu_ms_p50"], 2) if m.get("cpu_ms_p50") is not None else None,
                m.get("decision")] for n, m in r["rows"].items()])
        source(data["pipeline"])


def main() -> None:
    out("# Measured results", "",
        "Generated by `scripts/report.py` from `docs/results/*.json`. Every number comes from "
        "the command printed under its table.", "",
        "> All training and test data here is **synthetic** (cartoon faces, simulated "
        "attendance and head motion). These results compare methods and show the code learns. "
        "They are not accuracy figures for real people.", "",
        "Timings are from one Apple M6 laptop on battery with other programs running. Treat "
        "small differences as noise: identical architectures have measured tens of percent apart.",
        "")
    for section in (liveness, recognition, transfer, forecasting, text, multimodal, generative,
                    inference, distributed, app_features):
        section()
    (REPO / "docs" / "RESULTS.md").write_text("\n".join(lines).rstrip() + "\n")
    print(f"Wrote docs/RESULTS.md ({len(lines)} lines)")


if __name__ == "__main__":
    main()

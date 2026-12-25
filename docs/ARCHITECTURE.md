# Architecture

Two parts share one package. The **product** is what takes attendance; it needs NumPy and
OpenCV, plus FastAPI for the server. The **lab** is where the deep-learning techniques are
implemented, trained and measured; it needs PyTorch and never touches the attendance data.

The one bridge is the liveness model: `train-liveness` produces a small LSTM that the
product loads if PyTorch is installed, and falls back to a geometric score if not.

## Product: from camera frame to attendance record

```mermaid
flowchart LR
    frame[Camera frame or upload] --> detect[YuNet: faces + 5 landmarks]
    detect --> track[IoU tracker]
    track --> align[Align to 112x112]
    align --> embed[SFace: 128-d embedding]
    embed --> match[Open-set match: threshold + margin]
    match --> vote[3 of 5 frames agree]
    vote --> live{Liveness on?}
    live -- yes --> challenge[Random head turn, then a fresh frontal match]
    live -- no --> db[(SQLite)]
    challenge --> db
```

| Module | Role |
|---|---|
| `vision/detector.py`, `alignment.py`, `embedders.py` | Model wrappers. `--backend` picks SFace, a `torch:` checkpoint, or legacy dlib |
| `vision/matcher.py` | Best template per person; rejects below threshold or when two people are too close |
| `vision/quality.py`, `enrollment.py` | Refuses blurry, dark, small, turned, mixed-person and duplicate enrollments |
| `vision/tracker.py`, `pipeline.py` | Ties identity to a tracked face across frames; starts over if the face changes |
| `vision/liveness.py` | Parallax features, turn challenge, classifier, and the simulator that trains it |
| `db.py` | SQLite schema v2, migration from v1, deletion, safe CSV export |
| `zoo.py` | The two published models, pinned by URL commit and SHA-256 |

## Data

```mermaid
erDiagram
    people ||--o{ templates : has
    people ||--o{ attendance : has
    people { int id  text name  text created_at  text consent_at }
    templates { int id  int person_id  text model  blob embedding  real quality }
    attendance { int id  int person_id  text attended_at  text attendance_date
                 real score  real liveness  text source }
```

Templates record which model made them, and are only compared with the same model, so
changing embedders can never silently compare unrelated vector spaces. Version 1 databases
are migrated on first open; a copy is kept as `*.v1.bak` and is purged along with a person
when they are deleted.

## Interfaces

| Interface | Writes? | Notes |
|---|---|---|
| CLI (`app.py`) | yes | `enroll`, `run`, `delete`, `export`, `list`, `calibrate`, `drift`, `serve`, `mcp`, `ask` |
| HTTP API + dashboard | yes | API key for anything but loopback; custom header on writes; Host allowlist; upload limits |
| MCP server | **no** | Five read-only tools over a read-only database connection |
| Assistant (`ask`) | **no** | Offline keyword router by default; Claude with the same tools only if opted in |

The agent surfaces cannot enroll, delete or mark anyone. A prompt-injected name in the
database can at worst distort an answer, not change a record.

### Where data leaves the machine

Nowhere, unless you choose `ask --claude` or set `SA_AGENT=claude`. Then the question and
the tool results it needs (names, dates, times) are sent to the Claude API. Images and face
templates are never exposed to any tool.

## Lab

| Package | Contents |
|---|---|
| `models/` | ResNet, EfficientNet, ConvNeXt, ViT, norm layers, receptive fields, margin losses, transfer, attention with RoPE and KV cache, LSTM, TinyGPT, BPE, GCN/GraphSAGE/GAT, dual encoder |
| `generative/` | VAE, GAN, DDPM/DDIM with guidance, latent diffusion, flow matching, RealNVP, VQ-VAE + Transformer prior, metrics |
| `training/` | One trainer: AMP, accumulation, EMA, warmup + cosine, exact resume, DDP |
| `optimize/` | ONNX export and parity, INT8, pruning, distillation, p50/p95 benchmark |
| `mlops/` | Verification metrics, run tracking, model registry with a promotion gate, drift |
| `datasets/` | Synthetic faces and attendance, so nothing needs anyone's biometric data |

`scripts/` turns these into experiments; each writes its numbers and the command that
produced them to `docs/results/`.

## MLOps loop

```mermaid
flowchart LR
    data[Versioned data description] --> train[Trainer + run log]
    train --> evaluate[Held-out verification]
    evaluate --> register[Registry: file + SHA-256 + metrics]
    register --> gate{Beats production on the same data?}
    gate -- yes --> prod[Production]
    gate -- no --> keep[Stays a candidate]
    prod --> monitor[Drift on match scores: PSI + KS]
    monitor -- drifted --> data
```

The registry and drift monitor are file-based on purpose: no service to run for a
single-site deployment. Drift is computed on the app's own match scores (`app.py drift`),
so a new camera or lighting change shows up without storing any images.

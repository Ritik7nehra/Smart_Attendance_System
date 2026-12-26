# Architecture

Two parts share one package. The **product** is what takes attendance; it needs NumPy and
OpenCV, plus FastAPI for the server. The **lab** is where the deep-learning techniques are
implemented, trained and measured; its experiments in `scripts/` use generated data and never
touch the attendance database.

The product can also use lab models, if PyTorch is installed. Attendance works without them.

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
| `vision/detector.py`, `alignment.py`, `embedders.py` | Model wrappers. `--backend` picks SFace, the registry's production model, a `torch:` or `onnx:` file, or legacy dlib |
| `vision/matcher.py` | Best template per person; rejects below threshold or when two people are too close |
| `vision/quality.py`, `enrollment.py` | Refuses blurry, dark, small, turned, mixed-person and duplicate enrollments |
| `vision/tracker.py`, `pipeline.py` | Ties identity to a tracked face across frames; starts over if the face changes |
| `vision/liveness.py` | Parallax features, turn challenge, classifier, and the simulator that trains it |
| `db.py` | SQLite schema v3: migrations, erasure, corrections, history, backup and restore, safe CSV export |
| `evaluation.py` | False rejects and false accepts of the recognizer on a folder of consented photos |
| `zoo.py` | The two published models, pinned by URL commit and SHA-256 |

## Lab models inside the product

```mermaid
flowchart LR
    photos[Consented photos] --> finetune[finetune: DDP + ArcFace] --> optimize[optimize: ONNX, INT8] --> registry[(Model registry)]
    registry -- "--backend registry" --> embed[Embedder]
    photos --> gatetrain[train-quality] --> gate[Quality gate]
    gate --> loop[enroll / run / API]
    templates[(Stored embeddings)] --> audit[audit: link prediction]
    records[(Attendance records)] --> forecast[forecast: graph networks]
    chosen[Photos you pick] --> search[search: image-text embeddings]
```

| Module | Role |
|---|---|
| `training/recognizer.py` | Holds out whole people, trains, compares with SFace, registers; production needs EER ≤ 15% and a lower EER than the current model on the same data |
| `optimize/deploy.py` | ONNX export with a parity check, INT8, pruning, distillation; promotes the smallest variant within 0.001 EER of the original |
| `insights/audit.py` | Predicts "same person" links between stored templates with a network trained on simulated galleries |
| `insights/forecast.py` | Friends-who-arrive-together graph; picks whichever of five methods did best on the latest days |
| `generative/anomaly.py` | A face is unusual if its reconstruction error or likelihood is far from that of good faces, in either direction |
| `insights/search.py` | Ranks operator-provided photos against a description |

The audit, forecast and search read; none of them changes a record. The quality gate can only
make the product stricter: it rejects a face, never accepts one.

## Data

```mermaid
erDiagram
    people ||--o{ templates : has
    people ||--o{ attendance : has
    people ||..o{ audit_log : "mentioned in"
    people { int id  text name  text created_at  text consent_at }
    audit_log { int id  text at  text actor  text action  int person_id  text detail }
    templates { int id  int person_id  text model  blob embedding  real quality }
    attendance { int id  int person_id  text attended_at  text attendance_date
                 real score  real liveness  text source }
```

Templates record which model made them, and are only compared with the same model, so
changing embedders can never silently compare unrelated vector spaces.

Three rules keep records right while programs are running side by side:

- A person's id is never handed out again, so a program still holding an old id cannot record
  it against somebody new.
- A counter goes up whenever stored faces or names change. The camera loop reloads its gallery
  when it does, and checks once more before recording.
- The history (`audit_log`) has no names. It outlives a deletion, so `restore` can erase the
  same people from an older backup again.

Older databases are migrated on first open. A version 1 database is first copied to
`*.v1.bak`, and a restore keeps `*.before-restore`; a deleted person is removed from both.
Backups you make with `backup` are yours to look after.

## Interfaces

| Interface | Writes? | Notes |
|---|---|---|
| CLI (`app.py`) | yes | Attendance, corrections and data care, plus the lab-model commands above |
| HTTP API + dashboard | yes | API key for anything but loopback; custom header on writes; Host allowlist; upload limits; wrong keys slowed |
| MCP server | **no** | Five read-only tools over a read-only database connection; two more (enrollment check, forecast) if switched on |
| Assistant (`ask`) | **no** | Offline keyword router by default; Claude with the same tools only if opted in |

The agent surfaces cannot enroll, delete or mark anyone. A prompt-injected name in the
database can at worst distort an answer, not change a record.

### Where data leaves the machine

Nowhere, unless you choose `ask --claude`, set `SA_AGENT=claude` or connect an MCP client.
Then the question and the tool results it needs are sent to that model: names, dates, times,
and, only with `SA_ASSISTANT_INSIGHTS=1`, audit findings or absence estimates. Images and face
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

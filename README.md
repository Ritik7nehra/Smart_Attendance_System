# Smart Attendance

Face-recognition attendance that runs on your own computer, with a deep-learning lab built
around it: each technique is implemented, tested and measured, and the results are written
down with the commands that produced them.

| | What it is | Needs |
|---|---|---|
| **App** | Enroll, recognise, liveness check, SQLite records, CSV export | NumPy, OpenCV |
| **Server** | HTTP API, dashboard, MCP server, question-answering assistant | + FastAPI, MCP |
| **Lab** | CNNs, ViT, sequence, graph, multimodal and generative models; distributed training; inference optimisation; MLOps | + PyTorch, ONNX |

Read [Privacy and limits](#privacy-and-limits) before enrolling anyone.

## Quick start: take attendance

Python 3.10 or newer and a webcam.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py download-models      # ~39 MB, checksum-verified
```

```bash
python app.py enroll --name "Jane Doe" --consent   # SPACE to capture 5 samples, ESC cancels
python app.py run --liveness                       # Q quits
python app.py export --output attendance.csv
```

Other commands: `list`, `delete --name "Jane Doe"` (erases that person's templates and
records), `calibrate` (suggests a match threshold from your enrollments), `drift` (has the
match score shifted lately?). Use `--camera 1` for a second webcam.

`--liveness` works out of the box with a geometric check. With the lab's packages installed,
`python app.py train-liveness` (about a minute) adds a learned LSTM on top of it.

### Upgrading from the first version

Your database is migrated automatically and a copy is kept as `data/attendance.db.v1.bak`.
The old face encodings came from dlib and cannot be compared with the new model, so either
re-enroll (`enroll` with the same name adds a new template), or keep using the old ones:

```bash
pip install "face-recognition>=1.3,<2"
python app.py run --backend dlib
```

## Server, dashboard and agents

```bash
pip install -r requirements-full.txt
python app.py serve                          # dashboard at http://127.0.0.1:8000
python app.py ask "who was late this week?"  # works offline
python app.py mcp                            # read-only MCP server over stdio
```

**API.** Without `SA_API_KEY`, only requests from this machine are served, and writes need
an `X-Requested-With` header, which stops other web pages from posting to your local
server. To listen on the network set a long random `SA_API_KEY` (sent as `X-API-Key`), add
your host name to `SA_ALLOWED_HOSTS`, and put TLS in front. Interactive docs are at
`/docs`.

`POST /api/checkin` marks attendance from uploaded frames and has **no liveness check**:
anyone holding the key can send a photo. Use it only from a supervised kiosk you trust, and
use `run --liveness` where someone might cheat.

**MCP.** To let an MCP client such as Claude Desktop or Claude Code query attendance, point
it at the virtualenv's Python with the arguments `/absolute/path/app.py mcp`. It can list, summarise and look up; it cannot
enroll, delete or mark.

**Claude answers (optional).** `ask --claude`, or `SA_AGENT=claude` for the server, lets
Claude choose among those read-only tools for questions the keyword router cannot handle.
This sends the question, names, dates and times to the Claude API, and costs money.

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
python app.py ask --claude "which of our regulars has started slipping?"
```

The request uses `claude-opus-5-6` with server-side fallbacks (`fallbacks="default"`): if a
safety classifier declines a request, another Claude model may answer it. Opus 5.6 requires
30-day data retention on your API organisation.

**Docker** (server only, no camera access):

```bash
SA_API_KEY="$(openssl rand -hex 24)" docker compose up --build
```

The container starts with an empty data volume and no models. Fetch them once with
`docker compose exec attendance python app.py download-models`.

## The lab

```bash
pip install -r requirements-dev.txt
pytest -q
python scripts/train_recognition.py      # then benchmark_inference.py and transfer_learning.py
```

A backbone trained here can be plugged into the app with
`--backend torch:artifacts/recognition/resnet_nano.pt` (enroll and run with the same one).
It has only ever seen cartoon faces, so it is for studying the plumbing, not for real people.

### Topic map

Script names in the last column are lab experiments in `scripts/`
(`python scripts/<name>`). An `app.py` command means the attendance app uses it. The app's
default face recognizer is the pretrained SFace model, not one trained here.

| Topic | Code | Run with |
|---|---|---|
| **CNNs and vision** | | |
| ResNet, EfficientNet, ConvNeXt | [backbones.py](smart_attendance/models/backbones.py) | `train_recognition.py`; optional in the app with `--backend torch:…` |
| Vision Transformer trade-offs | [backbones.py](smart_attendance/models/backbones.py) | `train_recognition.py`; same option |
| Normalization layers | [norms.py](smart_attendance/models/norms.py) | `train_recognition.py` |
| Receptive fields | [receptive_field.py](smart_attendance/models/receptive_field.py) | `train_recognition.py` |
| Transfer learning | [transfer.py](smart_attendance/models/transfer.py) | `transfer_learning.py` |
| Margin losses (ArcFace, CosFace) | [heads.py](smart_attendance/models/heads.py) | `train_recognition.py` |
| **Sequence and attention** | | |
| Self-attention, Transformers, RoPE, KV cache | [attention.py](smart_attendance/models/attention.py) | `train_text.py` |
| Tokenization (BPE) | [tokenizer.py](smart_attendance/models/tokenizer.py) | `train_text.py` |
| Context windows | [sequence.py](smart_attendance/models/sequence.py) | `train_text.py` |
| LSTM against Transformer on streams and time series | [sequence.py](smart_attendance/models/sequence.py) | `train_sequences.py`, `train_liveness.py`; the LSTM is in the app after `app.py train-liveness` (`run --liveness`) |
| **Generative models** | | |
| DDPM, DDIM, classifier-free guidance | [diffusion.py](smart_attendance/generative/diffusion.py) | `train_generative.py` |
| Latent diffusion | [diffusion.py](smart_attendance/generative/diffusion.py), [vae.py](smart_attendance/generative/vae.py) | `train_generative.py` |
| VAEs | [vae.py](smart_attendance/generative/vae.py) | `train_generative.py` |
| GANs | [gan.py](smart_attendance/generative/gan.py) | `train_generative.py` |
| Flow-based: RealNVP, flow matching | [flow.py](smart_attendance/generative/flow.py), [diffusion.py](smart_attendance/generative/diffusion.py) | `train_generative.py` |
| Autoregressive: VQ-VAE with a Transformer, small GPT | [autoregressive.py](smart_attendance/generative/autoregressive.py), [sequence.py](smart_attendance/models/sequence.py) | `train_generative.py`, `train_text.py` |
| FID-style and CLIPScore-style metrics ¹ | [metrics.py](smart_attendance/generative/metrics.py), [multimodal.py](smart_attendance/models/multimodal.py) | `train_generative.py`, `train_multimodal.py` |
| **Graph and multimodal** | | |
| Message passing: GCN, GraphSAGE, GAT | [graph.py](smart_attendance/models/graph.py) | `train_sequences.py` |
| Image-text embeddings | [multimodal.py](smart_attendance/models/multimodal.py) | `train_multimodal.py` |
| **Distributed training and inference** | | |
| Exponential moving average of weights | [engine.py](smart_attendance/training/engine.py) | `train_generative.py` |
| Mixed precision, gradient accumulation, resume | [engine.py](smart_attendance/training/engine.py) | `pytest tests/test_training.py`; no script turns them on |
| Data-parallel training (DDP) ² | [distributed.py](smart_attendance/training/distributed.py) | `distributed_demo.py` |
| ONNX, INT8, pruning, distillation, latency | [optimize/](smart_attendance/optimize/) | `benchmark_inference.py` |
| **MLOps, deployment and agents** | | |
| Run tracking, model registry, verification metrics | [mlops/](smart_attendance/mlops/) | `train_recognition.py` |
| Drift check | [drift.py](smart_attendance/mlops/drift.py) | `app.py drift` |
| CI | [ci.yml](.github/workflows/ci.yml) | pushes to `main` and pull requests |
| Web API and dashboard | [serving/](smart_attendance/serving/) | `app.py serve` |
| Docker ³ | [Dockerfile](Dockerfile), [compose](docker-compose.yml) | `docker compose up` |
| MCP server | [mcp_server.py](smart_attendance/agent/mcp_server.py) | `app.py mcp` |
| Claude tool use, offline fallback | [assistant.py](smart_attendance/agent/assistant.py), [tools.py](smart_attendance/agent/tools.py) | `app.py ask` |

¹ Fréchet distance and the CLIPScore formula on features from models trained here, not
Inception or OpenAI CLIP, so the numbers cannot be compared with published ones.  
² Tried only as CPU processes on one machine. There is no model parallelism.  
³ The image has not been built yet.

Measured numbers: [docs/RESULTS.md](docs/RESULTS.md). Why things are built this way:
[docs/STUDY_NOTES.md](docs/STUDY_NOTES.md). Structure: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
Models and their limits: [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

The lab trains on **synthetic** faces and attendance, so no one's biometric data is needed.
Its scores show that the code learns and how methods compare on that data; they are not
accuracy figures for real people.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `SA_DATA_DIR` | `data/` in the project folder | Database and models |
| `SA_MODEL_DIR` | `$SA_DATA_DIR/models` | Models only |
| `SA_MATCH_THRESHOLD` | `0.363` | Minimum cosine similarity |
| `SA_MATCH_MARGIN` | `0.04` | Required lead over the second-best person |
| `SA_DETECTOR_SCORE` | `0.8` | Minimum face-detection confidence |
| `SA_API_KEY`, `SA_ALLOWED_HOSTS` | unset | Network access to the API |
| `SA_AGENT` | unset | `claude` to let the server's `/api/ask` use Claude |
| `SA_MLFLOW_URI` | unset | Mirror training runs to MLflow |

## Privacy and limits

- Face templates are biometric data. Get explicit consent (`--consent` records it), offer a
  non-biometric alternative, and follow the law where you are.
- Everything stays on your machine unless you opt into Claude answers. `data/` is ignored by
  Git. The database is **not encrypted**; use full-disk encryption.
- Liveness mainly stops still photos. A replayed video can get through.
- Recognition can be wrong, and error rates can differ between groups of people. Keep a
  human check on anything that matters.
- The new camera flow has only been tested on image files, never on a live webcam. Try it
  with your own camera before relying on it.

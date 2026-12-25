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

| Topic | Code | Experiment |
|---|---|---|
| ResNet, EfficientNet, ConvNeXt, ViT, normalisation, receptive fields, margin losses | `models/` | `train_recognition.py` |
| Transfer learning (and when it hurts) | `models/transfer.py` | `transfer_learning.py` |
| Attention, RoPE, KV cache, BPE, context windows, TinyGPT | `models/attention.py`, `sequence.py`, `tokenizer.py` | `train_text.py` |
| LSTM and Transformer on time series; GCN, GraphSAGE, GAT | `models/sequence.py`, `graph.py` | `train_sequences.py` |
| Contrastive image-text embeddings | `models/multimodal.py` | `train_multimodal.py` |
| VAEs, GAN, DDPM/DDIM, latent diffusion, flow matching, RealNVP, VQ-VAE + autoregression | `generative/` | `train_generative.py` |
| Mixed precision, accumulation, EMA, exact resume, DDP | `training/` | `distributed_demo.py` |
| ONNX, INT8, pruning, distillation, latency percentiles | `optimize/` | `benchmark_inference.py` |
| Verification metrics, run tracking, model registry, drift | `mlops/` | used by all of the above |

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

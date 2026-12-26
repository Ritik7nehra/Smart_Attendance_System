# Smart Attendance

Face-recognition attendance that runs on your own computer, with a deep-learning lab built
around it: each technique is implemented, tested and measured, and the results are written
down with the commands that produced them.

**[Live demo](https://ritik7nehra-smart-attendance.hf.space)**: the dashboard on made-up
data, read-only, on [Hugging Face](https://huggingface.co/spaces/Ritik7nehra/smart-attendance).
If it has been asleep, give it a few minutes to wake.

| | What it is | Needs |
|---|---|---|
| **App** | Enroll, recognise, liveness check, SQLite records, CSV export | NumPy, OpenCV |
| **Server** | HTTP API, dashboard, MCP server, question-answering assistant | + FastAPI, MCP |
| **Extras** | Retrain and shrink the recognizer, enrollment audit, absence estimate, face-quality gate, photo search | + PyTorch, ONNX |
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
it at the virtualenv's Python with the arguments `/absolute/path/app.py mcp`. It can list,
summarise, look up, run the enrollment audit and estimate absences; it cannot enroll, delete
or mark.

**Claude answers (optional).** `ask --claude`, or `SA_AGENT=claude` for the server, lets
Claude choose among those read-only tools for questions the keyword router cannot handle.
This sends the question, names, dates and times to the Claude API, including audit findings
or absence estimates about named people if you ask for them, and costs money.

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

**Hugging Face Space.** The live demo is [deploy/huggingface](deploy/huggingface/): a Gradio
app on free ZeroGPU hardware that serves made-up data and refuses every write. It fetches this
repository at the commit named in `app.py`, so change that line to publish newer code, then
upload the folder's four files to the Space.

## Lab models inside the app

These need `pip install -r requirements-full.txt`; the Docker image has no PyTorch. Every
training command also takes `--synthetic` in place of `--data`, to try it on drawn faces.

| Command | What it does | Model |
|---|---|---|
| `finetune --data photos/` | Trains a recognizer on `photos/<person>/<photo>.jpg` | ResNet and other backbones with ArcFace; `--processes 2` for data-parallel |
| `optimize --data photos/` | Exports it to ONNX and INT8; `--distill`, `--prune 0.5` | keeps the smallest version that loses at most 0.1 points of error rate (`--max-loss`) |
| `models` | Lists registered recognizers and which is in production | model registry |
| `audit` | Same person under two names? Another face among someone's samples? | GraphSAGE link predictor (`--method gcn`, `gat`, `mlp`, `threshold`) |
| `forecast` | Who may be absent on the next school day | GCN, GraphSAGE, GAT and simpler baselines; the best is used |
| `train-quality --data photos/` | Learns what a good face crop looks like | RealNVP (`--model vae`, `gan`, `diffusion`, `latent_diffusion`, `flow_matching`, `vqvae`) |
| `train-search --data photos/` | Learns from photos with descriptions in `photos/captions.tsv` | image-text dual encoder |
| `search a face with glasses --photos some/` | Ranks a folder against a description | |

```bash
python app.py finetune --data photos/
python app.py run --backend registry       # the production model; enroll with the same first
python app.py run --quality-gate realnvp   # ignore faces the quality model finds unusual
```

The audit and forecast are also on the dashboard, in `ask` ("any duplicate enrollments?",
"who is likely to be absent tomorrow?") and in the MCP server. Photo search and the model in
use are on the dashboard.

What to expect:

- **Your own recognizer** is scored on people held out from training, next to SFace on the
  same faces. It reaches production only with an error rate of 15% or less that is lower than
  the current one's. A few hundred photos are unlikely to beat SFace, which stays the
  default. Templates are tied to the exact weights, so re-enroll after retraining.
- **Audit findings and absence estimates** are leads to check with people, not proof.
  Comparing networks for the forecast needs 45 school days and 20 people; before that it
  uses each person's recent absence rate.
- **The quality gate** needs at least 200 face crops of your own; the app refuses one trained
  on drawn faces. On drawn faces RealNVP catches covered faces and non-faces, not blur or
  darkness, which enrollment already checks. With a few hundred crops instead of thousands it
  misses far more. It has not been tried on real photographs.
- **Photo search** looks only at the folder or uploads you give it, never at attendance data.
  Trained on drawn faces, it guesses on real photographs.

## The lab

```bash
pip install -r requirements-dev.txt
pytest -q
python scripts/train_recognition.py      # then benchmark_inference.py and transfer_learning.py
python scripts/evaluate_app_features.py  # measures the features built into the app
```

A backbone trained here can be plugged into the app with
`--backend torch:artifacts/recognition/resnet_nano.pt` (enroll and run with the same one).
It has only ever seen cartoon faces, so it is for studying the plumbing, not for real people.

### Topic map

Script names in the last column are lab experiments in `scripts/`
(`python scripts/<name>`). An `app.py` command means the attendance app can use it. The app's
default face recognizer is the pretrained SFace model, not one trained here.

| Topic | Code | Run with |
|---|---|---|
| **CNNs and vision** | | |
| ResNet, EfficientNet, ConvNeXt | [backbones.py](smart_attendance/models/backbones.py) | `train_recognition.py`; `app.py finetune`, then `--backend registry` |
| Vision Transformer trade-offs | [backbones.py](smart_attendance/models/backbones.py) | `train_recognition.py`; same option |
| Normalization layers | [norms.py](smart_attendance/models/norms.py) | `train_recognition.py` |
| Receptive fields | [receptive_field.py](smart_attendance/models/receptive_field.py) | `train_recognition.py` |
| Transfer learning | [transfer.py](smart_attendance/models/transfer.py) | `transfer_learning.py`; `app.py finetune --init` |
| Margin losses (ArcFace, CosFace) | [heads.py](smart_attendance/models/heads.py) | `train_recognition.py` |
| **Sequence and attention** | | |
| Self-attention, Transformers, RoPE, KV cache | [attention.py](smart_attendance/models/attention.py) | `train_text.py` |
| Tokenization (BPE) | [tokenizer.py](smart_attendance/models/tokenizer.py) | `train_text.py` |
| Context windows | [sequence.py](smart_attendance/models/sequence.py) | `train_text.py` |
| LSTM against Transformer on streams and time series | [sequence.py](smart_attendance/models/sequence.py) | `train_sequences.py`, `train_liveness.py`; the LSTM is in the app after `app.py train-liveness` (`run --liveness`) |
| **Generative models** | | |
| DDPM, DDIM, classifier-free guidance | [diffusion.py](smart_attendance/generative/diffusion.py) | `train_generative.py`; `app.py train-quality --model diffusion` (no guidance) |
| Latent diffusion | [diffusion.py](smart_attendance/generative/diffusion.py), [vae.py](smart_attendance/generative/vae.py) | `train_generative.py`; `train-quality --model latent_diffusion` |
| VAEs | [vae.py](smart_attendance/generative/vae.py) | `train_generative.py`; `train-quality --model vae` |
| GANs | [gan.py](smart_attendance/generative/gan.py) | `train_generative.py`; `train-quality --model gan` |
| Flow-based: RealNVP, flow matching | [flow.py](smart_attendance/generative/flow.py), [diffusion.py](smart_attendance/generative/diffusion.py) | `train_generative.py`; `train-quality` (RealNVP is the default) |
| Autoregressive: VQ-VAE with a Transformer, small GPT | [autoregressive.py](smart_attendance/generative/autoregressive.py), [sequence.py](smart_attendance/models/sequence.py) | `train_generative.py`, `train_text.py`; VQ-VAE as `train-quality --model vqvae` |
| FID-style and CLIPScore-style metrics ¹ | [metrics.py](smart_attendance/generative/metrics.py), [multimodal.py](smart_attendance/models/multimodal.py) | `train_generative.py`, `train_multimodal.py` |
| **Graph and multimodal** | | |
| Message passing: GCN, GraphSAGE, GAT | [graph.py](smart_attendance/models/graph.py), [insights/](smart_attendance/insights/) | `train_sequences.py`; `app.py audit`, `app.py forecast` |
| Image-text embeddings | [multimodal.py](smart_attendance/models/multimodal.py), [search.py](smart_attendance/insights/search.py) | `train_multimodal.py`; `app.py train-search`, `app.py search` |
| **Distributed training and inference** | | |
| Exponential moving average of weights | [engine.py](smart_attendance/training/engine.py) | `train_generative.py` |
| Mixed precision, gradient accumulation, resume | [engine.py](smart_attendance/training/engine.py) | `pytest tests/test_training.py`; no script turns them on |
| Data-parallel training (DDP) ² | [distributed.py](smart_attendance/training/distributed.py), [recognizer.py](smart_attendance/training/recognizer.py) | `distributed_demo.py`; `app.py finetune --processes 2` |
| ONNX, INT8, pruning, distillation, latency | [optimize/](smart_attendance/optimize/) | `benchmark_inference.py`; `app.py optimize` |
| **MLOps, deployment and agents** | | |
| Run tracking, model registry, verification metrics | [mlops/](smart_attendance/mlops/) | `train_recognition.py`; `app.py finetune`, `optimize`, `models` |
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
| `SA_BACKEND` | `sface` | Face recognizer: `sface`, `registry`, `torch:<file>`, `onnx:<file>` or `dlib` |
| `SA_QUALITY_GATE` | unset | Quality model that must accept a face, e.g. `realnvp` |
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
- The audit and absence estimate name people. Do not act on either without checking.
- The new camera flow has only been tested on image files, never on a live webcam. Try it
  with your own camera before relying on it.

<div align="center">

# Smart Attendance

**Face-recognition attendance that runs on your own computer,<br>
with a deep-learning lab whose models plug back into the app.**

<a href="https://github.com/Ritik7nehra/Smart_Attendance_System/actions/workflows/ci.yml"><img src="https://github.com/Ritik7nehra/Smart_Attendance_System/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
<img src="https://img.shields.io/badge/python-3.11%2B-3776AB" alt="Python 3.11 or newer">
<a href="https://ritik7nehra-smart-attendance.hf.space"><img src="https://img.shields.io/badge/live%20demo-Hugging%20Face-ffcc4d" alt="Live demo on Hugging Face"></a>

### [▶ Try the live demo](https://ritik7nehra-smart-attendance.hf.space)

<a href="https://ritik7nehra-smart-attendance.hf.space"><img src="docs/assets/readme/tour.gif" width="800" alt="Tour of the dashboard's pages: overview, one person's calendar, who may be absent, enrollment mistakes found, photo search, questions answered and lab results"></a>

<sub>The app's own dashboard on made-up data, with a page for each feature. The demo is read-only; if it has been asleep, give it a few minutes to wake.</sub>

**[See it work](#see-it-work)** · **[What makes it different](#what-makes-it-different)** · **[Results](#results)** · **[Quick start](#quick-start)** · **[Privacy and limits](#privacy-and-limits)**

</div>

### What has been measured, and what has not

| Question | Answer |
|---|---|
| How accurate is the recognizer the app runs (SFace) on real people? | **Not measured here.** Its [authors report 0.994](https://github.com/opencv/opencv_zoo/blob/main/models/face_recognition_sface/README.md) on the LFW benchmark. Measure your own with `python app.py evaluate` |
| Does it work equally well across skin tones, ages and cameras? | **Not measured.** `evaluate` compares whatever conditions you give it |
| Can the head-turn check be fooled? | **Yes**, by a replayed video. It has only been tested on simulated motion |
| Do deletion, consent and corrections behave? | Covered by tests that run without any real face |
| How good are the models trained in the lab? | Measured on **drawn faces and simulations only**: see [Results](#results) |

Read [Privacy and limits](#privacy-and-limits) before enrolling anyone.

## What makes it different

| What | How |
|---|---|
| 🔌 **The research is wired into the product** | Graph networks look for enrollment mistakes and estimate absences, a generative model turns away odd face crops, and an image-text model finds photos by description. Each is one command. |
| 🏁 **Models have to earn their place** | A newly trained recognizer goes into production only with an error rate of 15% or less that beats the current one. Shrinking keeps the smallest version that loses at most 0.1 points. |
| 🧾 **Numbers come with their commands** | Scripts write results to JSON; [the report](docs/RESULTS.md) and the charts below are generated from it. |
| 🎭 **Nobody's face is needed to try it** | The lab trains on drawn faces, simulated attendance and simulated head motion. |
| 🏠 **Your data stays with you** | Face templates live in a local database. Attendance details reach an AI service only if you turn on Claude answers or connect an MCP client. |
| 🙋 **Nobody has to give their face** | Anyone can be marked and corrected by hand, and the app keeps a history of who was added, changed or erased. |
| 💬 **Four ways to ask** | Dashboard, command line, MCP server for AI assistants, and Claude tool use with an offline fallback. |

## How it works

```mermaid
flowchart TD
    cam["Webcam frame"] --> det["YuNet finds faces"]
    det --> gate{{"Quality gate (optional)"}}
    gate --> emb["SFace embeds the face"]
    emb --> match["Same match over several frames"]
    match --> live{{"Head-turn check (optional)"}}
    live --> db[("SQLite, once a day")]
    db --> out["Dashboard, CLI, MCP, questions"]

    gen["Generative model"] -. "learns good faces" .-> gate
    reg[("Your own recognizer")] -. "can replace SFace" .-> emb
    lstm["LSTM"] -. "head motion" .-> live
    db -.-> gnn["Graph networks: audit, forecast"] -.-> out
    clip["Image-text model: photo search"] -.-> out

    classDef lab stroke-dasharray: 5 4
    class reg,gen,lstm,gnn,clip lab
```

Solid boxes are the everyday path. Dashed boxes come from the lab.

## See it work

Everything here is real output on made-up data: 36 invented people and drawn faces. The
dashboard gives each feature its own page and address. Open any item.

<details open>
<summary><b>📊 Today at a glance</b></summary>
<br>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/overview-dark.png">
  <img src="docs/assets/readme/overview-light.png" width="800" alt="Overview page: 25 present, 11 absent, 79% average attendance, a chart of people present per school day and the latest arrivals">
</picture>
</details>

<details>
<summary><b>👤 One person's record</b>: calendar, typical arrival and last visit</summary>
<br>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/person-dark.png">
  <img src="docs/assets/readme/person-light.png" width="800" alt="Page for Omar Z.: 61% attendance over eight weeks, typical arrival 08:41 and a calendar of days present and absent">
</picture>

```text
$ python app.py ask "how was Omar Z. this week?"
[offline keyword router]
Omar Z., 2026-12-21 to 2026-12-26: present 5 day(s), absent 1 (2026-12-25).
```
</details>

<details>
<summary><b>✋ Marked by hand</b>: for anyone without face data, or when the camera is wrong</summary>
<br>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/corrections-dark.png">
  <img src="docs/assets/readme/corrections-light.png" width="800" alt="Corrections page: a form to mark or remove a record by hand with a reason, a field to add someone without face data, and the start of the change history">
</picture>
</details>

<details>
<summary><b>🔮 Who may be absent tomorrow</b>: a graph network learns from friend groups</summary>
<br>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/forecast-dark.png">
  <img src="docs/assets/readme/forecast-light.png" width="800" alt="Forecast page: estimated chance of absence from 54% down to 33%, and five methods compared by log loss">
</picture>

The app tries five methods on recent days and uses the one with the lowest log loss:

```text
$ python app.py forecast
Chance of absence on 2026-12-28, method: gcn, from 71 school day(s)
  on recent days, rate  log loss 0.5722
  on recent days, mlp   log loss 0.5531
  on recent days, gcn   log loss 0.5381
  on recent days, sage  log loss 0.5613
  on recent days, gat   log loss 0.5681
    54%  Quinn O.
    54%  Rohan J.
    54%  Sofia C.
    54%  Tariq N.
    33%  Chloe R.
    ...
```
</details>

<details>
<summary><b>🕵️ Catching enrollment mistakes</b>: one person under two names, or a friend's face in the wrong record</summary>
<br>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/audit-dark.png">
  <img src="docs/assets/readme/audit-light.png" width="800" alt="Two findings: A. Kay and Aarav K. look like one person; a sample under Bella M. looks like Carlos D.">
</picture>

Both mistakes were planted in the demo data, and both are found:

```text
$ python app.py audit
Checked 180 face sample(s) of 36 people with the sage method.
  Possibly one person under two names: A. Kay and Aarav K. (confidence 100%)
  Bella M., sample 5, looks like Carlos D.
These are leads to check with the people concerned, not proof. Nothing was changed.
```
</details>

<details>
<summary><b>🔎 Finding a photo by description</b></summary>
<br>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/search-dark.png">
  <img src="docs/assets/readme/search-light.png" width="800" alt="Photo search page: drawn faces ranked for a face with glasses and red hair, the best three outlined">
</picture>

```text
$ python app.py train-search --synthetic
$ python app.py demo-photos --out faces
$ python app.py search "a face with glasses and red hair" --photos faces
This model learned from drawn faces; on real photographs it guesses.
 0.91  faces/face_035.png
 0.87  faces/face_002.png
 0.85  faces/face_034.png
 0.54  faces/face_013.png
 0.53  faces/face_037.png
```

Scores vary a little from one training run to the next.
</details>

<details>
<summary><b>💬 Asking in plain words</b></summary>
<br>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/ask-dark.png">
  <img src="docs/assets/readme/ask-light.png" width="800" alt="Ask page: who was late this week and whether anyone is enrolled twice, both answered">
</picture>

```text
$ python app.py ask "who was late this week?"
[offline keyword router]
7 arrival(s) after 09:00 between 2026-12-21 and 2026-12-26: Elif S. 2026-12-25 09:03; Ira L.
2026-12-25 09:04; Hugo N. 2026-12-25 09:04; Chloe R. 2026-12-25 09:04; A. Kay 2026-12-25 09:05;
Gia P. 2026-12-25 09:05; Jade L. 2026-12-26 09:01.
```
</details>

<details>
<summary><b>🏋️ Training, shrinking and promoting your own recognizer</b></summary>

```text
$ python app.py finetune --synthetic
Training resnet_nano on 9600 images of 400 people with 1 process(es)...
held-out people: error rate 0.21%, accepted at 1-in-1000 false accepts 99.5%
registry version 1: Version 1 is now production.
Trained on drawn faces: this exercises the pipeline and will not recognise people.

$ python app.py optimize --synthetic
original error rate 0.21%; steps: export only
  onnx-fp32    5.11 MB     1.23 ms  error rate 0.21%
  onnx-int8    1.36 MB     0.52 ms  error rate 0.21%
Version 2 is now production.
```
</details>

<details>
<summary><b>🛡️ Turning away faces that look wrong</b></summary>
<br>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/quality-gate-dark.svg">
  <img src="docs/assets/readme/quality-gate-light.svg" width="760" alt="The quality gate rejects 1.5% of good faces and catches 98.3% of half-covered, 99.3% of noisy, 100% of scrambled, 3.7% of blurred and 4% of dark ones">
</picture>
</details>

<details>
<summary><b>🎨 Faces the generative models draw</b></summary>
<br>
<table>
  <tr>
    <th>Real drawn faces</th><th>GAN</th><th>VQ-VAE + Transformer</th>
  </tr>
  <tr>
    <td><img src="docs/assets/gen_real.png" width="260" alt="Real drawn faces"></td>
    <td><img src="docs/assets/gen_gan.png" width="260" alt="Faces from the GAN"></td>
    <td><img src="docs/assets/gen_vqvae_transformer.png" width="260" alt="Faces from the VQ-VAE with a Transformer"></td>
  </tr>
  <tr>
    <th>Diffusion (DDIM, 50 steps)</th><th>Flow matching</th><th>VAE</th>
  </tr>
  <tr>
    <td><img src="docs/assets/gen_diffusion_ddim50.png" width="260" alt="Faces from the diffusion model"></td>
    <td><img src="docs/assets/gen_flow_matching.png" width="260" alt="Faces from flow matching"></td>
    <td><img src="docs/assets/gen_vae.png" width="260" alt="Faces from the VAE"></td>
  </tr>
</table>

Classifier-free guidance: the same requests for particular attributes, weakly and strongly
guided. The share of samples with the requested hair colour rises from 65% to 96%.

<table>
  <tr><th>Guidance 1.0</th><th>Guidance 3.0</th></tr>
  <tr>
    <td><img src="docs/assets/gen_diffusion_guidance_1.png" width="390" alt="Diffusion samples at guidance 1"></td>
    <td><img src="docs/assets/gen_diffusion_guidance_3.png" width="390" alt="Diffusion samples at guidance 3"></td>
  </tr>
</table>
</details>

## Results

All training and test data is **synthetic**. These figures compare methods and show the code
learns; they are not accuracy figures for real people. Every table and its command is in
[docs/RESULTS.md](docs/RESULTS.md).

**Friendships help predict absence.** GraphSAGE comes out ahead of every method that looks at
one person at a time. The simulator builds friend groups in, so there is something to find.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/forecast-dark.svg">
  <img src="docs/assets/readme/forecast-light.svg" width="760" alt="Absence forecasting AUC: GraphSAGE 0.662, GAT 0.644, GCN 0.641, LSTM 0.641, others 0.573 to 0.637">
</picture>

**One backbone clearly won this run.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/recognition-dark.svg">
  <img src="docs/assets/readme/recognition-light.svg" width="760" alt="Error rate: resnet_nano 0.21%, vit_nano 2.08%, efficientnet_nano 2.52%, convnext_nano 4.06%">
</picture>

**INT8 makes it about four times faster on the CPU.** The Mac's own accelerator is faster still.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/inference-dark.svg">
  <img src="docs/assets/readme/inference-light.svg" width="760" alt="Milliseconds per face: PyTorch CPU 3.20 and 2.18, GPU 1.21, ONNX FP32 2.21, ONNX INT8 0.55, CoreML 0.32">
</picture>

**Without guidance, the GAN and the VQ-VAE come closest to the real faces.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/generative-dark.svg">
  <img src="docs/assets/readme/generative-light.svg" width="760" alt="Fréchet distance, lower is better: GAN 48.7, VQ-VAE 52.9, diffusion 69.3, flow matching 74.5, VAE 104.2, latent diffusion 116.4, RealNVP 149.8, autoencoder 237.8">
</picture>

### Where the simple method won

Not everything clever paid off, and that is worth knowing:

- **A keyword router beat the trained Transformer** at understanding reworded questions: 70%
  against 46%, on 50 paraphrases. The app ships the router.
- **A plain similarity threshold beat the graph networks** at spotting wrong samples in a face
  model's embeddings: F1 0.93 against 0.91 for GraphSAGE. GraphSAGE was still better at
  finding duplicate people there (0.66 against 0.61).
- **A classic sharpness check beat the generative quality gate** on blur and darkness (AUROC
  1.00 and 0.99 against 0.63 and 0.55), though it is no use against noise.

<details>
<summary><b>More measurements</b></summary>

| What | Result |
|---|---|
| Liveness on noisier simulated head motion | LSTM AUC 0.978, geometry alone 0.927 |
| Distillation into a quarter-width model | error rate 1.79% trained on labels, 0.71% distilled |
| KV cache in the small GPT | 2,958 tokens/s with it, 420 without |
| Data-parallel training on one machine | 237 images/s with 1 process, 416 with 4 |
| DDIM against DDPM sampling | 50 steps are about 20× faster than 1,000, at similar quality |
| Image-text retrieval on unseen drawn faces | recall@1 0.525, recall@5 1.0 |

</details>

## Quick start

Python 3.11 or newer.

```bash
git clone https://github.com/Ritik7nehra/Smart_Attendance_System.git
cd Smart_Attendance_System
python3 -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
```

### Try it without a webcam

Fill a separate folder with the demo's made-up school, then open the dashboard (macOS and
Linux):

```bash
pip install -r requirements-full.txt
SA_DATA_DIR=data/demo PYTHONPATH=.:deploy/huggingface python -c \
    "import demo; from smart_attendance.config import Settings; demo.seed(Settings())"
SA_DATA_DIR=data/demo python app.py train-search --synthetic   # for photo search
SA_DATA_DIR=data/demo python app.py demo-photos --out data/demo/faces
SA_DATA_DIR=data/demo python app.py serve                      # http://127.0.0.1:8000
```

The `demo.seed` command **replaces everyone stored in its folder**, so keep
`SA_DATA_DIR=data/demo` on it. To try photo search, choose the pictures in `data/demo/faces`.

### Take attendance

With a webcam, and only the light requirements:

```bash
pip install -r requirements.txt
python app.py download-models      # ~39 MB, checksum-verified
```

```bash
python app.py enroll --name "Jane Doe" --consent   # SPACE to capture 5 samples, ESC cancels
python app.py run --liveness                       # Q quits
python app.py export --output attendance.csv
```

Use `--camera 1` for a second webcam. If the webcam stops giving frames, `run` reopens it a
few times and then exits with an error.

**Without face recognition.** For anyone who does not want it, or whom it fails:

```bash
python app.py add-person --name "Sam Lee"                       # no photo, no face data
python app.py mark --name "Sam Lee" --reason "signed register"  # --date and --time optional
python app.py unmark --name "Sam Lee" --date 2026-12-24         # remove a wrong record
python app.py remove-face --name "Jane Doe"                     # erase the face, keep the records
python app.py history                                           # who was added, changed or erased
```

**Looking after the data:**

```bash
python app.py backup --output backups/today.db   # safe while the camera is running
python app.py restore backups/today.db           # people erased since stay erased
python app.py purge --older-than 365             # your retention limit, in days
python app.py delete --name "Jane Doe"           # erase templates and records
```

A backup holds names and face data. `delete` cannot reach copies you made, only the ones the
app keeps; `restore` erases again anyone deleted since the backup was made.

**Measuring recognition on your own people**, who have agreed to it:

```bash
python app.py evaluate --data photos/ --output report.json
```

Put each person's photos in `photos/<person>/`: the first five by name enroll, the rest are
tested. Add folders such as `photos/<person>/dim/` or `.../glasses/` to compare conditions. It
reports how often an enrolled person gets no name or the wrong one, and how often someone not
enrolled is given a name, with intervals. The report holds counts, not names or photos. Keep the
photos out of Git.

Also: `list`, `calibrate` (suggests a match threshold from your enrollments) and `drift` (has
the match score shifted lately?).

`--liveness` asks for a head turn and checks that the nose moves like part of a real head.
It stops turned photos in simulation but **not a replayed video**; see the
[measured limits](docs/MODEL_CARD.md#known-limits). Three failed tries lock that person out
for five minutes. `python app.py train-liveness` adds a learned LSTM as a second opinion, but
in simulation it has never changed a decision.

<details>
<summary><b>Upgrading from the first version</b></summary>

Your database is migrated automatically and a copy is kept as `data/attendance.db.v1.bak`.
The old face encodings came from dlib and cannot be compared with the new model, so either
re-enroll (`enroll` with the same name adds a new template), or keep using the old ones:

```bash
pip install "face-recognition>=1.3,<2"
python app.py run --backend dlib
```
</details>

### What each layer needs

| | What it is | Needs |
|---|---|---|
| **App** | Enroll, recognise, liveness check, SQLite records, CSV export | NumPy, OpenCV |
| **Server** | HTTP API, dashboard, MCP server, question-answering assistant | + FastAPI, MCP |
| **Extras** | Retrain and shrink the recognizer, enrollment audit, absence estimate, face-quality gate, photo search | + PyTorch, ONNX |
| **Lab** | CNNs, ViT, sequence, graph, multimodal and generative models; distributed training; inference optimisation; MLOps | + PyTorch, ONNX |

## Server, dashboard and agents

```bash
pip install -r requirements-full.txt
python app.py serve                          # dashboard at http://127.0.0.1:8000
python app.py ask "who was late this week?"  # works offline
python app.py mcp                            # read-only MCP server over stdio
```

The dashboard's pages are Overview, Attendance (with a page for each person), Corrections
(mark by hand, and the history), Forecast, Enrollment check, Photo search, Ask, Lab results, Model and How it works. Lab results reads
`docs/results/`, so it needs a copy of the repository; elsewhere it links to GitHub.

<details>
<summary><b>API access and security</b></summary>

Without `SA_API_KEY`, only requests from this machine are served, and writes need
an `X-Requested-With` header, which stops other web pages from posting to your local
server. To listen on the network set a long random `SA_API_KEY` (sent as `X-API-Key`), add
your host name to `SA_ALLOWED_HOSTS`, and put TLS in front. Ten wrong keys from one address
lock it out for a minute. Interactive docs are at `/docs` when no key is set, and off when
one is. One key gives full access; there are no separate user accounts, so the history
records that a change came through the API, not who made it.

| Route | Does |
|---|---|
| `GET /api/today`, `/summary`, `/attendance`, `/export.csv`, `/people`, `/history` | read |
| `POST /api/enroll`, `POST /api/people`, `DELETE /api/people/{name}[/face]` | add and erase people |
| `POST /api/attendance`, `POST /api/attendance/remove` | mark and unmark by hand |
| `POST /api/identify`, `/api/search`, `/api/ask` | recognise, search, ask |

`POST /api/checkin` marks attendance from uploaded frames. It has **no liveness check**, so it
is **off** unless you set `SA_ALLOW_CHECKIN=1`: anyone holding the key could send a photo.
</details>

<details>
<summary><b>Connect an AI assistant (MCP)</b></summary>

To let an MCP client such as Claude Desktop or Claude Code query attendance, point
it at the virtualenv's Python with the arguments `/absolute/path/app.py mcp`. It can list,
summarise and look up; it cannot enroll, delete or mark.

The enrollment check and the absence forecast are guesses about individuals, so a client only
gets them if you set `SA_ASSISTANT_INSIGHTS=1`.
</details>

<details>
<summary><b>Claude answers (optional)</b></summary>

`ask --claude`, or `SA_AGENT=claude` for the server, lets
Claude choose among those read-only tools for questions the keyword router cannot handle.
This sends the question, names, dates and times to the Claude API, and costs money. Audit
findings and absence estimates about named people are sent only with `SA_ASSISTANT_INSIGHTS=1`.

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
python app.py ask --claude "which of our regulars has started slipping?"
```

The request uses `claude-opus-5-6` with server-side fallbacks (`fallbacks="default"`): if a
safety classifier declines a request, another Claude model may answer it. Opus 5.6 requires
30-day data retention on your API organisation.
</details>

<details>
<summary><b>Docker (server only, no camera access)</b></summary>

```bash
SA_API_KEY="$(openssl rand -hex 24)" docker compose up --build
```

The container starts with an empty data volume and no models. Fetch them once with
`docker compose exec attendance python app.py download-models`. Set `TZ` (for example
`TZ=Asia/Kolkata`) so that "today" and arrival times are yours, not UTC.
</details>

<details>
<summary><b>Hugging Face Space (the live demo)</b></summary>

The live demo is [deploy/huggingface](deploy/huggingface/): a Gradio
app on free ZeroGPU hardware that serves made-up data, refuses every write and accepts no
pictures. It fetches this
repository at the commit named in `app.py`, so change that line to publish newer code, then
upload the folder's four files to the Space.
</details>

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
"who is likely to be absent tomorrow?") and, if switched on, in the MCP server. Photo search
and the model in use are on the dashboard.

<details>
<summary><b>What to expect from them</b></summary>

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
</details>

## The lab

```bash
pip install -r requirements-dev.txt
pytest -q
python scripts/train_recognition.py      # then benchmark_inference.py and transfer_learning.py
python scripts/evaluate_app_features.py  # measures the features built into the app
python scripts/report.py                 # rebuilds docs/RESULTS.md
python scripts/readme_figures.py         # redraws the charts in this README
```

A backbone trained here can be plugged into the app with
`--backend torch:artifacts/recognition/resnet_nano.pt` (enroll and run with the same one).
It has only ever seen cartoon faces, so it is for studying the plumbing, not for real people.

<details>
<summary><b>Topic map: every technique, its code and how to run it</b></summary>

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
</details>

Read more: [why things are built this way](docs/STUDY_NOTES.md) ·
[structure](docs/ARCHITECTURE.md) · [models and their limits](docs/MODEL_CARD.md) ·
[all measured results](docs/RESULTS.md)

<details>
<summary><b>Settings</b></summary>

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
| `SA_ALLOW_CHECKIN` | unset | `1` turns on `/api/checkin`, which has no liveness check |
| `SA_AGENT` | unset | `claude` to let the server's `/api/ask` use Claude |
| `SA_ASSISTANT_INSIGHTS` | unset | `1` also gives Claude and MCP clients the enrollment check and forecast |
| `SA_MLFLOW_URI` | unset | Mirror training runs to MLflow |

</details>

## Privacy and limits

- Face templates are biometric data. Enrolling requires `--consent`. Offer `add-person` to
  anyone who says no, and follow the law where you are: some regulators have
  [ordered face attendance to stop](https://ico.org.uk/action-weve-taken/enforcement/2024/02/serco-leisure-operating-limited-and-relevant-associated-trusts/)
  where no real alternative was offered.
- Everything stays on your machine unless you opt into Claude answers or connect an MCP
  client, which passes what it looks up to its own AI service. `data/` is ignored by
  Git. The database is **not encrypted**; use full-disk encryption. The app makes it readable
  by your user account only.
- Liveness mainly stops still photos. A replayed video can get through.
- Recognition can be wrong, and error rates can differ between groups of people. Keep a
  human check on anything that matters.
- The audit and absence estimate name people. Do not act on either without checking.
- The new camera flow has only been tested on image files, never on a live webcam. Try it
  with your own camera before relying on it.

The [threat model](docs/SECURITY.md) and [data card](docs/DATA.md) say what is defended, what is
stored and how to erase it.

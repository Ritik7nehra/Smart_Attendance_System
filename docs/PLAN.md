# Upgrade plan

Turn the single-file webcam demo into a tested, deep-learning attendance platform.

## Ground rules

- Every result quoted in this repo comes from a script here that was actually run.
- No real biometric data is downloaded or committed. Training experiments use a
  procedural synthetic-face generator; real-world use takes consented data you supply.
- A module is either **in the product** (the app uses it) or **in the lab** (a runnable,
  tested study of an architecture). The README says which is which.
- The old commands (`python app.py enroll|run|export`) keep working.
- Anything that could not be tested on this machine is labelled untested.

## Stages

| # | Stage | Contents | Done when |
|---|-------|----------|-----------|
| 1 | Face pipeline | YuNet detector, SFace embeddings, quality gate, open-set matching, v1→v2 database migration, temporal liveness | Unit tests + smoke test on a public-domain photo |
| 2 | Architectures | ResNet, EfficientNet, ConvNeXt, ViT, norm layers, receptive fields, ArcFace, transfer learning | Forward/backward tests for each |
| 3 | Sequences, graphs, multimodal | Self-attention, KV cache, BPE, LSTM, GCN/GAT/GraphSAGE, CLIP-style dual encoder | Correctness tests against reference formulations |
| 4 | Generative lab | VAE, GAN, DDPM/DDIM, latent diffusion, flow, autoregressive, FID-style metrics | Each trains and samples |
| 5 | Training and inference | AMP, accumulation, EMA, resume, DDP; ONNX, INT8, pruning, distillation, benchmarks | DDP matches single process; ONNX matches PyTorch |
| 6 | MLOps | Tracking, model registry with promotion gate, drift checks, verification metrics, CI | Tests |
| 7 | Serving and agents | FastAPI + dashboard, MCP server, Claude tool-use assistant with offline fallback | API tests, fake-client agent tests |
| 8 | Experiments | Run every training script at Mac-friendly size, record results | `docs/RESULTS.md` |
| 9 | Review | Full test run, code review, fix findings, docs | Clean run from a fresh environment |

**Status (2026-12-25):** stages 1 to 9 are done, apart from the items under "Not verified".

## Resource limits (this is a laptop)

One training job at a time, small batches and images, capped CPU threads, and each
experiment sized to finish in minutes.

## Not verified

These need something this work did not have or did not do:

- a live webcam (the camera commands were tested with image files and simulated landmarks);
- real presentation attacks against the liveness check;
- the Claude mode against the real API (tested with a fake client and a local stand-in);
- building the Docker image (the CI workflow has since passed on GitHub);
- CUDA, multi-machine training, and the ImageNet transfer path
  (`transfer_learning.py --source imagenet`, which downloads pretrained weights);
- recognition accuracy on real faces. A sensible next step is a public benchmark such as
  LFW, which is a download of real people's photographs and so is left for you to decide.

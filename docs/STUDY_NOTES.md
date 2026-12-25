# Study notes: the choices, and where to see them in code

Short explanations of each technique, the trade-off behind it, and the file that
implements it. Numbers live in [RESULTS.md](RESULTS.md); what they showed is summarised at
the end.

## CNNs and vision

**ResNet** (`models/backbones.py`). A block learns a correction `F(x)` added to its input,
so gradients have a direct path and depth stops hurting optimisation. Basic blocks (two
3×3) for shallow nets; bottlenecks (1×1, 3×3, 1×1) from 50 layers to save computation.

**EfficientNet.** Inverted residuals: widen with 1×1, filter cheaply with a depthwise
convolution, re-weight channels (squeeze-and-excitation), narrow again. Depth, width and
resolution are scaled together. Few parameters and FLOPs, but depthwise layers are limited
by memory access, so it is often not faster in practice than its FLOP count suggests.

**ConvNeXt.** A ResNet modernised with Transformer habits: patch stem, 7×7 depthwise,
LayerNorm, GELU, fewer activations, an inverted MLP and layer scale. Competitive with
Transformers while keeping convolution's locality.

**Vision Transformer.** Cut the image into patches and let self-attention relate any patch
to any other from the first layer. It has no built-in assumption of locality or translation
equivariance, so it typically needs more data, stronger augmentation or pretraining than a
CNN of similar size. Cost grows with the square of the number of patches.

| Choose | When |
|---|---|
| CNN | Little data, small inputs, edge devices, mature INT8 kernels |
| ViT | Lots of data or a good pretrained model, long-range structure matters, shared tooling with text |

**Receptive field** (`models/receptive_field.py`). The *theoretical* field grows by
`(kernel − 1) × product of earlier strides` per layer. The *effective* field, where the
gradient actually concentrates, is much smaller and roughly Gaussian. Two traps the code
demonstrates: GroupNorm and InstanceNorm compute statistics over height and width, so they
make the theoretical field the whole image; a ViT's field is global from layer one.

**Normalisation** (`models/norms.py`). BatchNorm normalises each channel over the batch:
fast and regularising, but noisy for small batches and different between training and
inference. LayerNorm normalises each sample on its own (Transformers, ConvNeXt).
GroupNorm sits between and is the usual choice for diffusion U-Nets and small batches.

**Margin losses** (`models/heads.py`). Softmax only has to separate the training people.
ArcFace adds an angular margin (CosFace a cosine margin) on the unit sphere, which pulls
each person's images together and makes cosine similarity usable for people never seen in
training.

**Transfer learning** (`models/transfer.py`, `scripts/transfer_learning.py`). Start with a
linear probe (freeze the trunk, including BatchNorm statistics), then fine-tune with a
lower learning rate. Pretraining helps when the source task needed the same features. It
can hurt when the source learned to *ignore* what the target asks about.

## Sequences and attention

**Self-attention** (`models/attention.py`). Each token scores every other (query·key,
scaled by √d), then averages their values. Cost is quadratic in length. Multiple heads
attend to different relations. A causal mask hides the future for generation.

**Positions.** Learned position vectors (ViT, BERT) or rotary embeddings (RoPE), which
rotate queries and keys so scores depend on relative distance.

**KV cache.** When generating, past keys and values do not change, so keep them and process
only the new token. It trades memory for a large cut in repeated work. The tests check the
cached and uncached outputs are identical.

**Tokenisation** (`models/tokenizer.py`). Byte-pair encoding merges the most frequent
adjacent pairs, starting from bytes, so no input is ever out of vocabulary. Common words
become one token; rare words cost several.

**Context windows.** A model sees at most `context` tokens. Beyond that: slide the window
(what `TinyGPT.generate` does), chunk with overlap (`sliding_windows`), summarise, or
retrieve only what is relevant.

**LSTM vs Transformer** (`models/sequence.py`). An LSTM keeps a fixed-size state and costs
the same for every new step, which suits live video or a sensor stream (`LSTMClassifier.step`).
A Transformer trains in parallel and handles long-range links better, but needs the whole
window in memory. For the app's short liveness clips, the 5 k-parameter LSTM is enough.

## Graphs and multimodal

**Message passing** (`models/graph.py`). Each node gathers messages from its neighbours,
aggregates them and updates itself; stacking `k` layers reaches `k` hops.
- **GCN**: fixed weights from node degrees. Simple and strong on homophilous graphs.
- **GraphSAGE**: keeps a node's own transform apart from the neighbour mean, so it works on
  nodes added later.
- **GAT**: learns how much each neighbour matters, at extra cost.
Too many layers make every node look alike (over-smoothing). Always compare against the
same network with no edges, which the experiment does.

**Contrastive multimodal embeddings** (`models/multimodal.py`). An image encoder and a text
encoder are trained so matching pairs are close and others far (InfoNCE, as in CLIP). One
space then allows retrieval and zero-shot classification by writing the classes as
captions. Identical captions in a batch must count as positives, not negatives.

## Generative models

| Family | Idea | Strength | Cost |
|---|---|---|---|
| VAE | Encode to a distribution, decode; maximise a likelihood bound | Stable, fast, useful latent space | Blurry |
| GAN | Generator against a discriminator | Sharp, one-step sampling | Unstable, can drop modes, no likelihood |
| Diffusion (DDPM) | Learn to remove noise step by step | Quality and coverage, stable training | Many network calls per sample |
| DDIM | Deterministic sampler for the same network | 20–50× fewer steps | Slight quality loss at very few steps |
| Latent diffusion | Diffuse in a VAE's latent space | Much cheaper at high resolution | Limited by the VAE |
| Flow matching | Learn a velocity field from noise to data | Simple objective, straight paths | Still iterative |
| Normalising flow | Invertible layers with exact likelihood | Exact density, one-pass sampling | Latent is as big as the input; restrictive layers |
| Autoregressive | Predict tokens one at a time | Exact likelihood, excellent with Transformers | Sequential sampling |

**Reconstructing is not sampling.** A spatial latent with a weak KL term (`ConvVAE`)
reconstructs sharply, but samples drawn from the prior are colour blobs: each position is
drawn independently and nothing makes them agree. One latent vector per image (`VectorVAE`)
samples faces, more softly. Latent diffusion takes the sharp autoencoder and learns how its
latents really are distributed, which is why it is built in two stages.

**Classifier-free guidance.** Train with the condition sometimes dropped; at sampling time
push the prediction away from the unconditional one. Stronger guidance follows the request
more closely and reduces variety.

**Metrics** (`generative/metrics.py`). Fréchet distance compares Gaussians fitted to
features of real and generated images; FID is this with a specific ImageNet Inception
network, so other features give other, non-comparable numbers. Precision (are samples
realistic?) and recall (are all kinds covered?) separate the failures a single score mixes.
CLIPScore measures image-text agreement. None replaces looking at the samples.

## Training at scale

(`training/engine.py`, `distributed.py`)
- **Mixed precision** halves memory and speeds up accelerators; fp16 needs loss scaling.
- **Gradient accumulation** gives a large effective batch with little memory.
- **Data parallel (DDP)**: each process has a full copy and a shard of data, and gradients
  are averaged. Skip the synchronisation on non-stepping micro-batches. BatchNorm statistics
  are per process unless synchronised.
- Beyond one model's memory: FSDP/ZeRO shard parameters and optimiser state; tensor and
  pipeline parallelism split the model itself. Not implemented here: one laptop cannot
  exercise them.
- **EMA** of weights and **resume** (optimiser, schedule, sampler, random state). The tests
  show a resumed single-process CPU run matching an uninterrupted one; GPU kernels and
  multiple processes need not reproduce bit for bit.

## Inference optimisation

(`optimize/`)
- **Export** to ONNX and check outputs match before trusting it.
- **INT8**: static (calibrated activation ranges) suits CNNs; dynamic suits
  MatMul-heavy Transformers. Always re-measure accuracy.
- **Pruning** zeros weights; only *structured* pruning speeds up dense hardware.
- **Distillation** trains a small model to imitate a large one.
- Report p50 and p95 latency and throughput at the batch sizes you will serve. A faster
  runtime often beats a cleverer model.

## MLOps

(`mlops/`) Record code version, data description, parameters and metrics for every run;
keep model files with checksums; promote a model only if it beats the current one **on the
same data**; watch production inputs or scores for drift (PSI, Kolmogorov-Smirnov); run
tests and smoke training in CI.

## Deployment and agentic integration

(`serving/`, `agent/`) Keep the model behind a small API with authentication, input limits
and a health check. Give an assistant **narrow, read-only, validated tools** instead of
database access; return tool errors to the model so it can correct itself; bound the loop;
keep an offline path. MCP exposes the same tools to any compatible client. Treat text that
comes from data (such as a person's name) as data, never as instructions.

## What the runs showed

Read these as observations on small synthetic data (one seed unless stated), not rankings of the
architectures. Exact figures and commands are in [RESULTS.md](RESULTS.md).

**Liveness.** On simulated motion, the 5,409-parameter LSTM (AUC 0.998) matched or beat the
27,841-parameter Transformer (0.997), and held up better when landmark noise increased
beyond anything seen in training (0.978 against 0.949). Both beat pure geometry there (0.927).

**Recognition backbones.** With 64 px images, 9,600 training pictures and the same schedule
for all, ResNet-nano verified unseen identities best (EER 0.2%), ahead of ViT-nano (2.1%),
EfficientNet-nano (2.5%) and ConvNeXt-nano (4.1%). ResNet-nano also has the most parameters.
ViT-nano trained in under a third of the time of any CNN here and had the lowest CPU latency.

**Receptive fields.** After training, ResNet-nano only ever sees a 49 px region of a 128 px
input. EfficientNet-nano (squeeze-and-excitation pools the whole image), ConvNeXt-nano
(stacked 7×7 kernels) and ViT-nano reach across all of it. The effective field of each CNN
widened with training.

**Loss head.** ArcFace and CosFace cut ResNet-nano's equal error rate from 0.83% (softmax)
to 0.21% and 0.27%.

**Normalisation.** BatchNorm was best at both batch sizes and did not suffer at batch 4: a
convolutional BatchNorm averages over batch, height and width, so even four images give many
samples. LayerNorm was the weakest choice for this CNN. Batch 4 also takes 16 times as many
optimiser steps, so compare rows within a batch size.

**Transfer from identity recognition.** With 100 labelled images, a linear probe on the
frozen recognition trunk beat training from scratch on hair colour (83% vs 66%), glasses (98%
vs 79%) and beard (89% vs 74%). On background it stayed at chance (22%, against 99% from
scratch): recognition training had learned to throw the background away, which is negative
transfer in one table. Fine-tuning recovered it, and by 400 labels training from scratch had
caught up. Smiling stayed at chance for every strategy. The image does carry it, as a
couple of pixels of mouth curvature, but none of these models with global pooling picked it
up in this much training.

**Forecasting absence.** Recurrent and attention models added little over logistic
regression on a few rolling absence rates (AUC 0.641 for the LSTM against 0.637), and the
Transformer did no better. The friendship graph did help: GraphSAGE reached 0.662, against
0.637 for the identical network with no edges. GCN and GAT gained much less. A likely reason
is that GraphSAGE keeps a student's own features apart from the neighbourhood average, while
GCN blends them.

**Intent routing.** The Transformer classifier scored 100% on questions built from its own
templates and 46% on paraphrases written separately; the keyword router scored 70%. A model
trained on templates learns the templates. That is why the offline assistant uses the router
and hard questions can go to Claude.

**KV cache.** Caching keys and values made TinyGPT generate 200 tokens about seven times
faster.

**Image-text embeddings.** Zero-shot classification through captions was at 99% or better for
hair, background, glasses, beard and hat, without ever training a classifier for them.
Recall@1 was 0.525 while recall@5 was 1.0: the right caption is nearly always near the top,
and the coin flip at rank one is consistent with the model not seeing smiles, since captions
differ in "smiling" or "serious".

**Generators.** With only a few thousand training steps each, the GAN (Fréchet 49) and the
VQ-VAE with a Transformer prior (53) led the unconditional models, then pixel diffusion (69),
flow matching (75), the VAE (104), latent diffusion (116) and RealNVP (150); real against
real scores 1.8. The order reflects this budget and these tiny networks. Latent diffusion is
also over-saturated here: its first version was worse still, because the sampler did not
bound its estimate of the clean latent and tiny errors exploded.

**Sampling and guidance.** DDIM with 10 steps matched DDPM with 1,000 and was about 100
times faster. Classifier-free guidance at 3.0 raised agreement with the requested hair colour
from 65% to 96% and background from 56% to 97%, and improved the Fréchet distance from 42
to 15, by far the best row.

**Inference.** Static INT8 shrank ResNet-nano from 5.1 to 1.4 MB and cut ONNX Runtime CPU
latency about four times with no change in equal error rate. Dynamic INT8 shrank the ViT but
did not speed it up. CoreML was the fastest runtime for ResNet-nano and the slowest for
SFace, so measure each model on the target. Pruning 50% of weights was nearly free, 70%
nearly tripled the error and 90% broke the model. A distilled quarter-width student reached
EER 0.7% against 1.8% when trained on labels alone.

**Data parallel.** 1, 2 and 4 processes processed 237, 338 and 416 images a second. Scaling
is well short of linear, and each step up also used more CPU threads in total.

## Putting the lab's models to work

(`insights/`, `generative/anomaly.py`, `optimize/deploy.py`) Each feature is compared with
something simpler, and the numbers are in the last section of [RESULTS.md](RESULTS.md).

**A graph is not automatically better.** In the enrollment audit, learning from pair
features beat the plain similarity threshold on simulated galleries, but the network with no
message passing did about as well as GraphSAGE, and better than GCN and GAT at finding
wrong samples. On embeddings from a face model the networks had not seen, the threshold was
just as good at finding wrong samples; learning helped only with duplicates, and only for
the MLP and GraphSAGE.

**Forecasting.** GraphSAGE had the lowest log loss in all five simulated schools, by a
small margin over the same network without edges, while GCN and GAT did worse than having no
edges. The simulator has friend groups built in,
so this says the model can use them, not that real attendance has them.

**"Easy to reconstruct" is not "good".** A blurred or dark picture is simpler than a real
face, so reconstruction error and likelihood often score it as *more* normal. The gate
therefore measures distance from a typical good face in both directions. Even then, most
models missed half-covered faces; RealNVP was the exception.

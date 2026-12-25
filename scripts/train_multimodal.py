"""Contrastive image-text training on synthetic faces and their captions.

    python scripts/train_multimodal.py
"""
from __future__ import annotations

import itertools

import common  # noqa: I001
import numpy as np
import torch
from torch.utils.data import TensorDataset

from smart_attendance.datasets.synthetic_faces import BACKGROUNDS, HAIR, caption
from smart_attendance.models.multimodal import DualEncoder, clip_style_score, encode_captions
from smart_attendance.models.tokenizer import BPETokenizer
from smart_attendance.training.engine import TrainConfig, Trainer

CONTEXT = 28
VALUES = {"hair": list(HAIR), "background": list(BACKGROUNDS), "glasses": [False, True],
          "beard": [False, True], "hat": [False, True], "smiling": [False, True]}


def main() -> None:
    args = common.arguments(__doc__.splitlines()[0]).parse_args()
    experiment = common.Experiment("multimodal", args)
    rng = np.random.default_rng(args.seed)

    images, _, _, attributes = common.faces(24 if args.quick else 500, 6 if args.quick else 16,
                                            seed=args.seed)
    captions = [caption(a, rng) for a in attributes]
    tokenizer = BPETokenizer.train(captions, 320 if args.quick else 400)
    ids = encode_captions(tokenizer, captions, CONTEXT)

    torch.manual_seed(args.seed)
    model = DualEncoder(tokenizer.vocab_size, context=CONTEXT)
    epochs = 1 if args.quick else 14
    trainer = Trainer(model, TensorDataset(images, ids),
                      TrainConfig(epochs=epochs, batch_size=32 if args.quick else 128, lr=2e-3),
                      experiment.device)
    history = trainer.fit()
    model.eval()
    experiment.say(f"trained {epochs} epochs, loss {history[-1]:.3f}")

    test, _, _, truth = common.faces(10 if args.quick else 100, 4 if args.quick else 10,
                                     seed=args.seed + 1, first_identity=100_000)
    image_embeddings = common.in_batches(model.encode_image, test, experiment.device)

    # Every possible description, once each.
    combos = [dict(zip(VALUES, choice)) for choice in itertools.product(*VALUES.values())]
    index = {tuple(c.values()): i for i, c in enumerate(combos)}
    text_ids = encode_captions(tokenizer, [caption(c) for c in combos], CONTEXT)
    text_embeddings = common.in_batches(model.encode_text, text_ids, experiment.device)
    similarity = image_embeddings @ text_embeddings.T
    wanted = torch.tensor([index[tuple(a[k] for k in VALUES)] for a in truth])

    order = similarity.argsort(1, descending=True)
    recall = {f"recall@{k}": round(float((order[:, :k] == wanted[:, None]).any(1).float()
                                          .mean()), 4) for k in (1, 5, 10)}
    zero_shot = {}
    for attribute, values in VALUES.items():
        right = 0
        for row, actual in enumerate(truth):
            options = [index[tuple({**actual, attribute: v}[k] for k in VALUES)]
                       for v in values]
            right += values[int(similarity[row, options].argmax())] == actual[attribute]
        zero_shot[attribute] = {"accuracy": round(right / len(truth), 4),
                                "chance": round(1 / len(values), 3)}
    matched = text_embeddings[wanted]
    scores = {
        "matching caption": round(clip_style_score(image_embeddings, matched), 3),
        "someone else's caption": round(
            clip_style_score(image_embeddings, matched.roll(len(matched) // 2, 0)), 3),
    }
    experiment.say(recall, {k: v["accuracy"] for k, v in zero_shot.items()}, scores)
    if experiment.context.is_main:
        torch.save({"model": model.cpu().state_dict(), "merges": tokenizer.merges,
                    "context": CONTEXT}, experiment.artifacts / "dual_encoder.pt")
    experiment.save("retrieval_and_zero_shot", {
        "train_pairs": len(captions), "test_images": len(test),
        "candidate_captions": len(combos), "epochs": epochs,
        **recall, "zero_shot": zero_shot, "clip_style_score": scores,
    })


if __name__ == "__main__":
    main()

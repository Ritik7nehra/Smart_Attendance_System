"""Tokenizers, a Transformer intent classifier against the keyword router, and a tiny GPT.

The classifier trains on templated questions and is tested on paraphrases written
separately. The set is small and by the same author as the router, so read the comparison
as an illustration of how each approach fails, not as a benchmark.

    python scripts/train_text.py
"""
from __future__ import annotations

import itertools
import random
import tempfile
from pathlib import Path

import common  # noqa: I001
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import TensorDataset

from smart_attendance.agent.assistant import route
from smart_attendance.agent.tools import AttendanceTools
from smart_attendance.config import Settings
from smart_attendance.db import Database
from smart_attendance.models.multimodal import TextEncoder, encode_captions
from smart_attendance.models.sequence import TinyGPT
from smart_attendance.models.tokenizer import BOS, EOS, BPETokenizer
from smart_attendance.optimize.benchmark import measure
from smart_attendance.training.engine import TrainConfig, Trainer

INTENTS = ("list_people", "attendance_on", "attendance_summary", "person_history",
           "late_arrivals")
CONTEXT = 32
TEMPLATES = {
    "list_people": [
        "who is enrolled", "list the people", "how many people are registered",
        "show me everyone who is enrolled", "what names are stored", "list all students",
        "who do you know", "who has been added", "show the list of members",
    ],
    "attendance_on": [
        "who is here {day}", "who was absent {day}", "who was present {day}",
        "who came {day}", "attendance for {day}", "did anyone miss {day}",
        "show {day} attendance", "who is missing {day}", "how many were here {day}",
    ],
    "attendance_summary": [
        "attendance summary {period}", "who has the lowest attendance {period}",
        "attendance rate {period}", "who attended least {period}",
        "who attended most {period}", "report for {period}", "how was attendance {period}",
        "who misses class often {period}", "give me statistics for {period}",
    ],
    "person_history": [
        "how often did {name} attend {period}", "was {name} here {day}",
        "show me {name}", "{name} attendance {period}", "when was {name} absent",
        "did {name} come {day}", "history of {name}", "how is {name} doing {period}",
        "what days was {name} away",
    ],
    "late_arrivals": [
        "who was late {day}", "who arrived after {clock} {period}", "late arrivals {period}",
        "who came late {day}", "show arrivals after {clock}", "who is tardy {period}",
        "did anyone come after {clock} {day}", "which people were late {period}",
    ],
}
PARAPHRASES = {
    "list_people": [
        "give me the roster of everyone on file", "which names does the system know",
        "who have we signed up", "show all registered students",
        "how big is the enrolled group", "who is in the database", "print the member list",
        "who can the camera recognise", "names of all the folks you have",
        "total headcount of sign ups",
    ],
    "attendance_on": [
        "who turned up today", "roll call for yesterday please",
        "which students were missing on monday", "was the class full today",
        "did everybody make it in yesterday", "show me tuesday's register",
        "who skipped today", "present list for friday", "how many showed up yesterday",
        "any absentees today",
    ],
    "attendance_summary": [
        "who has been missing the most this month", "turnout percentages for last week",
        "rank students by how often they came over the past 14 days",
        "give me an overview of this week", "which pupils are slipping lately",
        "how good has turnout been last month", "monthly figures please",
        "worst attenders over the last 30 days", "sum up the past fortnight",
        "who is below par this month",
    ],
    "person_history": [
        "how has {name} been getting on", "did {name} make it in this week",
        "{name}'s record for last month", "which days did {name} skip",
        "pull up {name}", "has {name} been bunking lately", "was {name} around yesterday",
        "how reliable is {name}", "{name} please", "what about {name} last week",
    ],
    "late_arrivals": [
        "who walked in past 9:15 this week", "list the latecomers from yesterday",
        "anyone slip in after nine today", "who keeps turning up late",
        "arrivals later than 8:45 on monday", "tardiness for last week",
        "who was not on time today", "people who strolled in after 10am",
        "which students overslept this week", "who missed the 9:00 bell",
    ],
}
TRAIN_NAMES = ("asha", "bilal", "chen", "divya", "emeka", "farid", "gina", "hugo")
TEST_NAMES = ("meera", "nikhil", "olga", "pedro")
DAYS = ("today", "yesterday", "on monday", "on friday", "on 2026-03-02")
PERIODS = ("this week", "last week", "this month", "last month", "in the last 7 days")
CLOCKS = ("9:00", "9:30", "8 am", "10")


def mask(text: str, names) -> str:
    """Replace enrolled names with a placeholder, as the router's name lookup does."""
    return " ".join("NAME" if w.split("'")[0] in names else w for w in text.split())


def training_set(seed: int, per_template: int = 30) -> tuple[list[str], list[int]]:
    rng = random.Random(seed)
    texts, labels = [], []
    for label, intent in enumerate(INTENTS):
        for template, _ in itertools.product(TEMPLATES[intent], range(per_template)):
            texts.append(template.format(name=rng.choice(TRAIN_NAMES), day=rng.choice(DAYS),
                                         period=rng.choice(PERIODS), clock=rng.choice(CLOCKS)))
            labels.append(label)
    return texts, labels


class Intent(nn.Module):
    def __init__(self, vocab: int, dim: int = 48):
        super().__init__()
        self.encoder = TextEncoder(vocab, dim, CONTEXT)
        self.head = nn.Linear(dim, len(INTENTS))

    def logits(self, ids):
        return self.head(self.encoder(ids))

    def forward(self, ids, labels):
        return F.cross_entropy(self.logits(ids), labels)


def router_predictions(questions: list[str]) -> list[str]:
    with tempfile.TemporaryDirectory() as directory:
        settings = Settings(data_dir=Path(directory))
        db = Database(settings.db_path)
        for name in TEST_NAMES:
            db.enroll(name, "demo", [(np.ones(4), 1.0)])
        tools = AttendanceTools(settings)
        return [route(q, tools)[0] for q in questions]


def accuracy_table(predicted: list[str], expected: list[str]) -> dict:
    out = {"overall": round(float(np.mean([p == e for p, e in zip(predicted, expected)])), 3)}
    for intent in INTENTS:
        hits = [p == e for p, e in zip(predicted, expected) if e == intent]
        out[intent] = round(float(np.mean(hits)), 3)
    return out


def language_model(experiment, tokenizer, texts, epochs: int) -> None:
    """A GPT small enough to train in seconds, then timed with and without its KV cache."""
    rows = [[BOS, *tokenizer.encode(t), EOS] for t in sorted(set(texts))]
    width = max(len(r) for r in rows)
    ids = torch.tensor([r + [0] * (width - len(r)) for r in rows])

    class Loss(nn.Module):
        def __init__(self, gpt):
            super().__init__()
            self.gpt = gpt

        def forward(self, batch):
            logits = self.gpt(batch[:, :-1])
            return F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten(), ignore_index=0)

    torch.manual_seed(experiment.args.seed)
    gpt = TinyGPT(tokenizer.vocab_size, dim=128, heads=4, layers=4, context=256)
    history = Trainer(Loss(gpt), TensorDataset(ids),
                      TrainConfig(epochs=epochs, batch_size=32, lr=3e-3)).fit()
    gpt.eval()
    generator = torch.Generator().manual_seed(0)
    samples = []
    for _ in range(5):
        out = gpt.generate(torch.tensor([[BOS]]), 20, temperature=0.8, generator=generator)[0]
        out = out[1:].tolist()
        samples.append(tokenizer.decode(out[: out.index(EOS)] if EOS in out else out))

    prompt = torch.tensor([[BOS]])
    new = 40 if experiment.args.quick else 200
    speed = {}
    for label, cache in (("with KV cache", True), ("without cache", False)):
        result = measure(lambda cache=cache: gpt.generate(prompt, new, use_cache=cache),
                         runs=3 if experiment.args.quick else 7, warmup=1, batch=new)
        speed[label] = {"tokens_per_second": result["items_per_second"]}
    experiment.say("generation speed", speed, "samples", samples)
    experiment.save("tiny_gpt", {
        "parameters": sum(p.numel() for p in gpt.parameters()),
        "final_train_loss": round(history[-1], 4),
        "new_tokens": new,
        "threads": torch.get_num_threads(),
        "speed": speed,
        "samples": samples,
    })


def main() -> None:
    args = common.arguments(__doc__.splitlines()[0]).parse_args()
    args.device = "cpu"  # a small model and short sequences: the CPU is quickest
    experiment = common.Experiment("text", args)

    texts, labels = training_set(args.seed, 3 if args.quick else 30)
    tokenizer = BPETokenizer.train([mask(t, TRAIN_NAMES) for t in texts],
                                   300 if args.quick else 450)
    experiment.say(f"{len(texts)} training questions, vocabulary {tokenizer.vocab_size}")
    ids = encode_captions(tokenizer, [mask(t, TRAIN_NAMES) for t in texts], CONTEXT)
    torch.manual_seed(args.seed)
    model = Intent(tokenizer.vocab_size)
    Trainer(model, TensorDataset(ids, torch.tensor(labels)),
            TrainConfig(epochs=1 if args.quick else 8, batch_size=64, lr=3e-3)).fit()
    model.eval()

    rng = random.Random(args.seed + 1)
    questions, expected = [], []
    for intent, items in PARAPHRASES.items():
        for item in items:
            questions.append(item.format(name=rng.choice(TEST_NAMES)))
            expected.append(intent)
    encoded = encode_captions(tokenizer, [mask(q, TEST_NAMES) for q in questions], CONTEXT)
    with torch.inference_mode():
        picked = [INTENTS[i] for i in model.logits(encoded).argmax(1).tolist()]
        train_accuracy = float((model.logits(ids).argmax(1) == torch.tensor(labels))
                               .float().mean())
    result = {
        "training_questions": len(texts),
        "accuracy_on_training_templates": round(train_accuracy, 3),
        "paraphrase_questions": len(questions),
        "transformer_classifier": accuracy_table(picked, expected),
        "keyword_router": accuracy_table(router_predictions(questions), expected),
    }
    experiment.say("classifier", result["transformer_classifier"])
    experiment.say("router    ", result["keyword_router"])
    experiment.save("intent_routing", result)
    language_model(experiment, tokenizer, [mask(t, TRAIN_NAMES) for t in texts],
                   1 if args.quick else 15)


if __name__ == "__main__":
    main()

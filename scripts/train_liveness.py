"""Compare geometry, an LSTM and a Transformer at telling live heads from photos.

This records the comparison. To give the app its model, use `python app.py train-liveness`.

    python scripts/train_liveness.py
"""
from __future__ import annotations

import common  # noqa: I001

from smart_attendance.training.liveness import train_liveness


def main() -> None:
    args = common.arguments(__doc__.splitlines()[0]).parse_args()
    args.device = "cpu"
    experiment = common.Experiment("liveness", args)
    sizes = {"epochs": 1, "train_size": 200, "test_size": 100} if args.quick else {"epochs": 30}
    report = train_liveness(experiment.artifacts / "liveness_lstm.pt", seed=args.seed, **sizes)
    report.pop("saved", None)
    experiment.say(report)
    experiment.save("train_liveness", report)


if __name__ == "__main__":
    main()

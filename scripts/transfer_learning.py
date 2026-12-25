"""When does pretraining help? Scratch vs linear probe vs fine-tune on few labels.

Source task (default): identity recognition, the ResNet from train_recognition.py. Target
task: facial attributes, from a few hundred images of people the source never saw. Identity
training should help for attributes that belong to a person and hurt for ones it learned to
ignore (hat, background), which is negative transfer.

    python scripts/transfer_learning.py
    python scripts/transfer_learning.py --source imagenet   # downloads ~45 MB of weights
"""
from __future__ import annotations

import common  # noqa: I001
import torch

from smart_attendance.models.backbones import build_backbone


class ImageNetTrunk(torch.nn.Module):
    """torchvision's pretrained ResNet-18 behind the interface AttributeNet expects."""

    feature_dim = 512

    def __init__(self):
        super().__init__()
        from smart_attendance.models.transfer import TransferBackbone

        self.model = TransferBackbone("resnet18", pretrained=True)

    def features(self, x):
        x = torch.nn.functional.interpolate(x, scale_factor=2, mode="bilinear")
        x = ((x + 1) / 2 - self.model.mean) / self.model.std
        trunk = self.model.trunk
        x = trunk.maxpool(trunk.relu(trunk.bn1(trunk.conv1(x))))
        return trunk.layer4(trunk.layer3(trunk.layer2(trunk.layer1(x))))


def main() -> None:
    parser = common.arguments(__doc__.splitlines()[0])
    parser.add_argument("--source", choices=("identity", "imagenet"), default="identity")
    args = parser.parse_args()
    experiment = common.Experiment("transfer", args)

    weights = experiment.artifacts.parent / "recognition" / "resnet_nano.pt"
    if args.source == "identity" and not weights.exists():
        raise SystemExit(f"Run scripts/train_recognition.py first; {weights} is missing.")

    def source_backbone():
        if args.source == "imagenet":
            return ImageNetTrunk()
        backbone = build_backbone("resnet_nano")
        backbone.load_state_dict(torch.load(weights, weights_only=True)["model"])
        return backbone

    pool = common.faces(20 if args.quick else 200, 10, seed=args.seed + 3,
                        first_identity=200_000)
    test = common.faces(10 if args.quick else 200, 10, seed=args.seed + 4,
                        first_identity=300_000)
    order = torch.randperm(len(pool[1]), generator=torch.Generator().manual_seed(args.seed))

    results = {}
    for labelled in ((64,) if args.quick else (100, 400, 2000)):
        chosen = order[:labelled]
        images, targets = pool[0][chosen], pool[2][chosen]
        # The same number of optimizer steps for every size and strategy.
        epochs = 1 if args.quick else max(1, round(600 / max(1, labelled // 50)))
        rows = {}
        for name in ("from scratch", "linear probe", "fine-tune"):
            torch.manual_seed(args.seed)
            if name == "from scratch":
                model, lr = common.AttributeNet(), 2e-3
            else:
                model = common.AttributeNet(source_backbone(), frozen=name == "linear probe")
                lr = 1e-2 if name == "linear probe" else 5e-4
            common.train_attribute_net(model, images, targets, epochs, experiment.device, lr,
                                       batch_size=50, seed=args.seed)
            model.to(experiment.device)
            logits = common.in_batches(model.logits, test[0], experiment.device)
            rows[name] = common.attribute_accuracy(logits, test[2])
            experiment.say(f"{labelled:5d} labels  {name:13s}", rows[name])
        results[str(labelled)] = rows

    majority = common.attribute_accuracy(
        (pool[2].mean(0, keepdim=True) - 0.5).repeat(len(test[2]), 1), test[2])
    experiment.save(f"from_{args.source}", {
        "test_images": len(test[1]),
        "always_guess_the_commonest": majority,
        "accuracy_by_labelled_images": results,
    })


if __name__ == "__main__":
    main()

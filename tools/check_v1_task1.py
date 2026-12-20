"""
Why did task 1 score 0% in the first version (v1)?

During v1's task 1 training, training accuracy reached ~91% but validation
accuracy fell to ~0% from epoch 2. Between the task 0 and task 1
checkpoints the weights changed by more than their own size (median
~140%), and BatchNorm running variances changed by hundreds of times.

One possible cause: BatchNorm. In train mode it normalises with the
current batch's statistics; in eval mode it uses running averages. v1 ran
the new-task batch and the replay batch through the model separately, so
every batch held only one task's images. This script tests that idea on
the saved v1 task 1 checkpoint: it scores real BKL/DF images
  (a) in eval mode (how v1 was validated), and
  (b) with BatchNorm using batch statistics of all-BKL/DF batches
      (how v1 saw them during training), dropout still off.
If (a) is near 0% and (b) is high, the BatchNorm mismatch is confirmed.

    python tools/check_v1_task1.py --checkpoint path/to/task_1_checkpoint.pth
"""

import os
import sys
import argparse

import torch
import torch.nn as nn
from torchvision import models

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from data_preprocessing import load_splits, SkinLesionDataset, get_transforms


class V1Model(nn.Module):
    """Same layer names as v1's DenseNet201CICL, so the checkpoint loads."""
    def __init__(self):
        super().__init__()
        self.backbone = models.densenet201(weights=None)
        self.backbone.classifier = nn.Identity()
        self.classifier = nn.Sequential(
            nn.Dropout(0.5), nn.Linear(1920, 512), nn.ReLU(inplace=True),
            nn.Dropout(0.3), nn.Linear(512, 8),
        )

    def forward(self, x):
        return self.classifier(self.backbone(x))


@torch.no_grad()
def score(model, loader, device, bn_batch_stats):
    model.eval()
    if bn_batch_stats:
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.train()
    correct = total = 0
    predicted = torch.zeros(8, dtype=torch.long)
    for x, y in loader:
        p = model(x.to(device)).argmax(1).cpu()
        correct += (p == y).sum().item()
        total += len(y)
        predicted += torch.bincount(p, minlength=8)
    return 100 * correct / total, predicted.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--max-images", type=int, default=1000)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = load_splits()
    sub = df[df.label.isin(config.task_classes(1))].sample(frac=1, random_state=0).head(args.max_images)
    ds = SkinLesionDataset(sub["cached_path"], sub["label"], get_transforms(False))
    loader = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False, num_workers=config.NUM_WORKERS)

    for name in ["eval mode (running statistics)", "BatchNorm with batch statistics"]:
        model = V1Model().to(device)  # fresh copy: train-mode BN changes running stats
        ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        acc, pred = score(model, loader, device, bn_batch_stats=name.startswith("BatchNorm"))
        counts = {config.CLASSES[i]: n for i, n in enumerate(pred) if n}
        print(f"{name}: accuracy on {len(ds)} BKL/DF images = {acc:.2f}%, predictions {counts}")


if __name__ == "__main__":
    main()

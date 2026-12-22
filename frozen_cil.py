"""
Class-incremental learning with a frozen pretrained model.

The image model is never trained. Every image is turned into a feature
vector once, and only a small classifier on top is learned. Three runs:

  frozen_ncm    each class is the average feature of its training images;
                an image goes to the closest class average (no training)
  frozen_head   a linear layer trained task by task, with a replay memory of
                stored feature vectors (same 2000 budget as train.py),
                class-balanced loss and weight aligning
  frozen_joint  the same linear layer trained on all classes at once
                (the ceiling for this frozen model)

    python frozen_cil.py --backbone dinov2_vitb14
    python frozen_cil.py --backbone convnext_tiny
"""

import os
import json
import time
import random
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix

import config
from data_preprocessing import load_splits, SkinLesionDataset, get_transforms
from models.cicl_model import CICLNet, mask_unseen, herding, weight_align
from train import forgetting, accuracy, set_seed


def load_backbone(name, pretrained=True):
    """Return a frozen feature extractor: images -> (batch, dim)."""
    if name.startswith("dinov2"):
        try:
            net = torch.hub.load("facebookresearch/dinov2", name)
        except Exception as e:
            # same weights through timm, if torch.hub cannot reach GitHub
            print(f"torch.hub failed ({e}); trying timm")
            import timm
            timm_names = {"dinov2_vits14": "vit_small_patch14_dinov2.lvd142m",
                          "dinov2_vitb14": "vit_base_patch14_dinov2.lvd142m"}
            net = timm.create_model(timm_names[name], pretrained=True, num_classes=0, img_size=224)
    else:
        net = CICLNet(config.NUM_CLASSES, name, pretrained=pretrained).backbone
    net.eval()
    for p in net.parameters():
        p.requires_grad = False
    return net


@torch.no_grad()
def extract(net, df, device, batch_size):
    ds = SkinLesionDataset(df["cached_path"], df["label"], get_transforms(False))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=config.NUM_WORKERS, pin_memory=device.type == "cuda")
    feats = []
    for k, (x, _) in enumerate(loader):
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            feats.append(net(x.to(device)).float().cpu())
        if k % 100 == 0:
            print(f"  {k * batch_size}/{len(ds)}")
    return torch.cat(feats), torch.tensor(ds.labels)


def get_features(args, df, device):
    """Features for every image, computed once and cached."""
    path = os.path.join(config.CACHE_DIR, f"features_{args.backbone}.pt")
    if os.path.exists(path):
        print(f"Using cached features {path}")
        return torch.load(path)
    print(f"Extracting features with {args.backbone}...")
    start = time.time()
    net = load_backbone(args.backbone, pretrained=not args.no_pretrained).to(device)
    out = {}
    for split in ["train", "val", "test"]:
        part = df[df.split == split].reset_index(drop=True)
        out[split] = extract(net, part, device, args.batch_size)
    torch.save(out, path)
    print(f"Feature extraction took {(time.time() - start) / 60:.1f} min")
    return out


def pick(data, classes):
    feats, labels = data
    keep = torch.isin(labels, torch.tensor(classes))
    return feats[keep], labels[keep]


# ------------------------------------------------------------- classifiers

class NCM:
    """Nearest class mean on L2-normalised features."""
    def __init__(self, dim):
        self.means = torch.zeros(config.NUM_CLASSES, dim)

    def learn(self, feats, labels, classes):
        f = F.normalize(feats, dim=1)
        for c in classes:
            self.means[c] = F.normalize(f[labels == c].mean(0), dim=0)

    def predict(self, feats, seen):
        logits = F.normalize(feats, dim=1) @ self.means.T
        return mask_unseen(logits, seen).argmax(1)


class LinearHead:
    """Linear layer on normalised features, trained with class-balanced loss.
    Features are scaled up after normalising (cosine-classifier style), so the
    logits can get large enough to train in a reasonable number of steps."""
    SCALE = 16.0
    MIN_STEPS = 1500  # small tasks get more epochs so every task trains enough

    def __init__(self, dim, device, epochs, lr):
        self.fc = nn.Linear(dim, config.NUM_CLASSES, bias=False).to(device)
        self.device, self.epochs, self.lr = device, epochs, lr

    def learn(self, feats, labels, seen, batch_size=128):
        x = (self.SCALE * F.normalize(feats, dim=1)).to(self.device)
        y = labels.to(self.device)
        counts = torch.bincount(y, minlength=config.NUM_CLASSES).float()
        weight = torch.zeros(config.NUM_CLASSES, device=self.device)
        weight[seen] = counts[seen].sum() / (len(seen) * counts[seen].clamp_min(1))
        steps_per_epoch = -(-len(x) // batch_size)
        epochs = max(self.epochs, -(-self.MIN_STEPS // steps_per_epoch))
        opt = torch.optim.Adam(self.fc.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        for _ in range(epochs):
            perm = torch.randperm(len(x), device=self.device)
            for i in range(0, len(x), batch_size):
                b = perm[i:i + batch_size]
                logits = mask_unseen(self.fc(x[b]), seen)
                loss = F.cross_entropy(logits, y[b], weight=weight)
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()

    @torch.no_grad()
    def predict(self, feats, seen):
        logits = self.fc((self.SCALE * F.normalize(feats, dim=1)).to(self.device))
        return mask_unseen(logits, seen).argmax(1).cpu()


# ------------------------------------------------------------------- runs

def run(method, feats, tasks, args, device):
    set_seed(args.seed)
    start = time.time()
    dim = feats["train"][0].shape[1]
    joint = method == "frozen_joint"
    train_tasks = [sum(tasks, [])] if joint else tasks
    name = f"{method}_{args.backbone}_seed{args.seed}"
    print(f"\n########## {name} ##########")

    clf = NCM(dim) if method == "frozen_ncm" else LinearHead(dim, device, args.epochs, args.lr)
    memory = {}  # class -> stored feature vectors (frozen_head only)
    history = {"run": name, "args": {**vars(args), "run": method},
               "options": {"replay": method == "frozen_head", "kd": False, "ewc": False,
                           "wa": method == "frozen_head", "joint": joint, "frozen": True},
               "tasks": tasks, "trained_as": train_tasks,
               "test_acc_matrix": [], "after_task": []}

    seen = []
    for t, new in enumerate(train_tasks):
        old = list(seen)
        seen = old + list(new)
        fx, fy = pick(feats["train"], new)
        if method == "frozen_head" and memory:
            fx = torch.cat([fx] + [m for m in memory.values()])
            fy = torch.cat([fy] + [torch.full((len(m),), c) for c, m in memory.items()])
        clf.learn(fx, fy, seen) if isinstance(clf, LinearHead) else clf.learn(fx, fy, new)

        info = {"task": t, "seen": [config.CLASSES[c] for c in seen]}
        if method == "frozen_head" and old:
            info["wa_gamma"] = weight_align(clf.fc, old, list(new))
        if method == "frozen_head" and t < len(train_tasks) - 1:
            m = args.memory // len(seen)
            for c in memory:
                memory[c] = memory[c][:m]
            for c in new:
                cf, _ = pick(feats["train"], [c])
                memory[c] = cf[herding(cf, m)]

        vx, vy = pick(feats["val"], seen)
        info["val_balanced_acc"] = float(balanced_accuracy_score(vy, clf.predict(vx, seen)) * 100)

        row = []
        for j, tc in enumerate(tasks):
            if joint or j <= t:
                tx, ty = pick(feats["test"], tc)
                row.append(accuracy(clf.predict(tx, seen).numpy(), ty.numpy()))
        history["test_acc_matrix"].append(row)

        ax, ay = pick(feats["test"], seen)
        ap = clf.predict(ax, seen).numpy()
        ay = ay.numpy()
        info.update(test_acc=accuracy(ap, ay),
                    test_balanced_acc=float(balanced_accuracy_score(ay, ap) * 100),
                    test_macro_f1=float(f1_score(ay, ap, labels=seen, average="macro") * 100))
        history["after_task"].append(info)
        print(f"task {t}: test per task " + "  ".join(f"T{j} {a:.2f}%" for j, a in enumerate(row))
              + f" | all seen: balanced {info['test_balanced_acc']:.2f}%  val balanced {info['val_balanced_acc']:.2f}%")

    acc = history["test_acc_matrix"]
    avg_f, per_f = (None, []) if joint else forgetting(acc)
    cm = confusion_matrix(ay, ap, labels=list(range(config.NUM_CLASSES)))
    recall = [float(cm[i, i] / cm[i].sum() * 100) if cm[i].sum() else None for i in range(config.NUM_CLASSES)]
    last = history["after_task"][-1]
    history["final"] = {
        "avg_acc": float(np.mean(acc[-1])), "avg_forgetting": avg_f, "forgetting_per_task": per_f,
        "test_acc": last["test_acc"], "test_balanced_acc": last["test_balanced_acc"],
        "test_macro_f1": last["test_macro_f1"],
        "recall_per_class": dict(zip(config.CLASSES, recall)), "confusion_matrix": cm.tolist(),
        "total_minutes": round((time.time() - start) / 60, 1),
    }
    out_dir = os.path.join(config.RESULTS_DIR, name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    fin = history["final"]
    print(f"Finished {name}: average accuracy {fin['avg_acc']:.2f}%, average forgetting "
          f"{'-' if avg_f is None else round(avg_f, 2)}, balanced accuracy {fin['test_balanced_acc']:.2f}%")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", default="dinov2_vitb14")
    p.add_argument("--methods", nargs="+", default=["frozen_ncm", "frozen_head", "frozen_joint"])
    p.add_argument("--epochs", type=int, default=30, help="epochs for the linear head")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--memory", type=int, default=config.MEMORY_SIZE)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    df = load_splits()
    feats = get_features(args, df, device)
    tasks = [config.task_classes(t) for t in range(config.NUM_TASKS)]
    for m in args.methods:
        run(m, feats, tasks, args, device)


if __name__ == "__main__":
    main()

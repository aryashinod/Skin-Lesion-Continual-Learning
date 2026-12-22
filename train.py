"""
Class-incremental training on skin lesion images.

Each run trains on the 4 tasks in order (2 new classes per task) and, after
every task, tests on the test images of every task seen so far. That gives
an accuracy table acc[i][j] = accuracy on task j after learning task i,
from which forgetting is computed.

Examples:
    python train.py --run finetune
    python train.py --run replay_kd_ewc
    python train.py --run improved --epochs 10
    python train.py --run joint
    python train.py --run improved_noewc --backbone convnext_tiny
"""

import os
import json
import time
import random
import argparse
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix

import config
from data_preprocessing import load_splits, SkinLesionDataset, get_transforms
from models.cicl_model import (
    CICLNet, mask_unseen, ExemplarMemory, OnlineEWC,
    distillation_loss, frozen_copy, weight_align,
)


# Each run switches methods on or off. "improved" adds the changes that are
# meant to reduce forgetting further: a lower learning rate for the pretrained
# backbone, weight aligning, and class-balanced sampling.
RUNS = {
    "finetune":      {},
    "ewc":           {"ewc": True},
    "replay":        {"replay": True},
    "replay_kd":     {"replay": True, "kd": True},
    "replay_kd_ewc": {"replay": True, "kd": True, "ewc": True},
    "improved":      {"replay": True, "kd": True, "ewc": True,
                      "wa": True, "balanced": True, "lr_backbone": 1e-4},
    "joint":         {"joint": True},
    # round 2: EWC did not help in round 1, so it is left out here, and the
    # joint run gets the same training fixes so it is a fair ceiling
    "improved_noewc": {"replay": True, "kd": True,
                       "wa": True, "balanced": True, "lr_backbone": 1e-4},
    "joint_fixed":   {"joint": True, "balanced": True, "lr_backbone": 1e-4},
    # round 3: logit adjustment instead of balanced sampling for the rare classes
    "improved_la":   {"replay": True, "kd": True, "wa": True,
                      "logit_adjust": True, "lr_backbone": 1e-4},
}


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, choices=RUNS.keys())
    p.add_argument("--epochs", type=int, default=config.EPOCHS_PER_TASK)
    p.add_argument("--lr-backbone", type=float, default=None)
    p.add_argument("--lr-head", type=float, default=config.LR_HEAD)
    p.add_argument("--memory", type=int, default=config.MEMORY_SIZE)
    p.add_argument("--ewc-lambda", type=float, default=config.EWC_LAMBDA)
    p.add_argument("--kd-lambda", type=float, default=config.KD_LAMBDA)
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--backbone", default="densenet201")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--freeze-blocks", type=int, default=0,
                   help="DINOv2 only: keep the first N transformer blocks fixed")
    p.add_argument("--max-per-class", type=int, default=None,
                   help="use at most this many training images per class (quick tests)")
    p.add_argument("--device", default=None)
    p.add_argument("--save-checkpoint", action="store_true")
    p.add_argument("--tag", default="", help="added to the output folder name")
    args = p.parse_args()

    opts = {"replay": False, "kd": False, "ewc": False, "wa": False, "balanced": False,
            "logit_adjust": False, "joint": False, "lr_backbone": config.LR_BACKBONE}
    opts.update(RUNS[args.run])
    if args.lr_backbone is not None:
        opts["lr_backbone"] = args.lr_backbone
    return args, opts


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(paths, labels, train, batch_size, balanced=False, seed=0):
    ds = SkinLesionDataset(paths, labels, get_transforms(train))
    common = dict(batch_size=batch_size, num_workers=config.NUM_WORKERS,
                  pin_memory=torch.cuda.is_available())
    if not train:
        return DataLoader(ds, shuffle=False, **common)
    g = torch.Generator().manual_seed(seed)
    if balanced:
        counts = Counter(ds.labels)
        weights = [1.0 / counts[l] for l in ds.labels]
        sampler = WeightedRandomSampler(weights, num_samples=len(ds), replacement=True, generator=g)
        return DataLoader(ds, sampler=sampler, drop_last=True, **common)
    return DataLoader(ds, shuffle=True, drop_last=True, generator=g, **common)


@torch.no_grad()
def predict(model, loader, seen, device):
    model.eval()
    preds, labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = mask_unseen(model(x), seen)
        preds.append(logits.argmax(1).cpu())
        labels.append(y)
    model.train()
    return torch.cat(preds).numpy(), torch.cat(labels).numpy()


@torch.no_grad()
def extract_features(model, paths, device, batch_size):
    loader = make_loader(paths, [0] * len(paths), False, batch_size)
    model.eval()
    feats = []
    for x, _ in loader:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            feats.append(model.features(x.to(device)).float().cpu())
    model.train()
    return torch.cat(feats)


def accuracy(p, y):
    return float((p == y).mean() * 100) if len(y) else float("nan")


def forgetting(acc):
    """Average over all but the last task of (best accuracy it ever had -
    accuracy at the end). Chaudhry et al., 2018."""
    last = len(acc) - 1
    if last < 1:
        return None, []
    per_task = [max(acc[i][j] for i in range(j, last)) - acc[last][j] for j in range(last)]
    return float(np.mean(per_task)), per_task


def main():
    args, opts = get_args()
    set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.backends.cudnn.benchmark = device.type == "cuda"
    use_amp = device.type == "cuda"

    run_name = args.run
    if args.backbone != "densenet201":
        run_name += f"_{args.backbone}"
    run_name += (f"_{args.tag}" if args.tag else "") + f"_seed{args.seed}"
    out_dir = os.path.join(config.RESULTS_DIR, run_name)
    os.makedirs(out_dir, exist_ok=True)
    print(f"Run: {run_name}  device: {device}  options: {opts}")

    # ---------------------------------------------------------------- data
    df = load_splits()
    if args.max_per_class:
        train_part = (df[df.split == "train"].sample(frac=1, random_state=args.seed)
                      .groupby("label").head(args.max_per_class))
        df = pd.concat([train_part, df[df.split != "train"]])

    tasks = [config.task_classes(t) for t in range(config.NUM_TASKS)]
    train_tasks = [sum(tasks, [])] if opts["joint"] else tasks

    def rows(split, classes):
        sub = df[(df.split == split) & (df.label.isin(classes))]
        return sub["cached_path"].tolist(), sub["label"].tolist()

    test_loaders = [make_loader(*rows("test", c), False, args.batch_size) for c in tasks]

    # --------------------------------------------------------------- model
    model = CICLNet(config.NUM_CLASSES, args.backbone, pretrained=not args.no_pretrained).to(device)
    if args.freeze_blocks:
        n = model.freeze_blocks(args.freeze_blocks)
        print(f"Froze the first {args.freeze_blocks} blocks ({n / 1e6:.1f}M weights)")
    memory = ExemplarMemory(args.memory) if opts["replay"] else None
    ewc = OnlineEWC() if opts["ewc"] else None
    old_model = None

    history = {
        "run": run_name,
        "options": opts,
        "args": vars(args),
        "tasks": tasks,
        "trained_as": train_tasks,
        "input_size": config.INPUT_SIZE,
        "counts": {s: {config.CLASSES[k]: int(v) for k, v in
                       df[df.split == s].label.value_counts().sort_index().items()}
                   for s in ["train", "val", "test"]},
        "epochs": [],
        "after_task": [],
        "test_acc_matrix": [],
    }

    seen = []
    for t, new_classes in enumerate(train_tasks):
        start = time.time()
        old_classes = list(seen)
        seen = old_classes + list(new_classes)
        print(f"\n=== Task {t}: new classes {[config.CLASSES[c] for c in new_classes]} ===")

        paths, labels = rows("train", new_classes)
        if memory is not None and len(memory):
            mp, ml = memory.as_lists()
            paths, labels = paths + mp, labels + ml
            print(f"Training images: {len(paths) - len(mp)} new + {len(mp)} from memory")
        else:
            print(f"Training images: {len(paths)}")

        loader = make_loader(paths, labels, True, args.batch_size, opts["balanced"], args.seed + t)

        # Logit adjustment (Menon et al., 2021): during training only, add
        # log(class frequency) to each class score, so frequent classes have to
        # win by a larger margin. At test time the plain scores are used.
        la_bias = None
        if opts["logit_adjust"]:
            counts = torch.bincount(torch.tensor(labels), minlength=config.NUM_CLASSES).float()
            la_bias = torch.zeros(config.NUM_CLASSES)
            la_bias[seen] = torch.log(counts[seen].clamp_min(1) / counts[seen].sum())
            la_bias = la_bias.to(device)
        val_loader = make_loader(*rows("val", seen), False, args.batch_size)

        optimizer = torch.optim.Adam(model.param_groups(opts["lr_backbone"], args.lr_head),
                                     weight_decay=config.WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        for epoch in range(1, args.epochs + 1):
            model.train()
            sums = Counter()
            n_batches = 0
            for x, y in loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, enabled=use_amp):
                    logits = mask_unseen(model(x), seen)
                    ce_logits = logits.float() if la_bias is None else logits.float() + la_bias
                    ce = F.cross_entropy(ce_logits, y)
                    loss = ce
                    kd = torch.zeros((), device=device)
                    if old_model is not None and old_classes:
                        with torch.no_grad():
                            old_logits = old_model(x)
                        kd = distillation_loss(logits, old_logits, old_classes, config.KD_TEMPERATURE)
                        loss = loss + args.kd_lambda * kd
                ewc_pen = torch.zeros((), device=device)
                if ewc is not None and ewc.ready:
                    ewc_pen = ewc.penalty(model)
                    loss = loss + args.ewc_lambda * ewc_pen

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                sums["loss"] += loss.item()
                sums["ce"] += ce.item()
                sums["kd"] += kd.item()
                sums["ewc"] += (args.ewc_lambda * ewc_pen).item()
                n_batches += 1
            scheduler.step()

            vp, vy = predict(model, val_loader, seen, device)
            row = {k: v / max(1, n_batches) for k, v in sums.items()}
            row.update(task=t, epoch=epoch, val_acc=accuracy(vp, vy),
                       val_balanced_acc=float(balanced_accuracy_score(vy, vp) * 100),
                       seconds=round(time.time() - start, 1))
            history["epochs"].append(row)
            print(f"task {t} epoch {epoch}/{args.epochs}  loss {row['loss']:.4f} "
                  f"(ce {row['ce']:.4f}, kd {row['kd']:.4f}, ewc {row['ewc']:.4f})  "
                  f"val acc {row['val_acc']:.2f}%  balanced {row['val_balanced_acc']:.2f}%")

        info = {"task": t, "seen": [config.CLASSES[c] for c in seen]}

        # Rescale the last layer so new classes are not favoured
        if opts["wa"] and old_classes:
            info["wa_gamma"] = weight_align(model.fc, old_classes, list(new_classes))
            print(f"Weight aligning: new-class weights scaled by {info['wa_gamma']:.3f}")

        # Test on every task seen so far
        row = []
        for j, tl in enumerate(test_loaders):
            if opts["joint"] or j <= t:
                p, y = predict(model, tl, seen, device)
                row.append(accuracy(p, y))
        history["test_acc_matrix"].append(row)
        print("Test accuracy per task: " + "  ".join(f"T{j} {a:.2f}%" for j, a in enumerate(row)))

        all_p, all_y = predict(model, make_loader(*rows("test", seen), False, args.batch_size), seen, device)
        info.update(test_acc=accuracy(all_p, all_y),
                    test_balanced_acc=float(balanced_accuracy_score(all_y, all_p) * 100),
                    test_macro_f1=float(f1_score(all_y, all_p, labels=seen, average="macro") * 100))
        print(f"All seen classes: acc {info['test_acc']:.2f}%  balanced {info['test_balanced_acc']:.2f}%  "
              f"macro F1 {info['test_macro_f1']:.2f}%")

        # Prepare for the next task
        is_last = t == len(train_tasks) - 1
        if not is_last:
            eval_paths, eval_labels = rows("train", new_classes)
            if memory is not None:
                m = memory.per_class(len(seen))
                memory.shrink(m)
                for c in new_classes:
                    cp = [p for p, l in zip(eval_paths, eval_labels) if l == c]
                    if len(cp) > config.HERDING_POOL:
                        cp = random.Random(args.seed).sample(cp, config.HERDING_POOL)
                    memory.add_class(c, cp, extract_features(model, cp, device, args.batch_size), m)
                info["memory_per_class"] = m
                info["memory_total"] = len(memory)
            if ewc is not None:
                ds = SkinLesionDataset(eval_paths, eval_labels, get_transforms(False))
                ewc.update(model, ds, seen, device, config.FISHER_SAMPLES)
                info.update(ewc.fisher_stats())
            if opts["kd"]:
                old_model = frozen_copy(model)

        info["seconds"] = round(time.time() - start, 1)
        history["after_task"].append(info)
        print(f"Task {t} took {info['seconds'] / 60:.1f} min")

    # ------------------------------------------------------------- summary
    acc = history["test_acc_matrix"]
    avg_forgetting, per_task_forgetting = (None, []) if opts["joint"] else forgetting(acc)
    cm = confusion_matrix(all_y, all_p, labels=list(range(config.NUM_CLASSES)))
    recall = [float(cm[i, i] / cm[i].sum() * 100) if cm[i].sum() else None
              for i in range(config.NUM_CLASSES)]
    history["final"] = {
        "avg_acc": float(np.mean(acc[-1])),
        "avg_forgetting": avg_forgetting,
        "forgetting_per_task": per_task_forgetting,
        "test_acc": history["after_task"][-1]["test_acc"],
        "test_balanced_acc": history["after_task"][-1]["test_balanced_acc"],
        "test_macro_f1": history["after_task"][-1]["test_macro_f1"],
        "recall_per_class": dict(zip(config.CLASSES, recall)),
        "confusion_matrix": cm.tolist(),
        "total_minutes": round(sum(i["seconds"] for i in history["after_task"]) / 60, 1),
    }
    with open(os.path.join(out_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    if args.save_checkpoint:
        os.makedirs(config.MODEL_SAVE_DIR, exist_ok=True)
        torch.save({"model_state_dict": model.state_dict(), "run": run_name},
                   os.path.join(config.MODEL_SAVE_DIR, f"{run_name}.pth"))

    fin = history["final"]
    print(f"\nFinished {run_name}: average accuracy {fin['avg_acc']:.2f}%, "
          f"average forgetting {fin['avg_forgetting'] if fin['avg_forgetting'] is None else round(fin['avg_forgetting'], 2)}, "
          f"balanced accuracy {fin['test_balanced_acc']:.2f}%, total {fin['total_minutes']} min")
    print(f"Saved {out_dir}/history.json")


if __name__ == "__main__":
    main()

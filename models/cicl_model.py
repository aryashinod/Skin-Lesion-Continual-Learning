"""
Model and the three anti-forgetting methods:
  - exemplar replay with herding selection (iCaRL-style fixed memory)
  - EWC (online version: one anchor, Fisher summed over tasks)
  - knowledge distillation on the old classes (LwF-style)
plus weight aligning, which rescales the last layer after each task so the
newest classes do not win every prediction.
"""

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


DINOV2_TIMM = {"dinov2_vits14": "vit_small_patch14_dinov2.lvd142m",
               "dinov2_vitb14": "vit_base_patch14_dinov2.lvd142m"}


def load_dinov2(name, pretrained=True, img_size=224):
    """DINOv2 from torch.hub; falls back to the same weights through timm."""
    if pretrained:
        try:
            return torch.hub.load("facebookresearch/dinov2", name)
        except Exception as e:
            print(f"torch.hub failed ({e}); trying timm")
    import timm
    return timm.create_model(DINOV2_TIMM[name], pretrained=pretrained,
                             num_classes=0, img_size=img_size)


class CICLNet(nn.Module):
    def __init__(self, num_classes, backbone="densenet201", pretrained=True):
        super().__init__()
        if backbone == "densenet201":
            weights = models.DenseNet201_Weights.IMAGENET1K_V1 if pretrained else None
            net = models.densenet201(weights=weights)
            feat_dim = net.classifier.in_features
            net.classifier = nn.Identity()
        elif backbone == "convnext_tiny":
            weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
            net = models.convnext_tiny(weights=weights)
            feat_dim = net.classifier[2].in_features
            net.classifier[2] = nn.Identity()  # keep the LayerNorm and Flatten
        elif backbone == "efficientnet_v2_s":
            weights = models.EfficientNet_V2_S_Weights.IMAGENET1K_V1 if pretrained else None
            net = models.efficientnet_v2_s(weights=weights)
            feat_dim = net.classifier[1].in_features
            net.classifier = nn.Identity()
        elif backbone.startswith("dinov2"):
            net = load_dinov2(backbone, pretrained)
            feat_dim = net.embed_dim
        elif backbone == "tiny":
            # very small network, only for quick tests on CPU
            net = nn.Sequential(
                nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            )
            feat_dim = 32
        else:
            raise ValueError(f"unknown backbone {backbone}")

        self.backbone = net
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(feat_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )
        # no bias, so weight aligning only has to deal with the weights
        self.fc = nn.Linear(512, num_classes, bias=False)

    def freeze_blocks(self, n):
        """Keep the first n transformer blocks (and the patch embedding) fixed;
        only the later blocks, the head and the classifier train."""
        if n <= 0:
            return 0
        frozen = 0
        early = ("patch_embed", "cls_token", "pos_embed", "mask_token", "register_tokens")
        for name, p in self.backbone.named_parameters():
            parts = name.split(".")
            if name.startswith(early) or (parts[0] == "blocks" and int(parts[1]) < n):
                p.requires_grad = False
                frozen += p.numel()
        return frozen

    def features(self, x):
        return self.backbone(x)

    def forward(self, x):
        return self.fc(self.head(self.backbone(x)))

    def param_groups(self, lr_backbone, lr_head):
        return [
            {"params": [p for p in self.backbone.parameters() if p.requires_grad], "lr": lr_backbone},
            {"params": list(self.head.parameters()) + list(self.fc.parameters()), "lr": lr_head},
        ]


def mask_unseen(logits, seen_classes):
    """Classes the model has not been taught yet cannot be predicted."""
    mask = torch.ones(logits.shape[1], dtype=torch.bool, device=logits.device)
    mask[seen_classes] = False
    return logits.masked_fill(mask, -1e4)


# ------------------------------------------------------------------ replay

def herding(features, m):
    """Pick m samples whose running mean stays closest to the class mean.
    features: (n, d) tensor. Returns indices in the order they were picked."""
    feats = F.normalize(features.float(), dim=1)
    mu = feats.mean(0)
    picked = []
    running_sum = torch.zeros_like(mu)
    available = torch.ones(len(feats), dtype=torch.bool)
    for k in range(1, min(m, len(feats)) + 1):
        candidate_means = (running_sum.unsqueeze(0) + feats) / k
        dist = (candidate_means - mu).norm(dim=1)
        dist[~available] = float("inf")
        i = int(dist.argmin())
        picked.append(i)
        available[i] = False
        running_sum += feats[i]
    return picked


class ExemplarMemory:
    """Fixed total budget shared by every class seen so far. When new classes
    arrive, each old class keeps only its first (most representative) items."""

    def __init__(self, budget):
        self.budget = budget
        self.items = {}  # class -> list of image paths, best first

    def per_class(self, num_classes):
        return self.budget // max(1, num_classes)

    def shrink(self, m):
        for c in self.items:
            self.items[c] = self.items[c][:m]

    def add_class(self, cls, paths, features, m):
        order = herding(features, m)
        self.items[cls] = [paths[i] for i in order]

    def as_lists(self):
        paths, labels = [], []
        for c, ps in self.items.items():
            paths += ps
            labels += [c] * len(ps)
        return paths, labels

    def __len__(self):
        return sum(len(v) for v in self.items.values())


# --------------------------------------------------------------------- EWC

class OnlineEWC:
    """After each task, estimate how much each weight matters (Fisher
    information, here the average squared gradient per image) and add a
    penalty for moving important weights away from where they ended up."""

    def __init__(self):
        self.fisher = None
        self.anchor = None

    @property
    def ready(self):
        return self.fisher is not None

    def update(self, model, dataset, seen_classes, device, num_samples):
        model.eval()
        params = {n: p for n, p in model.named_parameters() if p.requires_grad}
        fisher = {n: torch.zeros_like(p) for n, p in params.items()}

        n = min(num_samples, len(dataset))
        idx = torch.randperm(len(dataset))[:n].tolist()
        for i in idx:
            x, y = dataset[i]
            x = x.unsqueeze(0).to(device)
            y = torch.tensor([y], device=device)
            model.zero_grad()
            loss = F.cross_entropy(mask_unseen(model(x), seen_classes), y)
            loss.backward()
            for name, p in params.items():
                if p.grad is not None:
                    fisher[name] += p.grad.detach() ** 2 / n
        model.zero_grad()

        if self.fisher is None:
            self.fisher = fisher
        else:
            for name in fisher:
                self.fisher[name] += fisher[name]
        self.anchor = {n: p.detach().clone() for n, p in params.items()}
        model.train()

    def penalty(self, model):
        loss = 0.0
        for name, p in model.named_parameters():
            if name in self.fisher:
                loss = loss + (self.fisher[name] * (p - self.anchor[name]) ** 2).sum()
        return loss

    def fisher_stats(self):
        total = sum(f.sum().item() for f in self.fisher.values())
        largest = max(f.max().item() for f in self.fisher.values())
        return {"fisher_sum": total, "fisher_max": largest}


# ---------------------------------------------------------- distillation

def distillation_loss(new_logits, old_logits, old_classes, temperature):
    """Keep the new model's answers on the old classes close to the old
    model's. Multiplying by T^2 keeps the gradient size comparable to the
    normal loss when the temperature changes."""
    t = temperature
    old_p = F.softmax(old_logits[:, old_classes].float() / t, dim=1)
    new_logp = F.log_softmax(new_logits[:, old_classes].float() / t, dim=1)
    return F.kl_div(new_logp, old_p, reduction="batchmean") * t * t


def frozen_copy(model):
    old = copy.deepcopy(model)
    old.eval()
    for p in old.parameters():
        p.requires_grad = False
    return old


# --------------------------------------------------------- weight aligning

@torch.no_grad()
def weight_align(fc, old_classes, new_classes):
    """After a task, the new classes' output weights are usually larger than
    the old ones, so the model favours them. Scale the new weights so their
    average size matches the old ones (Zhao et al., CVPR 2020)."""
    w = fc.weight
    old_norm = w[old_classes].norm(dim=1).mean()
    new_norm = w[new_classes].norm(dim=1).mean()
    gamma = (old_norm / new_norm).item()
    w[new_classes] *= gamma
    return gamma

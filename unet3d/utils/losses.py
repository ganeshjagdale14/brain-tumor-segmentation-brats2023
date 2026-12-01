# =============================================================================
# utils/losses.py  —  Dice + cross-entropy loss
# =============================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F
import config

class DiceLoss3D(nn.Module):
    def __init__(self, smooth=1.0, ignore_bg=True):
        super().__init__()
        self.smooth    = smooth
        self.ignore_bg = ignore_bg
    def forward(self, logits, targets):
        C     = logits.shape[1]
        probs = F.softmax(logits, dim=1)
        oh = F.one_hot(targets, num_classes=C)
        oh = oh.permute(0, 4, 1, 2, 3).float()
        p = probs.view(probs.shape[0], C, -1)
        g = oh.view(oh.shape[0],   C, -1)
        inter = (p * g).sum(dim=2)
        union = p.sum(dim=2) + g.sum(dim=2)
        dice  = (2.0 * inter + self.smooth) / (union + self.smooth)
        dice  = dice.mean(dim=0)
        start = 1 if self.ignore_bg else 0
        return 1.0 - dice[start:].mean()

class DiceCELoss3D(nn.Module):
    def __init__(self, dice_weight=config.DICE_WEIGHT, ce_weight=config.CE_WEIGHT):
        super().__init__()
        self.dice_w  = dice_weight
        self.ce_w    = ce_weight
        self.dice_fn = DiceLoss3D(smooth=1.0, ignore_bg=True)
        self.ce_fn   = nn.CrossEntropyLoss()
    def forward(self, logits, targets):
        dice  = self.dice_fn(logits, targets)
        ce    = self.ce_fn(logits, targets)
        total = self.dice_w * dice + self.ce_w * ce
        return total, dice.item(), ce.item()

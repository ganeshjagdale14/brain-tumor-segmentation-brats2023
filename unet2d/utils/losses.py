# =============================================================================
# utils/losses.py
#
# DiceCELoss: soft Dice + cross-entropy for multi-class segmentation.
# Returns (loss, dice_loss, ce_loss). The Dice term leaves out the
# background class, which would otherwise dominate because background
# voxels far outnumber tumor voxels.
# =============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-5, include_background=False):
        super().__init__()
        self.smooth = smooth
        self.include_background = include_background

    def forward(self, logits, labels):
        """
        Args:
            logits: (B, C, H, W) raw scores
            labels: (B, H, W) int64 class indices
        Returns:
            scalar tensor, mean (1 - dice) over classes
        """
        num_classes = logits.shape[1]
        probs = F.softmax(logits, dim=1)
        labels_onehot = F.one_hot(labels, num_classes).permute(0, 3, 1, 2).float()

        dims = (0, 2, 3)
        intersection = torch.sum(probs * labels_onehot, dim=dims)
        cardinality = torch.sum(probs + labels_onehot, dim=dims)

        dice_per_class = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)

        if not self.include_background:
            dice_per_class = dice_per_class[1:]

        return 1.0 - dice_per_class.mean()


class DiceCELoss(nn.Module):
    """Combined Dice + Cross-Entropy loss.

    forward() returns (total_loss, dice_loss_value, ce_loss_value) where
    total_loss is a tensor (for backward()) and the other two are plain
    Python floats (safe to format directly, e.g. f"{dice_loss:.4f}").
    """

    def __init__(self, dice_weight=0.5, ce_weight=0.5, include_background=False):
        super().__init__()
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.dice_loss_fn = DiceLoss(include_background=include_background)
        self.ce_loss_fn = nn.CrossEntropyLoss()

    def forward(self, logits, labels):
        dice_loss = self.dice_loss_fn(logits, labels)
        ce_loss = self.ce_loss_fn(logits, labels)

        total_loss = self.dice_weight * dice_loss + self.ce_weight * ce_loss

        return total_loss, dice_loss.item(), ce_loss.item()

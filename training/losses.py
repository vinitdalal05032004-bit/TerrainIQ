"""
Combined Loss Functions for Semantic Segmentation.
Implements CrossEntropy + Dice Loss for improved IoU performance.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Dice Loss for semantic segmentation.
    Measures overlap between prediction and ground truth.
    """
    def __init__(self, num_classes, ignore_index=255, smooth=1.0):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, predictions, targets):
        """
        Args:
            predictions: (B, C, H, W) raw logits
            targets:     (B, H, W) class indices
        """
        # Create a valid mask (ignore pixels with ignore_index)
        valid_mask = (targets != self.ignore_index)

        # Softmax over class dimension
        probs = F.softmax(predictions, dim=1)

        # One-hot encode targets, replacing ignore_index with 0 temporarily
        targets_clean = targets.clone()
        targets_clean[~valid_mask] = 0
        one_hot = F.one_hot(targets_clean, self.num_classes)  # (B, H, W, C)
        one_hot = one_hot.permute(0, 3, 1, 2).float()         # (B, C, H, W)

        # Expand valid mask to match class dimension
        valid_mask_expanded = valid_mask.unsqueeze(1).float()  # (B, 1, H, W)

        # Apply valid mask
        probs = probs * valid_mask_expanded
        one_hot = one_hot * valid_mask_expanded

        # Compute Dice per class
        dims = (0, 2, 3)  # sum over batch, height, width
        intersection = (probs * one_hot).sum(dims)
        cardinality = (probs + one_hot).sum(dims)
        dice_score = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)

        return 1.0 - dice_score.mean()


class CombinedLoss(nn.Module):
    """
    Combined CrossEntropy + Dice Loss.
    CE handles pixel classification, Dice optimizes region overlap (IoU proxy).
    """
    def __init__(self, num_classes, class_weights=None, ignore_index=255,
                 ce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

        # CrossEntropy with optional class weights
        if class_weights is not None:
            self.register_buffer("weight_tensor", torch.FloatTensor(class_weights))
            self.ce_loss = nn.CrossEntropyLoss(weight=self.weight_tensor, ignore_index=ignore_index)
        else:
            self.ce_loss = nn.CrossEntropyLoss(ignore_index=ignore_index)

        self.dice_loss = DiceLoss(num_classes, ignore_index=ignore_index)

    def forward(self, predictions, targets):
        ce = self.ce_loss(predictions, targets)
        dice = self.dice_loss(predictions, targets)
        return self.ce_weight * ce + self.dice_weight * dice

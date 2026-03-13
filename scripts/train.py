"""
High-Performance Training Script for Duality AI Offroad Segmentation.
Uses U-Net + ResNet34, Combined CE+Dice Loss, Class Weights, and ReduceLROnPlateau.
"""
import os
import sys
import yaml
import json
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.dataloader import create_dataloaders
from data.dataset_loader import CLASS_NAMES
from training.trainer import Trainer
from training.losses import CombinedLoss


# ══════════════════════════════════════════════════════════════════════════════
# Class weight computation from pixel frequencies (from check_dataset output)
# ══════════════════════════════════════════════════════════════════════════════
PIXEL_COUNTS = {
    "Trees":           52331525,
    "Lush Bushes":     87892776,
    "Dry Grass":      279430843,
    "Dry Bushes":      16268713,
    "Ground Clutter":  65082995,
    "Flowers":         41585811,
    "Logs":             1153995,
    "Rocks":           17743187,
    "Landscape":      362120221,
    "Sky":            557458734,
}

def compute_class_weights():
    """Compute inverse-frequency class weights, capped to avoid explosion."""
    counts = np.array([PIXEL_COUNTS[name] for name in CLASS_NAMES])
    total = counts.sum()
    freq = counts / total
    # Inverse frequency, then normalize so mean weight = 1.0
    weights = 1.0 / (freq + 1e-6)
    weights = weights / np.mean(weights)
    # Cap extreme weights (e.g., Logs) to avoid instability
    weights = np.clip(weights, 0.3, 10.0)
    return weights.tolist()


# ══════════════════════════════════════════════════════════════════════════════
# Graph generation
# ══════════════════════════════════════════════════════════════════════════════
def save_training_graphs(train_losses, val_losses, ious, num_epochs):
    output_dir = "outputs/graphs"
    os.makedirs(output_dir, exist_ok=True)
    epochs_range = range(1, num_epochs + 1)

    # Loss curve
    plt.figure(figsize=(10, 5))
    plt.plot(epochs_range, train_losses, label="Train Loss", color="blue", marker="o", markersize=4)
    plt.plot(epochs_range, val_losses, label="Val Loss", color="red", marker="x", markersize=4)
    plt.title("Training & Validation Loss vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "loss_curve.png"), dpi=150)
    plt.close()

    # IoU curve
    plt.figure(figsize=(10, 5))
    plt.plot(epochs_range, ious, label="Mean IoU", color="green", marker="s", markersize=4)
    plt.title("Validation Mean IoU vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Mean IoU")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "iou_curve.png"), dpi=150)
    plt.close()

    print(f"  Graphs saved to {output_dir}/")


def save_class_iou_chart(class_iou, class_names):
    """Bar chart of per-class IoU from the final epoch."""
    output_dir = "outputs/graphs"
    os.makedirs(output_dir, exist_ok=True)

    plt.figure(figsize=(12, 6))
    colors = plt.cm.tab10(np.linspace(0, 1, len(class_names)))
    bars = plt.bar(class_names, class_iou, color=colors)
    for bar, val in zip(bars, class_iou):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                 f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    plt.title("Per-Class IoU (Final Epoch)")
    plt.xlabel("Class")
    plt.ylabel("IoU")
    plt.xticks(rotation=45, ha="right")
    plt.ylim(0, 1.0)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "per_class_iou.png"), dpi=150)
    plt.close()
    print(f"  Per-class IoU chart saved.")


# ══════════════════════════════════════════════════════════════════════════════
# Main training function
# ══════════════════════════════════════════════════════════════════════════════
def main():
    config_path = "configs/train_config.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    epochs          = config.get("epochs", 30)
    learning_rate   = float(config.get("learning_rate", 0.0003))
    weight_decay    = float(config.get("weight_decay", 0.01))
    num_classes     = config.get("num_classes", 10)
    scheduler_type  = config.get("scheduler", "reduce_on_plateau")
    loss_fn_type    = config.get("loss_function", "ce_dice")
    use_weights     = config.get("use_class_weights", True)
    patience        = config.get("early_stopping_patience", 7)

    device = torch.device(config.get("device", "cuda") if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("  Duality AI Offroad Segmentation — Training Pipeline")
    print("=" * 60)
    print(f"  Device         : {device}")
    print(f"  Epochs         : {epochs}")
    print(f"  Batch Size     : {config.get('batch_size')}")
    print(f"  Image Size     : {config.get('image_size')}")
    print(f"  Learning Rate  : {learning_rate}")
    print(f"  Loss Function  : {loss_fn_type}")
    print(f"  Class Weights  : {use_weights}")
    print(f"  Scheduler      : {scheduler_type}")
    print(f"  Early Stop     : patience={patience}")
    print("=" * 60)

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("outputs/graphs", exist_ok=True)

    # ── DataLoaders ───────────────────────────────────────────────────────
    train_loader, val_loader, _ = create_dataloaders(config_path=config_path, project_root=".")

    # ── Model ─────────────────────────────────────────────────────────────
    print("\n  Initializing U-Net (ResNet34, ImageNet pretrained)...")
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=num_classes,
    )
    model.to(device)

    # ── Loss Function ─────────────────────────────────────────────────────
    class_weights = compute_class_weights() if use_weights else None
    if class_weights:
        print(f"  Class weights: {[f'{w:.2f}' for w in class_weights]}")

    if loss_fn_type == "ce_dice":
        criterion = CombinedLoss(num_classes, class_weights=class_weights, ignore_index=255)
    elif loss_fn_type == "dice":
        from training.losses import DiceLoss
        criterion = DiceLoss(num_classes, ignore_index=255)
    else:
        weight_tensor = torch.FloatTensor(class_weights) if class_weights else None
        criterion = nn.CrossEntropyLoss(weight=weight_tensor, ignore_index=255)

    criterion.to(device)

    # ── Optimizer ─────────────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    # ── Scheduler ─────────────────────────────────────────────────────────
    if scheduler_type == "reduce_on_plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=3
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # ── Trainer ───────────────────────────────────────────────────────────
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        scheduler=scheduler,
        device=device,
        num_classes=num_classes,
        scheduler_type=scheduler_type
    )

    # ── Training Loop ─────────────────────────────────────────────────────
    train_losses, val_losses, val_ious = [], [], []
    best_iou = 0.0
    epochs_no_improve = 0
    final_class_iou = None

    for epoch in range(1, epochs + 1):
        lr_now = optimizer.param_groups[0]["lr"]
        print(f"\n{'─' * 60}")
        print(f"  Epoch {epoch}/{epochs}  |  LR: {lr_now:.6f}")
        print(f"{'─' * 60}")

        train_loss = trainer.train_epoch(train_loader)
        val_loss, mean_iou, class_iou, pixel_acc = trainer.validate_epoch(val_loader)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_ious.append(mean_iou)
        final_class_iou = class_iou

        print(f"\n  Train Loss : {train_loss:.4f}")
        print(f"  Val Loss   : {val_loss:.4f}")
        print(f"  Mean IoU   : {mean_iou:.4f}")
        print(f"  Pixel Acc  : {pixel_acc:.4f}")

        # Per-class IoU
        print("  Per-class IoU:")
        for i, name in enumerate(CLASS_NAMES):
            iou_val = float(class_iou[i]) if i < len(class_iou) else 0.0
            print(f"    {name:15s}: {iou_val:.4f}")

        # Checkpointing
        if mean_iou > best_iou:
            best_iou = mean_iou
            epochs_no_improve = 0
            torch.save(model.state_dict(), "checkpoints/best_model.pth")
            print(f"\n  ⭐ New Best Model! IoU: {best_iou:.4f} → saved to checkpoints/best_model.pth")
        else:
            epochs_no_improve += 1
            print(f"\n  No improvement. Patience: {epochs_no_improve}/{patience}")
            
        # Save training history JSON for frontend
        history = {
            "best_iou": float(best_iou),
            "total_epochs": epoch,
            "train_losses": [float(l) for l in train_losses],
            "val_losses": [float(l) for l in val_losses],
            "val_ious": [float(l) for l in val_ious]
        }
        os.makedirs("outputs", exist_ok=True)
        with open("outputs/training_history.json", "w") as f:
            json.dump(history, f)

        if epochs_no_improve >= patience:
            print(f"  🛑 Early stopping triggered after {patience} epochs without improvement.")
            break

    # ── Post-Training ─────────────────────────────────────────────────────
    actual_epochs = len(train_losses)
    print(f"\n{'=' * 60}")
    print(f"  Training Complete!")
    print(f"  Best Mean IoU : {best_iou:.4f}")
    print(f"  Total Epochs  : {actual_epochs}")
    print(f"{'=' * 60}")

    save_training_graphs(train_losses, val_losses, val_ious, actual_epochs)

    if final_class_iou is not None:
        save_class_iou_chart(final_class_iou, CLASS_NAMES)

    print("\n  All outputs saved to outputs/graphs/")
    print("  Best model saved to checkpoints/best_model.pth")


if __name__ == "__main__":
    main()

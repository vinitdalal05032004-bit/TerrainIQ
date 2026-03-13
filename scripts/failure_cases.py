"""
Failure Case Analysis Script.
Identifies the worst-performing validation images (lowest per-image IoU),
saves overlay visualizations for debugging and jury presentation.
"""
import os
import sys
import yaml
import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
from tqdm import tqdm
import segmentation_models_pytorch as smp

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.dataset_loader import OffroadSegmentationDataset, CLASS_NAMES, COLOR_PALETTE
from data.augmentations import get_validation_augmentation
from evaluation.metrics import Evaluator


def decode_mask_to_rgb(mask):
    """Convert class-index mask to colored RGB image."""
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for cls_idx in range(len(COLOR_PALETTE)):
        rgb[mask == cls_idx] = COLOR_PALETTE[cls_idx]
    return rgb


def denormalize_image(tensor):
    """Undo ImageNet normalization and convert to uint8 numpy array."""
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = tensor.cpu().numpy().transpose(1, 2, 0)  # (C,H,W) -> (H,W,C)
    img = std * img + mean
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    return img


def main():
    config_path = "configs/train_config.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    num_classes = config.get("num_classes", 10)
    image_size = tuple(config.get("image_size", [512, 512]))
    device = torch.device(config.get("device", "cuda") if torch.cuda.is_available() else "cpu")

    print(f"Device: {device}")

    # Load model
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=num_classes,
    )

    checkpoint_path = "checkpoints/best_model.pth"
    if not os.path.exists(checkpoint_path):
        print(f"ERROR: Checkpoint not found at {checkpoint_path}. Train the model first.")
        return

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()

    # Validation dataset
    val_transform = get_validation_augmentation(image_size)
    val_ds = OffroadSegmentationDataset(
        split="val", transform=val_transform, project_root=".",
        config_path=config_path
    )

    output_dir = "outputs/failure_cases"
    os.makedirs(output_dir, exist_ok=True)

    # Evaluate per-image IoU
    results = []
    print(f"Analyzing {len(val_ds)} validation images...")

    with torch.no_grad():
        for idx in tqdm(range(len(val_ds)), desc="Evaluating"):
            image_tensor, mask_tensor, img_name = val_ds[idx]
            image_batch = image_tensor.unsqueeze(0).to(device)
            mask_np = mask_tensor.numpy()

            if device.type == "cuda":
                with torch.cuda.amp.autocast():
                    output = model(image_batch)
            else:
                output = model(image_batch)

            pred = output.argmax(dim=1).squeeze(0).cpu().numpy()

            # Compute per-image IoU
            evaluator = Evaluator(num_classes)
            evaluator.add_batch(mask_np[np.newaxis, ...], pred[np.newaxis, ...])
            img_iou = evaluator.Mean_Intersection_over_Union()

            results.append({
                "name": img_name,
                "iou": img_iou,
                "image_tensor": image_tensor,
                "gt_mask": mask_np,
                "pred_mask": pred,
            })

    # Sort by IoU ascending (worst first)
    results.sort(key=lambda x: x["iou"])

    # Save worst 10 cases
    print(f"\n{'=' * 50}")
    print("  Top 10 Failure Cases (Lowest IoU)")
    print(f"{'=' * 50}")

    for i, res in enumerate(results[:10]):
        img_name = res["name"]
        iou = res["iou"]
        print(f"  {i+1:2d}. {img_name:25s}  IoU: {iou:.4f}")

        # Denormalize image
        img_rgb = denormalize_image(res["image_tensor"])
        gt_colored = decode_mask_to_rgb(res["gt_mask"])
        pred_colored = decode_mask_to_rgb(res["pred_mask"])

        # Create overlay
        overlay = cv2.addWeighted(img_rgb, 0.5, pred_colored, 0.5, 0)

        # Save 4-panel figure
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        axes[0].imshow(img_rgb)
        axes[0].set_title("Original Image")
        axes[0].axis("off")

        axes[1].imshow(gt_colored)
        axes[1].set_title("Ground Truth")
        axes[1].axis("off")

        axes[2].imshow(pred_colored)
        axes[2].set_title("Prediction")
        axes[2].axis("off")

        axes[3].imshow(overlay)
        axes[3].set_title(f"Overlay (IoU: {iou:.3f})")
        axes[3].axis("off")

        fig.suptitle(f"Failure Case #{i+1}: {img_name} — IoU: {iou:.4f}", fontsize=14)
        plt.tight_layout()

        save_path = os.path.join(output_dir, f"failure_{i+1:02d}_iou_{iou:.3f}_{img_name}.png")
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

    print(f"\n  Failure case visualizations saved to {output_dir}/")


if __name__ == "__main__":
    main()

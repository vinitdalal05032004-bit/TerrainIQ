"""
Prediction Visualization Script.
Loads the best model, runs inference on validation images,
and saves side-by-side comparison visualizations.
"""
import os
import sys
import yaml
import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.dataset_loader import OffroadSegmentationDataset, CLASS_NAMES, COLOR_PALETTE
from data.augmentations import get_validation_augmentation


def decode_mask_to_rgb(mask):
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for cls_idx in range(len(COLOR_PALETTE)):
        rgb[mask == cls_idx] = COLOR_PALETTE[cls_idx]
    return rgb


def denormalize_image(tensor):
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = tensor.cpu().numpy().transpose(1, 2, 0)
    img = std * img + mean
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    return img


def main(num_samples=6):
    config_path = "configs/train_config.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    num_classes = config.get("num_classes", 10)
    image_size = tuple(config.get("image_size", [512, 512]))
    device = torch.device(config.get("device", "cuda") if torch.cuda.is_available() else "cpu")

    # Load model
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=num_classes,
    )

    checkpoint_path = "checkpoints/best_model.pth"
    if not os.path.exists(checkpoint_path):
        print(f"ERROR: No checkpoint at {checkpoint_path}. Train the model first.")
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

    output_dir = "outputs/predictions"
    os.makedirs(output_dir, exist_ok=True)

    indices = np.random.choice(len(val_ds), size=min(num_samples, len(val_ds)), replace=False)

    for idx in indices:
        image_tensor, mask_tensor, img_name = val_ds[idx]
        image_batch = image_tensor.unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(image_batch)
        pred = output.argmax(dim=1).squeeze(0).cpu().numpy()

        img_rgb = denormalize_image(image_tensor)
        gt_colored = decode_mask_to_rgb(mask_tensor.numpy())
        pred_colored = decode_mask_to_rgb(pred)
        overlay = cv2.addWeighted(img_rgb, 0.5, pred_colored, 0.5, 0)

        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        axes[0].imshow(img_rgb)
        axes[0].set_title("Original")
        axes[0].axis("off")

        axes[1].imshow(gt_colored)
        axes[1].set_title("Ground Truth")
        axes[1].axis("off")

        axes[2].imshow(pred_colored)
        axes[2].set_title("Prediction")
        axes[2].axis("off")

        axes[3].imshow(overlay)
        axes[3].set_title("Overlay")
        axes[3].axis("off")

        fig.suptitle(f"Prediction: {img_name}", fontsize=14)
        plt.tight_layout()

        save_path = os.path.join(output_dir, f"pred_{img_name}")
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {save_path}")

    # Create a legend image
    fig, ax = plt.subplots(1, 1, figsize=(8, 4))
    for i, name in enumerate(CLASS_NAMES):
        color = COLOR_PALETTE[i] / 255.0
        ax.barh(i, 1, color=color, edgecolor="black", linewidth=0.5)
        ax.text(0.5, i, name, ha="center", va="center", fontsize=10, fontweight="bold")
    ax.set_yticks([])
    ax.set_xticks([])
    ax.set_title("Class Legend")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "class_legend.png"), dpi=150)
    plt.close()

    print(f"\n  {len(indices)} prediction visualizations saved to {output_dir}/")


if __name__ == "__main__":
    main()

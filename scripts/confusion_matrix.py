"""
Confusion Matrix Generator for Semantic Segmentation.
Produces a normalized confusion matrix heatmap from the validation set.
"""
import os
import sys
import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import segmentation_models_pytorch as smp

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.dataset_loader import OffroadSegmentationDataset, CLASS_NAMES
from data.augmentations import get_validation_augmentation
from evaluation.metrics import Evaluator


def main():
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

    # Validation set
    val_transform = get_validation_augmentation(image_size)
    val_ds = OffroadSegmentationDataset(
        split="val", transform=val_transform, project_root=".",
        config_path=config_path
    )

    evaluator = Evaluator(num_classes)

    print(f"Computing confusion matrix on {len(val_ds)} validation images...")
    with torch.no_grad():
        for idx in tqdm(range(len(val_ds))):
            image_tensor, mask_tensor, _ = val_ds[idx]
            image_batch = image_tensor.unsqueeze(0).to(device)
            mask_np = mask_tensor.numpy()

            output = model(image_batch)
            pred = output.argmax(dim=1).squeeze(0).cpu().numpy()

            evaluator.add_batch(mask_np[np.newaxis, ...], pred[np.newaxis, ...])

    # Normalize confusion matrix
    cm = evaluator.confusion_matrix
    cm_normalized = cm / (cm.sum(axis=1, keepdims=True) + 1e-8)

    # Plot
    output_dir = "outputs/graphs"
    os.makedirs(output_dir, exist_ok=True)

    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        square=True,
        vmin=0, vmax=1
    )
    plt.title("Normalized Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("True Class")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=150)
    plt.close()
    print(f"  Confusion matrix saved to {output_dir}/confusion_matrix.png")


if __name__ == "__main__":
    main()

import os
import sys
import numpy as np
import yaml
import cv2
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.dataset_loader import OffroadSegmentationDataset, CLASS_NAMES

def main():
    config_path = "configs/dataset_config.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # We do not use augmentations for validation script as we want to check the raw shapes.
    # However we'll use the dataset loader to read the paths.
    
    print("Checking dataset...")
    train_ds = OffroadSegmentationDataset(split="train", project_root=".", config_path=config_path)
    val_ds = OffroadSegmentationDataset(split="val", project_root=".", config_path=config_path)

    print(f"\nNumber of training images: {len(train_ds)}")
    print(f"Number of validation images: {len(val_ds)}")

    class_counts = {name: 0 for name in CLASS_NAMES}

    print("\nValidating Training Dataset...")
    for idx in tqdm(range(len(train_ds))):
        img_name = train_ds.image_filenames[idx]
        img_path = os.path.join(train_ds.images_dir, img_name)
        mask_path = os.path.join(train_ds.masks_dir, img_name)

        if not os.path.exists(mask_path):
            print(f"ERROR: Mask not found for image {img_name}")
            continue

        image = cv2.imread(img_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
        
        if image.shape[:2] != mask.shape[:2]:
            print(f"ERROR: Dimension mismatch for {img_name}: Image {image.shape[:2]} vs Mask {mask.shape[:2]}")

        # Accumulate pixel counts
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        mask_mapped = train_ds.map_mask_to_classes(mask)
        unique_classes, counts = np.unique(mask_mapped, return_counts=True)
        
        for cls_idx, count in zip(unique_classes, counts):
            if cls_idx < len(CLASS_NAMES):
                class_counts[CLASS_NAMES[cls_idx]] += count

    print("\nMask class distribution (pixels in training set):")
    total_pixels = sum(class_counts.values())
    for name, count in class_counts.items():
        percentage = (count / total_pixels) * 100 if total_pixels > 0 else 0
        print(f"  {name:15s}: {count:12d} ({percentage:>5.2f}%)")

if __name__ == "__main__":
    main()

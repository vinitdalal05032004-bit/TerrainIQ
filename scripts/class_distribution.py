import os
import sys
import numpy as np
import cv2
import yaml
import matplotlib.pyplot as plt
from tqdm import tqdm

# Allow importing from project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.dataset_loader import OffroadSegmentationDataset, CLASS_NAMES

def main():
    config_path = "configs/dataset_config.yaml"
    
    # Initialize the dataset in train split without transform to read raw masks
    train_ds = OffroadSegmentationDataset(split="train", transform=None, project_root=".", config_path=config_path)

    print(f"Analyzing class distribution for {len(train_ds)} training images...")

    # Dictionary to hold the counts of pixels for each class
    class_pixel_counts = {name: 0 for name in CLASS_NAMES}

    for idx in tqdm(range(len(train_ds))):
        img_name = train_ds.image_filenames[idx]
        mask_path = os.path.join(train_ds.masks_dir, img_name)

        if not os.path.exists(mask_path):
            continue

        mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
        if mask is None:
            continue
            
        if mask.ndim == 3:
            mask = mask[:, :, 0]

        # Map pixel IDs to consecutive class indices 0..9
        mask_mapped = train_ds.map_mask_to_classes(mask)
        
        # Count the occurrences of each class index
        unique_classes, counts = np.unique(mask_mapped, return_counts=True)
        
        for cls_idx, count in zip(unique_classes, counts):
            if cls_idx < len(CLASS_NAMES):
                class_pixel_counts[CLASS_NAMES[cls_idx]] += count

    total_pixels = sum(class_pixel_counts.values())
    
    print("\n--- Class Distribution ---")
    frequencies = []
    labels = []
    for name, count in class_pixel_counts.items():
        percentage = (count / total_pixels) * 100 if total_pixels > 0 else 0
        frequencies.append(percentage)
        labels.append(name)
        print(f"{name:15s}: {count:12d} pixels ({percentage:5.2f}%)")

    # Generate bar chart
    plt.figure(figsize=(12, 6))
    bars = plt.bar(labels, frequencies, color='skyblue')
    plt.xlabel('Classes')
    plt.ylabel('Frequency (%)')
    plt.title('Pixel Class Distribution in Training Set')
    plt.xticks(rotation=45, ha='right')
    
    # Add percentage labels on top of the bars
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 0.5, f'{yval:.1f}%', ha='center', va='bottom', fontsize=9)
        
    plt.tight_layout()

    # Save chart to outputs/graphs/
    output_dir = os.path.join("outputs", "graphs")
    os.makedirs(output_dir, exist_ok=True)
    
    save_path = os.path.join(output_dir, "class_distribution.png")
    plt.savefig(save_path, dpi=300)
    print(f"\nClass distribution chart saved to {save_path}")

if __name__ == "__main__":
    main()

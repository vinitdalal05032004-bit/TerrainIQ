import os
import sys
import numpy as np
import cv2
import yaml
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.dataset_loader import OffroadSegmentationDataset

def visualize_samples(num_samples=3):
    config_path = "configs/dataset_config.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # Load without augmentations
    train_ds = OffroadSegmentationDataset(split="train", transform=None, project_root=".", config_path=config_path)
    
    indices = np.random.choice(len(train_ds), size=min(num_samples, len(train_ds)), replace=False)

    for idx in indices:
        image_tensor, mask_tensor, img_name = train_ds[idx]
        
        # Convert tensors back to visualization format if required.
        # But we set transform=None.
        # Wait, inside OffroadSegmentationDataset with transform=None, it normalizes to [0, 1] range via float() conversion.
        # Let's read the dataset's conversion logic:
        # image_tensor is FloatTensor [C, H, W] in [0, 1]
        # mask_tensor is LongTensor [H, W]
        
        image_np = (image_tensor.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
        mask_np = mask_tensor.numpy()
        
        # Decode the mask
        colored_mask = train_ds.decode_mask_to_rgb(mask_np)

        # Create overlay (50% image, 50% mask)
        overlay = cv2.addWeighted(image_np, 0.5, colored_mask, 0.5, 0)

        fig, ax = plt.subplots(1, 3, figsize=(15, 5))
        ax[0].imshow(image_np)
        ax[0].set_title(f"Original Image: {img_name}")
        ax[0].axis('off')

        ax[1].imshow(colored_mask)
        ax[1].set_title("Segmentation Mask")
        ax[1].axis('off')

        ax[2].imshow(overlay)
        ax[2].set_title("Overlay Visualization")
        ax[2].axis('off')

        plt.show()

if __name__ == "__main__":
    visualize_samples()

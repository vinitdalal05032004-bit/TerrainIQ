"""
PyTorch Dataset Loader for Offroad Semantic Segmentation.
"""
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import yaml

# Class Mapping from original pixel values to continuous indices (0-9)
CLASS_MAPPING = {
    100:   0,  # Trees
    200:   1,  # Lush Bushes
    300:   2,  # Dry Grass
    500:   3,  # Dry Bushes
    550:   4,  # Ground Clutter
    600:   5,  # Flowers
    700:   6,  # Logs
    800:   7,  # Rocks
    7100:  8,  # Landscape
    10000: 9,  # Sky
}

CLASS_NAMES = [
    "Trees", "Lush Bushes", "Dry Grass", "Dry Bushes", "Ground Clutter",
    "Flowers", "Logs", "Rocks", "Landscape", "Sky",
]

NUM_CLASSES = len(CLASS_NAMES)

# Vectorized lookup table for mapping mask IDs efficiently
# Max ID is 10000, so array size is 10001
_MAX_ID = max(CLASS_MAPPING.keys()) + 1
_LUT = np.full(_MAX_ID, fill_value=255, dtype=np.int64) # 255 for ignore_index
for orig_id, cls_idx in CLASS_MAPPING.items():
    _LUT[orig_id] = cls_idx

# Fixed color palette for visualization (RGB)
COLOR_PALETTE = np.array([
    [ 34, 139,  34],   # 0  Trees            - Forest Green
    [  0, 255,   0],   # 1  Lush Bushes      - Lime
    [210, 180, 140],   # 2  Dry Grass        - Tan
    [139,  90,  43],   # 3  Dry Bushes       - Brown
    [128, 128,   0],   # 4  Ground Clutter   - Olive
    [255,  20, 147],   # 5  Flowers          - Deep Pink
    [139,  69,  19],   # 6  Logs             - Saddle Brown
    [128, 128, 128],   # 7  Rocks            - Grey
    [160,  82,  45],   # 8  Landscape        - Sienna
    [135, 206, 235],   # 9  Sky              - Sky Blue
], dtype=np.uint8)


class OffroadSegmentationDataset(Dataset):
    """
    Dataset to load images and masks for training, validation, and testing.
    """
    def __init__(self, split="train", transform=None, project_root=".", config_path="configs/dataset_config.yaml"):
        assert split in ("train", "val", "test"), f"Invalid split {split}"
        self.split = split
        self.transform = transform
        
        try:
            with open(os.path.join(project_root, config_path), "r") as f:
                config = yaml.safe_load(f)
            dataset_root = os.path.join(project_root, config.get("dataset_path", "dataset"))
        except (FileNotFoundError, yaml.YAMLError):
            dataset_root = os.path.join(project_root, "dataset")

        # Set image/mask directories based on actual dataset split structure
        if split == "train":
            split_dir = os.path.join(dataset_root, "Offroad_Segmentation_Training_Dataset", "Offroad_Segmentation_Training_Dataset", "train")
            self.images_dir = os.path.join(split_dir, "Color_Images")
            self.masks_dir = os.path.join(split_dir, "Segmentation")
            self.has_masks = True
        elif split == "val":
            split_dir = os.path.join(dataset_root, "Offroad_Segmentation_Training_Dataset", "Offroad_Segmentation_Training_Dataset", "val")
            self.images_dir = os.path.join(split_dir, "Color_Images")
            self.masks_dir = os.path.join(split_dir, "Segmentation")
            self.has_masks = True
        elif split == "test":
            split_dir = os.path.join(dataset_root, "Offroad_Segmentation_testImages", "Offroad_Segmentation_testImages")
            self.images_dir = os.path.join(split_dir, "Color_Images")
            self.masks_dir = None
            self.has_masks = False

        if not os.path.isdir(self.images_dir):
            raise FileNotFoundError(f"Image directory not found: {self.images_dir}")

        self.image_filenames = sorted([
            f for f in os.listdir(self.images_dir)
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'))
        ])

        if len(self.image_filenames) == 0:
            raise RuntimeError(f"No images found in {self.images_dir}")

    def __len__(self):
        return len(self.image_filenames)

    @staticmethod
    def map_mask_to_classes(mask: np.ndarray) -> np.ndarray:
        """Applies vectorized LUT to map raw mask IDs to class indices."""
        clipped = np.clip(mask, 0, _MAX_ID - 1).astype(np.int64)
        return _LUT[clipped]

    def decode_mask_to_rgb(self, pred_mask: np.ndarray) -> np.ndarray:
        """Convert a prediction mask (class indices) back to a colored RGB image."""
        rgb_mask = np.zeros((*pred_mask.shape, 3), dtype=np.uint8)
        for class_idx in range(NUM_CLASSES):
            rgb_mask[pred_mask == class_idx] = COLOR_PALETTE[class_idx]
        return rgb_mask

    def __getitem__(self, idx):
        img_name = self.image_filenames[idx]
        img_path = os.path.join(self.images_dir, img_name)

        # 1. Load string using OpenCV (BGR format by default)
        image_bgr = cv2.imread(img_path)
        if image_bgr is None:
            raise ValueError(f"Failed to load image: {img_path}")
        
        # 2. Convert from BGR to RGB
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        if self.has_masks:
            mask_path = os.path.join(self.masks_dir, img_name)
            # Mask loading
            mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
            if mask is None:
                raise ValueError(f"Failed to load mask: {mask_path}")
            
            # Use only one channel if it's 3 channels
            if mask.ndim == 3:
                mask = mask[:, :, 0]

            # 3. Map mask values to consecutive indices
            mask_mapped = self.map_mask_to_classes(mask)

            # 4. Apply augmentations (which includes resize, normalization, ToTensorV2)
            if self.transform:
                augmented = self.transform(image=image_rgb, mask=mask_mapped)
                image_tensor = augmented['image']
                mask_tensor = augmented['mask']
            else:
                image_tensor = torch.from_numpy(image_rgb.transpose(2, 0, 1)).float() / 255.0
                mask_tensor = torch.from_numpy(mask_mapped).long()

            return image_tensor, mask_tensor.long(), img_name
        else:
            # Test mode - no mask
            if self.transform:
                augmented = self.transform(image=image_rgb)
                image_tensor = augmented['image']
            else:
                image_tensor = torch.from_numpy(image_rgb.transpose(2, 0, 1)).float() / 255.0
            
            return image_tensor, img_name

"""
Backend: Inference Engine
Preprocesses an uploaded image, runs model inference, and returns results.
"""
import cv2
import numpy as np
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2


# ImageNet normalization constants
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Class names and color palette
CLASS_NAMES = [
    "Trees", "Lush Bushes", "Dry Grass", "Dry Bushes", "Ground Clutter",
    "Flowers", "Logs", "Rocks", "Landscape", "Sky",
]

COLOR_PALETTE = np.array([
    [ 34, 139,  34],   # Trees            - Forest Green
    [  0, 255,   0],   # Lush Bushes      - Lime
    [210, 180, 140],   # Dry Grass        - Tan
    [139,  90,  43],   # Dry Bushes       - Brown
    [128, 128,   0],   # Ground Clutter   - Olive
    [255,  20, 147],   # Flowers          - Deep Pink
    [139,  69,  19],   # Logs             - Saddle Brown
    [128, 128, 128],   # Rocks            - Grey
    [160,  82,  45],   # Landscape        - Sienna
    [135, 206, 235],   # Sky              - Sky Blue
], dtype=np.uint8)


def get_inference_transform(image_size=(512, 512)):
    """Returns the preprocessing pipeline for inference."""
    h, w = image_size
    return A.Compose([
        A.Resize(height=h, width=w),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def decode_mask_to_rgb(mask):
    """Convert a class-index mask to a colored RGB image."""
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for cls_idx in range(len(COLOR_PALETTE)):
        rgb[mask == cls_idx] = COLOR_PALETTE[cls_idx]
    return rgb


def run_inference(model, image_rgb, device, image_size=(512, 512)):
    """
    Run segmentation inference on an RGB image.

    Args:
        model: PyTorch model in eval mode
        image_rgb: numpy array (H, W, 3) in RGB format
        device: torch device
        image_size: tuple for resize

    Returns:
        pred_mask: (H, W) numpy array of class indices
        colored_mask: (H, W, 3) RGB colored mask
        overlay: (H, W, 3) blended overlay of original + mask
        class_percentages: dict of class name -> percentage
    """
    original_h, original_w = image_rgb.shape[:2]

    # Preprocess
    transform = get_inference_transform(image_size)
    augmented = transform(image=image_rgb)
    input_tensor = augmented["image"].unsqueeze(0).to(device)

    # Inference
    with torch.no_grad():
        output = model(input_tensor)
    pred_mask = output.argmax(dim=1).squeeze(0).cpu().numpy()

    # Resize prediction back to original image size
    pred_mask_resized = cv2.resize(
        pred_mask.astype(np.uint8),
        (original_w, original_h),
        interpolation=cv2.INTER_NEAREST
    )

    # Generate colored mask
    colored_mask = decode_mask_to_rgb(pred_mask_resized)

    # Generate overlay (60% image, 40% mask)
    overlay = cv2.addWeighted(image_rgb, 0.6, colored_mask, 0.4, 0)

    # Compute class percentages
    total_pixels = pred_mask_resized.size
    class_percentages = {}
    for idx, name in enumerate(CLASS_NAMES):
        count = np.sum(pred_mask_resized == idx)
        class_percentages[name] = (count / total_pixels) * 100

    return pred_mask_resized, colored_mask, overlay, class_percentages

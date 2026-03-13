"""
Data augmentation pipelines using Albumentations for training and validation.
"""
import yaml
import albumentations as A
from albumentations.pytorch import ToTensorV2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def get_training_augmentation(image_size=(512, 512), config_path="configs/dataset_config.yaml"):
    """
    Returns training augmentation pipeline.
    Applies Resize, Flip, Rotate, Brightness/Contrast, Noise, Blur, Normalize and ToTensorV2.
    """
    try:
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        aug_cfg = config.get("augmentation_settings", {})
    except (FileNotFoundError, yaml.YAMLError):
        aug_cfg = {}

    h, w = image_size
    return A.Compose([
        A.Resize(height=h, width=w),
        A.HorizontalFlip(p=aug_cfg.get("p_horizontal_flip", 0.5)),
        A.VerticalFlip(p=aug_cfg.get("p_vertical_flip", 0.5)),
        A.RandomRotate90(p=aug_cfg.get("p_random_rotate_90", 0.5)),
        A.ShiftScaleRotate(
            shift_limit=aug_cfg.get("shift_limit", 0.0625),
            scale_limit=aug_cfg.get("scale_limit", 0.1),
            rotate_limit=aug_cfg.get("rotate_limit", 45),
            p=aug_cfg.get("p_shift_scale_rotate", 0.5)
        ),
        A.RandomBrightnessContrast(
            brightness_limit=aug_cfg.get("brightness_limit", 0.2),
            contrast_limit=aug_cfg.get("contrast_limit", 0.2),
            p=aug_cfg.get("p_brightness_contrast", 0.5)
        ),
        A.GaussNoise(p=aug_cfg.get("p_gaussian_noise", 0.2)),
        A.Blur(blur_limit=aug_cfg.get("blur_limit", 3), p=aug_cfg.get("p_blur", 0.2)),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])

def get_validation_augmentation(image_size=(512, 512)):
    """
    Returns validation/test augmentation pipeline (Resize + Normalize).
    """
    h, w = image_size
    return A.Compose([
        A.Resize(height=h, width=w),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])

"""
DataLoader logic for PyTorch training and validation splits.
"""
import yaml
from torch.utils.data import DataLoader

from data.dataset_loader import OffroadSegmentationDataset
from data.augmentations import get_training_augmentation, get_validation_augmentation

def create_dataloaders(config_path="configs/dataset_config.yaml", project_root="."):
    """
    Build DataLoaders from configurations.
    """
    try:
        with open(f"{project_root}/{config_path}", "r") as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        config = {
            "image_size": [512, 512],
            "batch_size": 8,
            "num_workers": 4,
            "dataset_path": "dataset"
        }

    image_size  = tuple(config.get("image_size", (512, 512)))
    batch_size  = config.get("batch_size", 8)
    num_workers = config.get("num_workers", 4)
    dataset_path = config.get("dataset_path", "dataset")

    train_transform = get_training_augmentation(image_size, f"{project_root}/{config_path}")
    val_transform   = get_validation_augmentation(image_size)

    # ── Datasets ──────────────────────────────────────────────────────────
    train_ds = OffroadSegmentationDataset(
        split="train", 
        transform=train_transform, 
        project_root=project_root,
        config_path=config_path
    )
    val_ds = OffroadSegmentationDataset(
        split="val", 
        transform=val_transform, 
        project_root=project_root,
        config_path=config_path
    )

    test_ds = None
    try:
        test_ds = OffroadSegmentationDataset(
            split="test", 
            transform=val_transform, 
            project_root=project_root,
            config_path=config_path
        )
    except FileNotFoundError:
        print("[INFO] test images not found – test loader will be None.")

    # ── Loaders ───────────────────────────────────────────────────────────
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = None
    if test_ds is not None:
        test_loader = DataLoader(
            test_ds, batch_size=1, shuffle=False,
            num_workers=num_workers, pin_memory=True,
        )

    print(f"[DATA] Train: {len(train_ds)} | Val: {len(val_ds)} "
          f"| Test: {len(test_ds) if test_ds else 0}")

    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    train_loader, val_loader, test_loader = create_dataloaders()
    batch = next(iter(train_loader))
    print(f"Image batch shape : {batch[0].shape}")
    print(f"Mask  batch shape : {batch[1].shape}")

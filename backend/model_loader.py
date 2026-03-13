"""
Backend: Model Loader
Loads the U-Net ResNet34 segmentation model from checkpoint.
"""
import os
import torch
import segmentation_models_pytorch as smp


def load_model(checkpoint_path="checkpoints/best_model.pth", num_classes=10, device=None):
    """
    Load the trained U-Net model from a checkpoint file.
    Returns the model in eval mode on the specified device.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,  # We load our own weights
        in_channels=3,
        classes=num_classes,
    )

    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        print(f"[MODEL] Loaded weights from {checkpoint_path}")
    else:
        print(f"[MODEL] WARNING: {checkpoint_path} not found. Using random weights.")

    model.to(device)
    model.eval()
    return model, device

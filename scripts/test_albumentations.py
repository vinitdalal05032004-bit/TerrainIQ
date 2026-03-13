import albumentations as A
import torch
import numpy as np

try:
    print(f"Albumentations version: {A.__version__}")
    h, w = 512, 512
    aug = A.RandomResizedCrop(
        height=h, width=w,
        scale=(0.8, 1.0), p=1.0
    )
    print("Successfully created RandomResizedCrop with height and width")
except Exception as e:
    print(f"Error creating RandomResizedCrop with height/width: {e}")

try:
    aug = A.RandomResizedCrop(
        size=(512, 512),
        scale=(0.8, 1.0), p=1.0
    )
    print("Successfully created RandomResizedCrop with size")
except Exception as e:
    print(f"Error creating RandomResizedCrop with size: {e}")

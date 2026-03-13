import os
import sys
import yaml
import torch

# Allow imports from project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.dataloader import create_dataloaders

def main():
    try:
        with open("configs/config.yaml", "r") as f:
            config = yaml.safe_load(f)
        
        dataset_cfg = {
            "image_size": config["image_size"],
            "batch_size": 2, # Small batch for testing
            "num_workers": 0, # Avoid multiproc issues for now
        }
        
        print("Creating dataloaders...")
        train_loader, val_loader, _ = create_dataloaders(dataset_cfg, project_root=".")
        
        print("Attempting to load a single batch from train_loader...")
        batch = next(iter(train_loader))
        images, masks, filenames = batch
        print(f"Success! Batch shapes - Images: {images.shape}, Masks: {masks.shape}")
        print(f"First image in batch: {filenames[0]}")
        
    except Exception as e:
        print(f"Pipeline verification failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

"""
High-Performance Trainer for Semantic Segmentation.
Supports mixed precision, gradient clipping, per-class IoU, and ReduceLROnPlateau.
"""
import torch
import torch.nn as nn
from tqdm import tqdm
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from evaluation.metrics import Evaluator
from data.dataset_loader import CLASS_NAMES


class Trainer:
    def __init__(self, model, optimizer, criterion, scheduler, device, num_classes,
                 scheduler_type="cosine"):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.scheduler = scheduler
        self.device = device
        self.num_classes = num_classes
        self.scheduler_type = scheduler_type

        # Mixed precision scaler (only active on CUDA)
        self.scaler = torch.cuda.amp.GradScaler(enabled=(self.device.type == "cuda"))

        # Metric evaluator
        self.evaluator = Evaluator(num_classes)

    def train_epoch(self, dataloader):
        """Runs one full training epoch."""
        self.model.train()
        running_loss = 0.0

        pbar = tqdm(dataloader, desc="  Training", leave=True)
        for images, masks, _ in pbar:
            images = images.to(self.device, non_blocking=True)
            masks = masks.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            # Forward + Loss (mixed precision on CUDA)
            if self.device.type == "cuda":
                with torch.cuda.amp.autocast():
                    outputs = self.model(images)
                    loss = self.criterion(outputs, masks)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, masks)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

            running_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        # Step scheduler (cosine steps every epoch, plateau steps after validate)
        if self.scheduler and self.scheduler_type == "cosine":
            self.scheduler.step()

        return running_loss / len(dataloader)

    def validate_epoch(self, dataloader):
        """Runs validation, returns loss, mean IoU, and per-class IoU."""
        self.model.eval()
        self.evaluator.reset()
        running_loss = 0.0

        pbar = tqdm(dataloader, desc="  Validation", leave=True)
        with torch.no_grad():
            for images, masks, _ in pbar:
                images = images.to(self.device, non_blocking=True)
                masks = masks.to(self.device, non_blocking=True)

                if self.device.type == "cuda":
                    with torch.cuda.amp.autocast():
                        outputs = self.model(images)
                        loss = self.criterion(outputs, masks)
                else:
                    outputs = self.model(images)
                    loss = self.criterion(outputs, masks)

                running_loss += loss.item()

                pred = outputs.argmax(dim=1).cpu().numpy()
                target = masks.cpu().numpy()
                self.evaluator.add_batch(target, pred)

        epoch_loss = running_loss / len(dataloader)
        mean_iou = self.evaluator.Mean_Intersection_over_Union()
        class_iou = self.evaluator.Intersection_over_Union_class()
        pixel_acc = self.evaluator.Pixel_Accuracy()

        # Step ReduceLROnPlateau using validation IoU
        if self.scheduler and self.scheduler_type == "reduce_on_plateau":
            self.scheduler.step(mean_iou)

        return epoch_loss, mean_iou, class_iou, pixel_acc

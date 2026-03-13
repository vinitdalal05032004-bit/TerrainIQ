"""
Official Hackathon Testing Pipeline — Offroad Terrain Vision
---------------------------------------------------------
Steps:
1. Load Environment & Dependencies
2. Load Trained Model (checkpoints/best_model.pth)
3. Load Test Dataset (Color Images & Ground Truth)
4. Run Inference
5. Calculate Performance Metrics (mIoU, Per-class IoU)
6. Generate Side-by-Side Visualizations
7. Save Predictions & Overlays
8. Generate Evaluation Report
9. Identify Failure Cases
10. Verify Deliverables Checklist
"""

import os
import sys
import json
import torch
import torch.nn as nn
import numpy as np
import cv2
import matplotlib.pyplot as plt
from tqdm import tqdm
from PIL import Image

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.model_loader import load_model
from backend.inference import run_inference, CLASS_NAMES, COLOR_PALETTE
from evaluation.metrics import Evaluator
from data.dataset_loader import OffroadSegmentationDataset

# ══════════════════════════════════════════════════════════════════════════════
# 1️⃣ ENVIRONMENT SETUP
# ══════════════════════════════════════════════════════════════════════════════
def setup_environment():
    print("="*60)
    print(" 🛠️  STEP 1: Setting up Environment")
    print("="*60)
    print(f"PyTorch Version: {torch.__version__}")
    print(f"OpenCV Version: {cv2.__version__}")
    print(f"NumPy Version: {np.__version__}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on Device: {device}")
    return device

# ══════════════════════════════════════════════════════════════════════════════
# 2️⃣ LOAD TRAINED MODEL
# ══════════════════════════════════════════════════════════════════════════════
def initialize_model(device, checkpoint_path="checkpoints/best_model.pth"):
    print("\n 🧠 STEP 2: Loading Trained Model")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Model weights not found at {checkpoint_path}")
    
    model, _ = load_model(checkpoint_path=checkpoint_path, num_classes=10)
    model.to(device)
    model.eval()
    print(f"Successfully loaded weights from {checkpoint_path}")
    return model

# ══════════════════════════════════════════════════════════════════════════════
# 3️⃣ LOAD TEST DATASET
# ══════════════════════════════════════════════════════════════════════════════
def get_test_files():
    print("\n 📂 STEP 3: Preparing Test Dataset")
    # Using the detected path from the environment
    test_img_dir = "dataset/Offroad_Segmentation_testImages/Offroad_Segmentation_testImages/Color_Images"
    test_mask_dir = "dataset/Offroad_Segmentation_testImages/Offroad_Segmentation_testImages/Segmentation"
    
    if not os.path.exists(test_img_dir):
        # Fallback to val set if folder name differs
        test_img_dir = "dataset/val/images"
        test_mask_dir = "dataset/val/masks"
        print("💡 Using validation set as test source.")
    
    img_files = sorted([f for f in os.listdir(test_img_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
    print(f"Found {len(img_files)} test images in {test_img_dir}")
    return img_files, test_img_dir, test_mask_dir

# ══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE EXECUTION (Steps 4-9)
# ══════════════════════════════════════════════════════════════════════════════
def run_pipeline():
    device = setup_environment()
    model = initialize_model(device)
    img_files, img_dir, mask_dir = get_test_files()
    
    # Setup Output Directories
    out_preds = "outputs/predictions"
    out_vis = "outputs/visualizations"
    out_metrics = "outputs/metrics"
    out_failures = "outputs/failure_cases"
    
    for d in [out_preds, out_vis, out_metrics, out_failures]:
        os.makedirs(d, exist_ok=True)
    
    metrics_calc = Evaluator(num_classes=10)
    
    print("\n 🚀 RUNNING INFERENCE & EVALUATION")
    results = []
    
    # Process all images
    for filename in tqdm(img_files):
        # Path setup
        img_path = os.path.join(img_dir, filename)
        
        # Test mask naming pattern might differ (0000001.png vs cc...png)
        mask_path = os.path.join(mask_dir, filename.replace(".jpg", ".png"))
        if not os.path.exists(mask_path):
             mask_path = os.path.join(mask_dir, filename)
        
        # 4️⃣ RUN MODEL INFERENCE
        image = np.array(Image.open(img_path).convert("RGB"))
        pred_mask_full, colored_mask, overlay, _ = run_inference(model, image, device)
        
        # 5️⃣ CALCULATE METRICS
        if os.path.exists(mask_path):
            raw_gt_mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
            if raw_gt_mask.ndim == 3:
                raw_gt_mask = raw_gt_mask[:, :, 0]
            
            # Application of actual hackathon mapping rules
            gt_mask = OffroadSegmentationDataset.map_mask_to_classes(raw_gt_mask)
            
            metrics_calc.add_batch(gt_mask, pred_mask_full)
            
            # Compute per-image IoU for failure case identification (valid pixels only)
            valid = (gt_mask != 255)
            if valid.any():
                correct = (pred_mask_full[valid] == gt_mask[valid]).sum()
                union = valid.sum() # Simplified for ranking
                img_iou = correct / union
            else:
                img_iou = 0.0
            
        # 6️⃣ VISUALIZATION (Save first 20 images)
        if img_files.index(filename) < 20:
            # Create a 3-panel comparison
            fig, axes = plt.subplots(1, 3, figsize=(18, 6))
            axes[0].imshow(image)
            axes[0].set_title("Original Image")
            axes[0].axis("off")
            
            axes[1].imshow(colored_mask)
            axes[1].set_title("Predicted Mask")
            axes[1].axis("off")
            
            axes[2].imshow(overlay)
            axes[2].set_title("Overlay Visualization")
            axes[2].axis("off")
            
            plt.tight_layout()
            plt.savefig(os.path.join(out_vis, f"comparison_{filename}"))
            plt.close()

            # 7️⃣ SAVE PREDICTION IMAGES
            cv2.imwrite(os.path.join(out_preds, f"mask_{filename}"), cv2.cvtColor(colored_mask, cv2.COLOR_RGB2BGR))
            cv2.imwrite(os.path.join(out_preds, f"overlay_{filename}"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

        # 9️⃣ IDENTIFY FAILURE CASES (Bottom 10 by IoU)
        results.append({
            "filename": filename,
            "iou": float(img_iou),
        })

    # FINAL METRICS COMPUTATION (Step 5 continued)
    miou = metrics_calc.Mean_Intersection_over_Union()
    class_iou = metrics_calc.Intersection_over_Union_class()
    
    print("\n" + "="*60)
    print(" 📊 FINAL PERFORMANCE METRICS")
    print("="*60)
    print(f"Mean IoU: {miou:.4f}")
    
    # 8️⃣ SAVE EVALUATION REPORT
    report = {
        "mean_iou": float(miou),
        "per_class_iou": {name: float(class_iou[i]) for i, name in enumerate(CLASS_NAMES)},
        "total_test_images": len(img_files)
    }
    
    with open(os.path.join(out_metrics, "iou_scores.json"), "w") as f:
        json.dump(report, f, indent=4)
    print(f"Results saved to {out_metrics}/iou_scores.json")

    # Save failure cases (top 5 worst)
    results.sort(key=lambda x: x['iou'])
    print("\n 🔍 SAVING FAILURE CASES")
    for i, res in enumerate(results[:5]):
        fname = res['filename']
        # Re-run inference to get overlay if not stored
        image = np.array(Image.open(os.path.join(img_dir, fname)).convert("RGB"))
        _, _, overlay, _ = run_inference(model, image, device)
        cv2.imwrite(os.path.join(out_failures, f"failure_{i+1}_{fname}"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        print(f"Saved failure case: {fname} (IoU: {res['iou']:.4f})")

    # 🔟 VERIFY SUBMISSION
    verify_deliverables()

def verify_deliverables():
    print("\n" + "="*60)
    print(" ✅ STEP 10: VERIFYING MISSION DELIVERABLES")
    print("="*60)
    
    paths = [
        "checkpoints/best_model.pth",
        "outputs/metrics/iou_scores.json",
        "outputs/predictions",
        "outputs/visualizations",
        "outputs/graphs/loss_curve.png",
        "outputs/failure_cases"
    ]
    
    all_ok = True
    for p in paths:
        exists = os.path.exists(p)
        status = "🟢 FOUND" if exists else "🔴 MISSING"
        print(f"{status:10s} | {p}")
        if not exists: all_ok = False
        
    if all_ok:
        print("\n🏆 ALL HACKATHON DELIVERABLES ARE READY FOR SUBMISSION!")
    else:
        print("\n⚠️ SOME DELIVERABLES ARE MISSING. CHECK THE LOGS ABOVE.")

if __name__ == "__main__":
    run_pipeline()

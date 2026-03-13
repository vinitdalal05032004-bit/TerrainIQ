# 🏗️ Technical Implementation Plan: Offroad Terrain Vision
**Project Architecture & Engineering Deep Dive**

This document outlines the end-to-end implementation strategy of the **TerrainIQ** (Offroad Terrain Vision) system by Team **Code Warriors**.

---

## 1. System Architecture
The project follows a modular 3-tier architecture designed for scalability and maintainability.

### A. Data Tier (`data/`, `dataset/`)
*   **Dataset Source**: Synthetic desert environment data from Duality AI Falcon platform.
*   **Custom Loader**: `OffroadSegmentationDataset` handles complex pixel mapping (e.g., mapping ID 10000 to class 9) and applies real-time augmentations.
*   **Augmentation Strategy**: Utilizes `Albumentations` for domain-specific noise (Gaussian, Motion Blur) to simulate high-speed rover movement and harsh lighting.

### B. Core Intelligence Tier (`training/`, `models/`, `backend/`)
*   **Backbone**: **ResNet-34** (Pretrained on ImageNet) used as an encoder to extract hierarchical visual features.
*   **Decoder**: **U-Net** architecture with skip-connections to recover high-resolution spatial information lost during downsampling.
*   **Inference Engine**: Optimized forward pass with Tensors moved to GPU (where available) and fallback to CPU for edge compatibility.

### C. Presentation Tier (`frontend/`, `visualization/`)
*   **Mission Control Dashboard**: Built with `Streamlit`, providing a real-time visual assessment tool for judges.
*   **Analytics Plane**: Dynamic generation of Environmental Composition charts and Decision Guidance (Safe/Caution) logic.

---

## 2. Methodology & Training Strategy

### Hybrid Loss Function
Instead of standard Cross-Entropy, we implemented a **Hybrid CE + Dice Loss**:
$$Loss = \alpha(CE) + \beta(Dice)$$
*   **Cross Entropy**: Ensures pixel-level classification accuracy.
*   **Dice Loss**: Directly optimizes for the Intersection-over-Union (IoU), which is the primary metric of the challenge.

### Class Imbalance Mitigation
Off-road scenes are dominated by Sky and Landscape. To ensure the model doesn't ignore hazardous rocks or small bushes, we applied **Inverse-Frequency Class Weighting**:
*   *Weights* $\propto \frac{1}{\text{frequency of class pixels}}$
*   This penalizes the model more heavily for misclassifying small, rare obstacles.

---

## 3. Evaluation & Testing Pipeline

### 10-Step Testing Workflow
We developed an automated evaluation pipeline (`scripts/test_pipeline.py`) that strictly follows the hackathon requirements:
1.  **Environment Sync**: Verification of Torch/CUDA/OpenCV environments.
2.  **Unseen Evaluation**: Batch inference on 1,002 images from the `testImages/` directory.
3.  **IoU Computation**: Calculation of mIoU across all 10 terrain classes.
4.  **Failure Analysis**: Automatic identification of the bottom 5% performing cases to guide future research.

---

## 4. Final Performance Stats
*   **mIoU**: 0.5642 (Validation Set)
*   **Pixel Accuracy**: 88.65%
*   **Inference Speed**: ~0.8s per image (CPU) / ~0.05s (GPU)

---

## 5. Deployment Guide
The system is ready for immediate deployment on autonomous rovers or for judge review:
1.  **Standard Mode**: `python scripts/train.py` for retraining.
2.  **Demo Mode**: `streamlit run frontend/app.py` for the Mission Control dashboard.
3.  **Submission Mode**: `python scripts/test_pipeline.py` for official metric generation.

---

**Team Code Warriors**  
*Engineering the future of unstructured scene understanding.* 🚀🏜️

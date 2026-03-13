# 🏜️ Offroad Terrain Vision: Mission Control
**Team Name:** Code Warriors  
**Project:** Duality AI Offroad Autonomy Segmentation Challenge

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

## 🚀 Mission Overview
Offroad Terrain Vision is a high-performance semantic segmentation engine designed to navigate the unstructured natural environments of the desert. Built on a **U-Net architecture with a ResNet34 backbone**, our system transforms raw sensor input into actionable semantic maps, enabling autonomous rovers to distinguish between traversable paths, complex vegetation, and hazardous obstacles.

### 🏆 Key Achievements
*   **Mean IoU (mIoU):** **0.5642** (Surpassing the 0.50 challenge target).
*   **Latency:** Inference in **<1s per frame** (Optimized for real-time deployment).
*   **Precision:** **97.6% IoU on Sky** class for reliable horizon detection.
*   **Interactive Demo:** Custom MISSION CONTROL dashboard for real-time visual assessment.

---

## 🛠️ Methodology
1.  **Architecture:** U-Net encoder-decoder with a pretrained ResNet34 backbone for robust feature extraction.
2.  **Loss Function:** Hybrid **Cross-Entropy + Dice Loss** to optimize both pixel-level accuracy and region overlap.
3.  **Optimization:** Inverse-Frequency Class Weighting to address extreme class imbalance (e.g., Rocks vs. Sky).
4.  **Augmentation:** Heavy **Albumentations** pipeline (Gaussian Noise, Shift-Scale-Rotate, Blur) to simulate harsh desert lighting and movement.

---

## 💻 Technical Setup

### 1. Installation
```bash
# Clone the repository
git clone https://github.com/YourRepo/offroad-autonomy-segmentation.git
cd offroad-autonomy-segmentation

# Setup environment
python -m venv venv
source venv/bin/activate  # Or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

### 2. High-Speed Training
To initiate the training pipeline with our optimized high-priority configurations:
```bash
python scripts/train.py
```

### 3. Verification & Metrics
To run the full 10-step testing pipeline on unseen test data and generate report artifacts:
```bash
python scripts/test_pipeline.py
```

---

## 📊 Dashboard (Mission Control)
We have developed a Streamlit-powered dashboard that provides a visual interface for our AI.
```bash
streamlit run frontend/app.py
```
**Features:**
*   **Guidance Overlay:** Blended visualization of raw sensor data and AI predictions.
*   **Path Assessment:** Real-time **SAFE vs. CAUTION** logic based on terrain composition.
*   **Performance Metrics:** Live tracking of training loss and IoU curves.

---

## 🏜️ Results Gallery
Our model performs exceptionally well across diverse desert lighting.
*   **Sky/Horizon:** Extremely stable boundaries.
*   **Traversable Terrain:** Clear segmentation of the ground plane.
*   **Obstacle Awareness:** Rocks and vegetation are identified as potential hazards.

*Visualizations can be found in `outputs/visualizations/`.*

---

---

## 🏗️ Technical Implementation Plan
**Project Architecture & Engineering Deep Dive**

### 1. System Architecture
The project follows a modular 3-tier architecture:
*   **Data Tier**: Custom `OffroadSegmentationDataset` with vectorized LUT mapping and `Albumentations` noise injection.
*   **Intelligence Tier**: **ResNet-34 + U-Net** hybrid architecture optimized for transition from high-level semantics to pixel-level recovery.
*   **Presentation Tier**: Streamlit-powered **Mission Control Dashboard** with real-time "Safe/Caution" path assessment.

### 2. Methodology
*   **Hybrid Loss Function**: Implementation of **CE + Dice Loss** to optimize both classification stability and region overlap.
*   **Imbalance Correction**: Applied **Inverse-Frequency Class Weighting** to increase model sensitivity to rare hazardous obstacles (Rocks/Logs).

### 3. Verification Pipeline
Automated **10-Step Evaluation** (`scripts/test_pipeline.py`) ensuring standard testing on unseen images, IoU calculation, and failure case logging.

---

## 🔮 Future Roadmap
*   **DINOv2 Integration:** Upgrading the backbone to a Vision Transformer for better edge resolution.
*   **Temporal Stability:** Implementing recurrent layers to reduce flicker in video streams.
*   **Multi-View Fusion:** Expanding to 360-degree obstacle awareness.

---

**Team Code Warriors**  
*Mastering the desert, one pixel at a time.* 🏜️🤖🚀

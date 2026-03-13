"""
Streamlit Frontend — AI-Powered Off-Road Terrain Segmentation Demo
Run with: streamlit run frontend/app.py
"""
import os
import sys
import json
import numpy as np
import cv2
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.model_loader import load_model
from backend.inference import (
    run_inference, CLASS_NAMES, COLOR_PALETTE, decode_mask_to_rgb
)

# ══════════════════════════════════════════════════════════════════════════════
# Page Configuration
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="AI-Powered Off-Road Segmentation",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# Custom CSS for Autonomous Vehicle Theme
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700&family=Inter:wght@400;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .main-header {
        text-align: center;
        padding: 2rem 0;
        background: linear-gradient(180deg, rgba(20,20,35,1) 0%, rgba(30,30,50,1) 100%);
        border-bottom: 2px solid #e94560;
        border-radius: 0 0 15px 15px;
        margin-bottom: 2rem;
        box-shadow: 0 4px 20px rgba(0,0,0,0.5);
    }
    
    .hero-title {
        font-family: 'Orbitron', sans-serif;
        color: #e94560;
        font-size: 2.8rem;
        font-weight: 700;
        letter-spacing: 2px;
        margin-bottom: 0.2rem;
        text-transform: uppercase;
    }
    
    .hero-subtitle {
        color: #00d4ff;
        font-size: 1.2rem;
        font-weight: 400;
        letter-spacing: 1px;
    }
    
    .section-card {
        background: #161b22;
        border-radius: 12px;
        padding: 1.5rem;
        border: 1px solid #30363d;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin-bottom: 1.5rem;
    }
    
    .metric-value {
        font-family: 'Orbitron', sans-serif;
        color: #00d4ff;
        font-size: 2.2rem;
        font-weight: 700;
    }
    
    .metric-label {
        font-size: 0.9rem;
        color: #8b949e;
        text-transform: uppercase;
    }
    
    .story-section {
        background: rgba(233, 69, 96, 0.1);
        border-left: 5px solid #e94560;
        padding: 1rem 1.5rem;
        border-radius: 4px;
        margin-bottom: 2rem;
    }
    
    .legend-grid {
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 10px;
    }
    
    .legend-item {
        display: flex;
        align-items: center;
        font-size: 0.9rem;
        color: #c9d1d9;
    }
    
    .legend-color {
        width: 14px;
        height: 14px;
        border-radius: 2px;
        margin-right: 8px;
    }
    
    .stButton > button {
        background: #e94560;
        color: white;
        border-radius: 8px;
        padding: 0.6rem 2rem;
        font-weight: bold;
        transition: all 0.3s ease;
        border: none;
        width: 100%;
    }
    
    .stButton > button:hover {
        background: #ff5e78;
        box-shadow: 0 0 15px rgba(233, 69, 96, 0.6);
    }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# Helper Functions
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_resource
def get_cached_model():
    checkpoint_path = "checkpoints/best_model.pth"
    # Wait for file to exist if training just started
    if not os.path.exists(checkpoint_path):
        return None, None
    return load_model(checkpoint_path=checkpoint_path, num_classes=10)

def load_training_stats():
    """Load stats from training log file if it exists."""
    log_path = "outputs/training_history.json"
    if os.path.exists(log_path):
        with open(log_path, "r") as f:
            return json.load(f)
    return None

# ══════════════════════════════════════════════════════════════════════════════
# Header Section
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="main-header">
    <div class="hero-title">AI-Powered Off-Road Terrain Segmentation</div>
    <div class="hero-subtitle">Understanding desert environments for autonomous navigation</div>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="story-section">
    <strong>Project Overview:</strong> This system uses deep learning (U-Net with ResNet34) to analyze desert environments and identify terrain elements. 
    This capability is critical for autonomous off-road vehicles navigating complex environments, allowing them to distinguish between traversable 
    ground, obstacles like rocks and logs, and different types of vegetation.
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# Sidebar
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.image("https://img.icons8.com/isometric/512/jeep.png", width=100)
    st.markdown("## 🧭 Mission Control")
    
    # Class Legend
    st.markdown("### 🎨 Terrain Classes")
    st.markdown('<div class="legend-grid">', unsafe_allow_html=True)
    for i, name in enumerate(CLASS_NAMES):
        r, g, b = COLOR_PALETTE[i]
        color_box = f'<div class="legend-color" style="background: rgb({r},{g},{b});"></div>'
        st.markdown(f'<div class="legend-item">{color_box} {name}</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Training Stats
    stats = load_training_stats()
    if stats:
        st.markdown("### 📈 Live Training Stats")
        col1, col2 = st.columns(2)
        col1.metric("Best IoU", f"{stats['best_iou']:.4f}")
        col2.metric("Epochs", stats['total_epochs'])
        
        st.markdown("---")
    
    # Model Config
    st.markdown("### 🛠️ Configuration")
    st.info("**Backbone**: ResNet34\n\n**Framework**: PyTorch\n\n**Loss**: CE + Dice")

# ══════════════════════════════════════════════════════════════════════════════
# Main Demo Section
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("### 📡 Sensor Data Input")
uploaded_file = st.file_uploader("Upload Terrain Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Load and display user image
    image = Image.open(uploaded_file).convert("RGB")
    image_np = np.array(image)
    
    st.image(image, caption="Current Sensor Frame", use_container_width=True)
    
    if st.button("🧠 PROCESS SCENE"):
        model, device = get_cached_model()
        
        if model is None:
            st.error("⚠️ Model checkpoint not found! Please ensure training has completed at least one epoch.")
        else:
            with st.spinner("Analyzing environment..."):
                pred_mask, colored_mask, overlay, class_pcts = run_inference(
                    model, image_np, device
                )
            
            # Results Panels
            st.success("✅ Analysis Complete")
            res_col1, res_col2, res_col3 = st.columns(3)
            
            with res_col1:
                st.markdown("##### 📷 Sensor Input")
                st.image(image_np, use_container_width=True)
            
            with res_col2:
                st.markdown("##### 🏷️ Semantic Map")
                st.image(colored_mask, use_container_width=True)
                
            with res_col3:
                st.markdown("##### 🛡️ Guidance Overlay")
                st.image(overlay, use_container_width=True)
            
            # Distribution Chart
            st.markdown("### 📊 Terrain Analysis")
            chart_col1, chart_col2 = st.columns([2, 1])
            
            with chart_col1:
                fig, ax = plt.subplots(figsize=(10, 5))
                # Filter out classes with 0%
                labels = [name for name in CLASS_NAMES if class_pcts[name] > 0]
                values = [class_pcts[name] for name in labels]
                colors = [COLOR_PALETTE[CLASS_NAMES.index(l)]/255.0 for l in labels]
                
                ax.bar(labels, values, color=colors)
                ax.set_ylabel("Pixel Coverage (%)")
                ax.set_title("Environmental Composition")
                plt.xticks(rotation=45)
                st.pyplot(fig)
            
            with chart_col2:
                # Top Detected Class
                dominant = max(class_pcts, key=class_pcts.get)
                st.markdown(f"""
                <div class="section-card">
                    <p class="metric-label">Dominant Terrain</p>
                    <p class="metric-value">{dominant}</p>
                    <p>{class_pcts[dominant]:.1f}% Coverage</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Navigation Safety
                safety = "SAFE" if class_pcts["Landscape"] + class_pcts["Dry Grass"] > 50 else "CAUTION"
                color = "#00ff00" if safety == "SAFE" else "#ffcc00"
                st.markdown(f"""
                <div class="section-card">
                    <p class="metric-label">Path Assessment</p>
                    <p class="metric-value" style="color: {color};">{safety}</p>
                    <p>Based on ground confidence</p>
                </div>
                """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# Performance Analytics
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("### 📉 Performance Analytics")

metrics_col1, metrics_col2 = st.columns(2)

# Load dynamic graphs if they exist
loss_path = "outputs/graphs/loss_curve.png"
iou_path = "outputs/graphs/iou_curve.png"

if os.path.exists(loss_path) and os.path.exists(iou_path):
    with metrics_col1:
        st.image(loss_path, caption="Convergence Analysis (Loss)", use_container_width=True)
    with metrics_col2:
        st.image(iou_path, caption="Accuracy Evolution (Mean IoU)", use_container_width=True)
else:
    st.info("📉 Training graphs will appear here once the first phase completes.")

# ══════════════════════════════════════════════════════════════════════════════
# Failure Cases
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("### 🔍 Edge Case Analysis")
failure_case_dir = "outputs/failure_cases"

if os.path.exists(failure_case_dir):
    f_files = [f for f in os.listdir(failure_case_dir) if f.endswith(".png")]
    if f_files:
        f_cols = st.columns(3)
        for i, f in enumerate(f_files[:3]):
            with f_cols[i]:
                st.image(os.path.join(failure_case_dir, f), caption=f"Case {i+1}", use_container_width=True)
    else:
        st.write("Generating edge cases...")
else:
    st.info("Analysis of low-confidence scenarios will be displayed here.")

st.markdown("""
<div style="text-align: center; color: #8b949e; padding-top: 3rem; font-size: 0.8rem;">
    Off-Road Segmentation Presentation Deck | Team Duality AI
</div>
""", unsafe_allow_html=True)

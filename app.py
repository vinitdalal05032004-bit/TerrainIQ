import io
import base64
import yaml
import torch
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
import uvicorn

from models.deeplabv3_model import DeepLabV3ResNet50
from data.augmentations import get_validation_augmentation
from visualization.visualize_predictions import decode_segmap

app = FastAPI(title="Offroad Segmentation API")

# Mount the static frontend directory
app.mount("/static", StaticFiles(directory="frontend"), name="static")

# Variables for config and model
config = None
device = None
model = None

@app.on_event("startup")
def load_model():
    global config, device, model
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    device = torch.device(config.get("device", "cuda") if torch.cuda.is_available() else "cpu")
    print(f"Loading Model on {device}...")
    
    model = DeepLabV3ResNet50(num_classes=config["num_classes"], pretrained=False)
    
    # Try to load best_model.pth if it exists, else load randomly initialized weights (for demo purposes)
    try:
        model.load_state_dict(torch.load("outputs/best_model.pth", map_location=device))
        print("Loaded trained model parameters.")
    except FileNotFoundError:
        print("Warning: outputs/best_model.pth not found. Using randomly initialized weights for the demo.")
        
    model.to(device)
    model.eval()

@app.get("/", response_class=HTMLResponse)
async def index():
    with open("frontend/index.html", "r") as f:
        return HTMLResponse(content=f.read(), status_code=200)

@app.post("/segment")
async def segment_image(file: UploadFile = File(...)):
    """
    Receives an uploaded image, runs the segmentation model, 
    and returns base64 encoded strings of the original and predicted images.
    """
    # Read the image file
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if image is None:
        return {"error": "Invalid image file."}
        
    # Convert from BGR (OpenCV) to RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Apply augmentations (Resize and Normalize)
    transform = get_validation_augmentation(image_size=config["image_size"])
    augmented = transform(image=image_rgb)
    input_tensor = augmented["image"].unsqueeze(0).to(device)
    
    # Run Inference
    with torch.no_grad():
        output = model(input_tensor)['out']
        pred_mask = torch.argmax(output, dim=1).squeeze(0).cpu().numpy()
        
    # Generate colored segmentation map
    color_pred = decode_segmap(pred_mask)
    
    # Optional: Resize prediction map back to original image size
    color_pred = cv2.resize(color_pred, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    
    # Convert colored mask back to BGR for encoding
    color_pred_bgr = cv2.cvtColor(color_pred, cv2.COLOR_RGB2BGR)

    # Encode images to base64
    def encode_base64_img(img_array):
        _, buffer = cv2.imencode('.jpg', img_array)
        encoded_image = base64.b64encode(buffer).decode('utf-8')
        return f"data:image/jpeg;base64,{encoded_image}"

    orig_encoded = encode_base64_img(image) # Returns original unmodified
    pred_encoded = encode_base64_img(color_pred_bgr)
    
    return {
        "original_image": orig_encoded,
        "segmented_image": pred_encoded
    }

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)

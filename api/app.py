"""
FastAPI application for U‑Net image segmentation inference.
Run with: uvicorn api.app:app --host 0.0.0.0 --port 8000
"""

import base64
import io
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse

#src
from src.model.unet_model import UNetCustom
from src.inference import preprocess_image, predict
from src.exceptions import ProjectException
from src.utils.logger import get_logger
from api.schemas import PredictionResponse, HealthResponse

logger = get_logger("api")

MODEL = None
DEVICE = torch.device("cpu")
IMAGE_SIZE = (256,256)
THRESHOLD = 0.5
CHECKPOINT_PATH = Path(f"test_models/{UNetCustom.__name__}_best_model.pt")

#load model
def load_model(checkpoint_path: str):
    """
    Load the U‑Net model from a checkpoint and return it in eval mode.
    """
    if not checkpoint_path.exists():
        raise ProjectException(f"checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)
    model_config = checkpoint.get("config",{}).get("model", {})
    n_channels = model_config.get("n_channels", 3)
    n_classes = model_config.get("n_classes", 1)
    base_filters = model_config.get("base_filters", 64)
    image_size = tuple(checkpoint.get("config",{}).get("training",{}).get("image_size", IMAGE_SIZE))

    model = UNetCustom(n_channels=n_channels, n_classes=n_classes, base_filters=base_filters)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    logger.info(f"model loaded from {checkpoint_path}")
    return model, image_size

def array_to_base64(array: np.ndarray)->str:
    """
    Convert a 2D uint8 array (mask) to a base64-encoded PNG.
    """
    img = Image.fromarray(array)
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")

def overlay_and_encode(original:Image.Image, mask:np.ndarray, alpha:float=0.4)->str:
    """
    Overlay the mask (red) onto the original image and return as base64 PNG.
    """
    original_np = np.array(original)/255.0

    #create red overlay. you can change the color if you want
    overlay = np.zeros_like(original_np)
    overlay[:,:,0]=mask #red channel
    blended = original_np * (1 - alpha * mask[...,None]) + overlay * alpha * mask[..., None]
    blended = np.clip(blended * 255, 0, 255).astype(np.uint8)
    return array_to_base64(blended)

#intialize the api
app = FastAPI(
    title="U-Net Image Segmentation API",
    description="Segments cars from the background using a U-NET trained on Carvana",
    version="1.0.0"
)

#anytime westart the app we need to load the model
#The model is loaded once at startup and reused for all requests, keeping latency low.
@app.on_event("startup")
async def startup_event():
    global MODEL, IMAGE_SIZE
    try:
        MODEL,IMAGE_SIZE = load_model(CHECKPOINT_PATH)
        logger.info("model loaded successfully at startup")
    except Exception as e:
        logger.error("failed to load model: {e}")
        MODEL=None

#endpoints to access model and perform infernce
@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(model_loaded=MODEL is not None)

@app.post("/predict", response_model=PredictionResponse)
async def predict_endpoint(file: UploadFile = File(..., description="Image file (jpg/png) for segmentation")):
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    try:
        #read and preprocess

        #1. Read
        contents = await file.read()
        #2. preprocess

        original = Image.open(io.BytesIO(contents)).convert("RGB")
        image_tensor ,_ = preprocess_image(io.BytesIO(contents), IMAGE_SIZE)

        #3.predict
        mask_bin, prob = predict(model=MODEL,image_tensor=image_tensor,device=DEVICE,threshold=THRESHOLD)

        #encode results
        mask_list = mask_bin.tolist()
        mask_base64 = array_to_base64(mask_bin * 255)
        overlay_b64 = overlay_and_encode(original=original.resize(IMAGE_SIZE, Image.BILINEAR), mask=mask_bin)
        return PredictionResponse(
            mask=mask_list,
            mask_base64 = mask_base64,
            overlay_base64 = overlay_b64,
            iou_estimate=0.0
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
        
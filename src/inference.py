"""
Inference module.
Loads a trained U‑Net model and performs prediction on a single image.
Returns the binary mask, probability map, and optionally an overlay.
"""

from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
import torch.nn as nn

from src.model.unet_model import UNetCustom
from src.exceptions import ProjectException
from src.utils.logger import get_logger
from src.utils.utils import load_config

logger = get_logger("inference-module")

#load the model from checkpoint
def load_model_from_checkpoint(checkpoint_path:str,device:torch.device=None)->tuple:
    """
    Load model from checkpoint. Returns (model, config, image_size, device).
    """
    if device is None:
        device = torch.device("cpu")
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise ProjectException(f"checkpoint not found at path: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

    model_config = checkpoint.get("config",{}).get("model",{})

    n_channels = model_config.get("n_channels",3)#
    n_classes = model_config.get("n_classes",1)
    base_filters = model_config.get("base_filters",64)

    image_size = tuple(checkpoint.get("config",{}).get("training",{}).get("image_size",[256,256]))

    model = UNetCustom(n_channels=n_channels, n_classes=n_classes, base_filters=base_filters)

    model.load_state_dict(checkpoint["model_state_dict"])

    model.eval()
    logger.info(f"model loaded from: {checkpoint_path}")

    return model, checkpoint.get("config",{}), image_size, device

def preprocess_image(image_path:str, image_size:tuple=(256,256))->torch.Tensor:
    """
    Load and preprocess a single image for inference.
    Returns a tensor of shape (1, 3, H, W).
    """
    image = Image.open(image_path).convert("RGB")
    original_size = image.size

    transform = transforms.Compose([
        transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])
    ])

    image_tensor = transform(image) #of the shape (3,H,W)
    image_tensor = image_tensor.unsqueeze(dim=0) #(1,3,H,W)
    return image_tensor, original_size

def predict(model:nn.Module, image_tensor:torch.Tensor, device: torch.device, threshold:float=0.5):
    """
    Run inference on a preprocessed image.
    Returns:
        pred_mask_bin: binary mask as numpy array (H, W)
        pred_prob:     probability map as numpy array (H, W)
    """
    with torch.no_grad():
        logits = model(image_tensor) #this gives (1,1,H,W)
        prob = torch.sigmoid(logits).squeeze().cpu().numpy() #yhis gives (H,W)
        mask_bin = (prob > threshold).astype(np.uint8)
    return mask_bin, prob

def run_inference(image_path:str, checkpoint_path:str, threshold:float=0.5, output_dir: str=None):
    """
    End-to-end inference on a single image. Optionally saves the mask and overlay.
    Returns mask, probability map.
    """
    device = torch.device("cpu")
    model, config, image_size, device = load_model_from_checkpoint(checkpoint_path=checkpoint_path,
                                                                   device=device)
    image_tensor, original_size = preprocess_image(image_path=image_path, image_size=image_size)

    mask_bin, prob = predict(model, image_tensor, device, threshold)

    logger.info(f"prediction completed for {image_path}. Mask shape: {mask_bin.shape}")

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)

        #save binary mask
        mask_img = Image.fromarray(mask_bin*255)
        mask_img.save(output_dir/"mask.png")
        logger.info(f"mask saved to {output_dir/'mask.png'}")

        #save overlay if original image available
        original_image = Image.open(image_path).convert("RGB").resize(image_size,Image.BILINEAR)
        original_np = np.array(original_image)/255.0
        mask_color = np.zeros_like(original_np)
        mask_color[:,:,0] = mask_bin #red channel
        overlay_np = 0.6 * original_np + 0.4* mask_color #this controls the overlay's deepness
        overlay_np = np.clip(overlay_np * 255, 0, 255).astype(np.uint8)
        overlay_img = Image.fromarray(overlay_np)
        overlay_img.save(output_dir/"overlay.png")
        logger.info(f"overlay saved to {output_dir/'overlay.png'}")
    return mask_bin, prob

if __name__ == "__main__":
    # Quick test if executed directly
    import sys
    from src.model.unet_model import UNetCustom
    image = sys.argv[1] if len(sys.argv) > 1 else "data/raw/train_images/0cdf5b5d0ce1_01.jpg" #pick one image
    checkpoint = f"test_models/{UNetCustom.__name__}_best_model.pt"
    mask, prob = run_inference(image, checkpoint, output_dir="outputs")
    print(f"Inference done. Mask shape: {mask.shape}")
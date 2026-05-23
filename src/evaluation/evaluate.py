"""
Evaluation module.
Loads a trained U‑Net model, runs metrics on the validation set, and generates
overlay visualisations that are saved to 'artefacts/evaluation_images/'.
"""

import json
import os
from datetime import datetime
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data.dataset import create_dataset, create_dataloader
from src.loss.losses import get_loss
from src.metrics.metrics import get_metrics
from src.model.unet_model import UNetCustom
from src.exceptions import ProjectException
from src.utils.logger import get_logger
from src.utils.utils import load_config

logger = get_logger(__name__)

#forcing a non-interactive backend if running in cli without display
#this will prevent the plt.show() from blocking

if "DISPLAY" not in os.environ and os.name != "nt":
    matplotlib.use(backend="Agg")

# backend : str
# The backend to switch to. This can either be one of the standard backend names, which are case-insensitive:

# interactive backends: GTK3Agg, GTK3Cairo, GTK4Agg, GTK4Cairo, MacOSX, nbAgg, notebook, QtAgg, QtCairo, TkAgg, TkCairo, WebAgg, WX, WXAgg, WXCairo, Qt5Agg, Qt5Cairo

# non-interactive backends: agg, cairo, pdf, pgf, ps, svg, template

#load the checkpoint model
def load_checkpoint(checkpoint_path: str, device: torch.device)->tuple:
    """
    Load a saved model checkpoint and return (model, checkpoint_data).
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise ProjectException(f"checkpoint not found: {checkpoint_path.resolve()}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

    #extract model config
    model_config = checkpoint.get("config",{}).get("model",{}) #get the model configs like the n_classes, base_filters, etc
    n_channels = model_config.get("n_channels",3)#
    n_classes = model_config.get("n_classes",1)
    base_filters = model_config.get("base_filters",64)

    model = UNetCustom(n_channels=n_channels, n_classes=n_classes, base_filters=base_filters).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    logger.info(f"model loaded from: {checkpoint_path}")
    return model,checkpoint

def overlay_mask(image_np:np.ndarray, mask_np:np.ndarray, color=(1.0,0.0,0.0), alpha=0.4)->np.ndarray:
    """
    Overlay a binary mask onto an RGB image.
    """
    overlay = np.zeros_like(image_np)
    for c in range(3):
        overlay[:,:,c] = mask_np * color[c]
    result = image_np * (1 - alpha * mask_np[...,None]) + overlay * alpha * mask_np[...,None]
    return np.clip(result, 0,1)

def tensor_to_img(tensor:torch.Tensor)->np.ndarray:
    """
    Convert a normalised tensor (C,H,W) back to displayable (H,W,3) numpy array.
    """
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = tensor.cpu().numpy().transpose(1,2,0) #(H,W,C)
    img = std * img + mean
    return np.clip(img,0,1)

def run_evaluation(config_path: str = "config/configs.yaml", 
                   checkpoint_path:str=f"models/{UNetCustom.__name__}_best_model.pt"):
    """
    Main evaluation routine.
    """
    config = load_config(config_path)
    device = torch.device('cpu')

    #load model
    model,checkpoint = load_checkpoint(checkpoint_path=checkpoint_path, device=device)
    #eval mode
    model.eval()

    #data
    train_dataset, val_dataset = create_dataset(config)
    _, val_loader = create_dataloader(config, train_dataset, val_dataset)

    #loss
    criterion = get_loss(config)
    metric_fns = get_metrics(config)

    #aggregate validation metrics
    total_loss = 0.0
    total_metrics = {name: 0.0 for name in metric_fns}
    num_batches = len(val_loader)

    #save some predictions for overlay visualization
    vis_images, vis_masks , vis_preds = [],[],[]
    max_vis = 20

    with torch.no_grad():
        for images, masks in val_loader:
            images, masks = images.to(device),masks.to(device)
            preds = model(images)
            loss = criterion(preds,masks)
            total_loss += loss.item()

            for name, fn in metric_fns.items():
                total_metrics[name] += fn(preds, masks)
            
            if len(vis_images) < max_vis:
                vis_images.append(images.cpu())
                vis_masks.append(images.cpu())
                vis_preds.append(preds.cpu())
    avg_loss = total_loss / num_batches
    avg_metrics = {k:v/num_batches for k,v in total_metrics.items()}

    #console outptu
    logger.info(f"validation loss: {avg_loss:.3f}")
    for k,v in avg_metrics.items():
        logger.info(f"validation {k}: {v:.3f}")

    print(f"\n{'='*40}")
    print("--EVALUATION RESULTS--")
    print(f"\n{'='*40}")
    print(f"Loss: {avg_loss:.3f}")
    for k,v in avg_metrics.items():
        print(f"{k}:{v:.3f}")

    #visualizaion
    if vis_images:
        images_cat = torch.cat(vis_images,dim=0)
        masks_cat = torch.cat(vis_images, dim=0)
        preds_cat = torch.cat(vis_preds, dim=0)

        n_show = min(4, images_cat.shape[0])
        indices = np.random.choice(images_cat[0], size=n_show, replace=False)

        fig,axes = plt.subplots(nrows=n_show, ncols=3, figsize=(12,3.5 * n_show))
        if n_show == 1:
            axes = np.expand_dims(axes, 0)

        for row, idx in enumerate(indices):
            img_np = tensor_to_img(images_cat[idx])
            true_mask = (masks_cat[idx].squeeze().numpy()>0.5).astype(np.float32)
            pred_bin = (torch.sigmoid(preds_cat[idx]).squeeze().numpy()>0.5).astype(np.float32)

            iou_sample = metric_fns["iou"](
                preds_cat[idx:idx+1].to(device),
                masks_cat[idx:idx+1].to(device)
            )
            overlay_true = overlay_mask(img_np, true_mask, color=(0.0,1.0,0.0), alpha=0.5)
            overlay_pred = overlay_mask(img_np, pred_bin, color=(1.0,0.0,0.0), alpha=0.5)

            axes[row, 0].imshow(img_np)
            axes[row,0].set_title("image")
            axes[row,0].axis("off")

            axes[row, 1].imshow(overlay_true)
            axes[row,1].set_title("ground_truth(green)")
            axes[row,1].axis("off")

            axes[row, 2].imshow(overlay_pred)
            axes[row,2].set_title(f"prediction (red) IoU={iou_sample:.3f}")
            axes[row,2].axis("off")
        plt.tight_layout()

        #saving the figure
        save_dir = Path("src/evaluation/artefacts/evaluation_images")
        save_dir.mkdir(exist_ok=True, parents=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = save_dir / f"eval_{timestamp}.png"
        fig.savefig(save_path, dpi=150,bbox_inches="tight")
        logger.info(f"Evaluation plot saved to {save_path}")

        #this code block tries to display the grid
        try:
            plt.show(block=False)
        except Exception as e:
            pass

        #write the metrics to a json
        metrics_file = save_dir / f"metrics_{timestamp}.json"
        eval_results = {
            "val_loss": avg_loss,
            "val_metrics": avg_metrics
        }
        with open(metrics_file, "w") as f:
            json.dump(eval_results, f, indent=2)
        logger.info(f"metrics saved to {metrics_file}")

if __name__ == "__main__":
    import sys
    from src.model.unet_model import UNetCustom
    #model = UNetCustom()
    config_arg = sys.argv[1] if len(sys.argv) > 1 else "config/configs.yaml"
    checkpoint_arg = sys.argv[2] if len(sys.argv) > 2 else f"test_models/{UNetCustom.__name__}_best_model.pt"
    run_evaluation(config_arg, checkpoint_arg)
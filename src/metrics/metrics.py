"""
Evaluation metrics for binary image segmentation.
Includes IoU (Jaccard), Dice coefficient, and pixel‑wise accuracy.
"""
import torch

from src.utils.logger import get_logger

logger = get_logger(__name__)

def iou_score(pred_logits:torch.Tensor, target:torch.Tensor, threshold:float=0.5, smooth:float=1e-6)->float:
    """
    Compute Intersection over Union (Jaccard index) for binary segmentation.

    Args:
        pred_logits: raw logits (B, 1, H, W)
        target:      ground truth mask (B, 1, H, W), values in {0,1}
        threshold:   probability threshold to binarize predictions
        smooth:      small constant to avoid division by zero

    Returns:
        average IoU over the batch (Python float)
    """
    pred_prob = torch.sigmoid(pred_logits)
    pred_bin = (pred_prob > threshold).float()
    pred_flat = pred_bin.view(pred_bin.size(0),-1)
    target_flat = target.view(target.size(0),-1)

    intersection = (pred_flat * target_flat).sum(dim=1)
    union = pred_flat.sum(dim=1) + target_flat.sum(dim=1) - intersection
    iou = (intersection + smooth) / (union + smooth)
    return iou.mean().item()

def dice_coefficient(pred_logits: torch.Tensor, target: torch.Tensor, threshold:float=0.5, smooth:float=1e-6)->float:
    """
    Compute Dice coefficient for binary segmentation.

    Returns:
        average Dice over the batch (Python float)
    """
    pred_prob = torch.sigmoid(pred_logits)
    pred_bin = (pred_prob > threshold).float()
    pred_flat = pred_bin.view(pred_bin.size(0), -1)
    target_flat = target.view(target.size(0), -1)

    intersection = (pred_flat * target_flat).sum(dim=1)
    dice = (2. * intersection + smooth) / (pred_flat.sum(dim=1) + target_flat.sum(dim=1) + smooth)
    return dice.mean().item()

def pixel_accuracy(pred_logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5)->float:
    """
    Compute pixel‑wise accuracy for binary segmentation.

    Returns:
        average accuracy over the batch (Python float)
    """
    pred_prob = torch.sigmoid(pred_logits)
    pred_bin = (pred_prob > threshold).float()
    correct = (pred_bin == target).float().mean(dim=[1,2,3])
    return correct.mean().item()

def get_metrics(config:dict=None):
    """
    Return a dictionary of metric functions based on configuration.
    By default, returns IoU, Dice, and pixel accuracy.
    """
    return {
        "iou": iou_score,
        "dice": dice_coefficient,
        "pixel_accuracy": pixel_accuracy
    }

#always test to see if it returns the right things
if __name__ == "__main__":
    pred = torch.randn(2, 1, 256, 256)
    target = torch.randint(0, 2, (2, 1, 256, 256)).float()
    print(f"IoU: {iou_score(pred, target):.4f}")
    print(f"Dice: {dice_coefficient(pred, target):.4f}")
    print(f"Pixel Accuracy: {pixel_accuracy(pred, target):.4f}")
"""
Custom loss functions for binary image segmentation.
Includes Dice loss, combined BCE + Dice loss, and a Focal loss option.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.logger import get_logger

logger = get_logger(__name__)


#there special types of loss calculations for image seg tasks
#1. is the dice_loss

def dice_loss(pred_logits:torch.Tensor, target:torch.Tensor, smooth:float=1e-6)->torch.Tensor:
    """
    Dice loss for binary segmentation.
    Dice = 2 * |X ∩ Y| / (|X| + |Y|). Loss = 1 - Dice.

    Args:
        pred_logits: raw logits (B, 1, H, W)
        target:      ground truth mask (B, 1, H, W), values in {0,1}
        smooth:      small constant to avoid division by zero

    Returns:
        scalar tensor of the mean Dice loss over the batch
    """
    pred = torch.sigmoid(pred_logits)
    pred_flat = pred.view(pred.size(0),-1)
    target_flat = target.view(target.size(0),-1)
    intersection = (pred_flat * target_flat).sum(dim=1)
    union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)
    dice = (2. * intersection + smooth) / (union + smooth)
    return (1. - dice).mean()

#2. bce_dice_loss
def bce_dice_loss(
        pred_logits:torch.Tensor,
        target: torch.Tensor,
        bce_weight: float=0.5,
        dice_weight: float=0.5
)->torch.Tensor:
    """
    Combined Binary Cross‑Entropy and Dice loss.

    Args:
        pred_logits: raw logits (B, 1, H, W)
        target:      ground truth mask (B, 1, H, W)
        bce_weight:  weight for BCE term
        dice_weight: weight for Dice term

    Returns:
        scalar combined loss
    """
    bce = nn.BCEWithLogitsLoss()(pred_logits,target)
    dice = dice_loss(pred_logits, target)
    return bce_weight * bce + dice_weight * dice


class FocalLoss(nn.Module):
    """
    Focal loss for binary segmentation to handle class imbalance.
    FL = -α * (1 - p_t)^γ * log(p_t)
    """

    def __init__(self, alpha:float=0.25, gamma:float=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    def forward(self, pred_logits:torch.Tensor, target:torch.Tensor)->torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(pred_logits, target, reduction="none")
        pt = torch.exp(-bce)
        focal_weight = self.alpha * (1-pt) ** self.gamma #just like the mathematical expresion above
        return (focal_weight * bce).mean()
    

#this function gets the loss to use at a point during training based on config
def get_loss(config:dict):
    """
    Return the loss function (callable) based on the configuration.
    Expected keys:
        config["training"]["loss"]["type"]  -> "bce_dice" or "focal"
        other optional parameters (bce_weight, dice_weight, alpha, gamma)
    """
    loss_config = config["training"]["loss"]
    loss_type = loss_config.get("type", "bce_dice")

    if loss_type == "bce_dice":
        bce_w = loss_config.get("bce_weight",0.5)
        dice_w = loss_config.get("dice_weight",0.5)
        #return a partial func so it can be called like loss(logits, targets)
        def loss_fn(pred, target):
            return bce_dice_loss(pred, target, bce_w, dice_w)
        logger.info(f"using loss: BCE (w={bce_w}) + Dice (w={dice_w})")
        return loss_fn
    elif loss_type == "focal":
        alpha = loss_config.get("alpha",0.25)
        gamma = loss_config.get("gamma",2.0)
        f1 = FocalLoss(alpha=alpha, gamma=gamma)
        logger.info(f"using focalloss (alpha={alpha}) and (gamma={gamma})")
        return f1
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")
    
if __name__ == "__main__":
    pred = torch.randn(2,1,256,256)
    target = torch.randint(0,2,(2,1,256,256)).float()
    loss_fn = get_loss({"training":{"loss":{"type":"bce_dice"}}})
    print(f"BCE + Diceloss: {loss_fn(pred, target).item():.3f}")
    loss_fn2 = get_loss({"training": {"loss":{"type": "focal"}}})
    print(f"focal loss: {loss_fn2(pred,target).item():.3f}")

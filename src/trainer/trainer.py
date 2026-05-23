"""
Training and validation loop.
Encapsulates the entire training process, experiment tracking (MLflow, TensorBoard),
model checkpointing, and early stopping. Uses configuration to control behaviour.
"""

import sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import mlflow
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import (Dataset, DataLoader)
from torch.optim import Optimizer

from src.exceptions import ProjectException
from src.utils.logger import get_logger
from src.utils.utils import load_config

logger = get_logger(__name__)

##trainer class to hanlde the model training and evaluation

class Trainer:
    """
    Handles training, validation, experiment tracking, and checkpointing for U‑Net.
    """
    def __init__(self, 
                 model:nn.Module,
                 train_loader:DataLoader, 
                 val_loader:DataLoader,
                 criterion, 
                 optimizer:Optimizer,
                 scheduler, 
                 metrics:dict, 
                 config:dict, 
                 device: torch.device=torch.device("cpu"),):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optim = optimizer
        self.scheduler = scheduler
        self.metrics = metrics
        self.config = config
        self.device = device

        #set training configs-> this will be from the configs.yaml file
        self.epochs = config["training"]["epochs"]
        self.model_save_dir = Path(config.get("model_save_dir", "trained_models"))
        #make it a directory
        self.model_save_dir.mkdir(exist_ok=True, parents=True)

        #initialize the tracking
        self.mlflow_enabled = config.get("tracking",{}).get("mlflow",{}).get("enabled", False)
        self.tb_enabled = config.get("tracking",{}).get("tensorboard",{}).get("enabled", False)

        #tensorboard writer 
        self.writer = None
        if self.tb_enabled:
            log_dir = config["tracking"]["tensorboard"].get("log_dir","tensorboard/logs")
            self.writer = SummaryWriter(log_dir=log_dir)
            logger.info(f"Tensorboard logging to {log_dir}")
        
        #early stopping
        self.early_stopping_patience = config["training"].get("early_stopping_patience",None)
        self.early_stopping_min_delta = config["training"].get("early_stopping_min_delta",None)
        self.best_val_iou = -np.inf
        self.patience_counter = 0

        logger.info("trainer initialised")

    def _to_device(self, data):
        """Move a tuple of tensors to the configured device."""
        return [d.to(self.device) for d in data]
    
    def train_one_epoch(self)->float:
        """
        Run one training epoch. Returns average training loss.
        """
        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_loader) #this gets the number of batches

        pbar = tqdm(self.train_loader,desc="Training", leave=False)
        for images,masks in pbar:
            images, masks = self._to_device((images,masks))
            self.optim.zero_grad()
            preds = self.model(images) #predicts logits
            loss= self.criterion(preds, masks) #(preds, target)
            loss.backward()
            self.optim.step()

            total_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        avg_loss = total_loss/num_batches
        return avg_loss
    
    #evaluation mode
    @torch.no_grad()
    def validate(self)->dict:
        """
        Validate the model on validation set.
        Returns a dictionary with validation loss and all metric scores.
        """
        #put model on evaluation mode
        self.model.eval()
        total_loss = 0.0
        metric_sums = {name: 0.0 for name in self.metrics}
        num_batches = len(self.val_loader)

        pbar = tqdm(self.val_loader, desc="Evaluating", leave=False)
        for images, masks in pbar:
            images,masks = self._to_device((images,masks))
            preds = self.model(images)

            #loss
            loss = self.criterion(preds, masks)
            total_loss += loss.item()

            #metrics
            for name, fn in self.metrics.items():
                metric_sums[name] += fn(preds, masks)

        avg_loss = total_loss/num_batches
        avg_metrics = {name: score/num_batches for name, score in metric_sums.items()}
        return {"val_loss": avg_loss, **avg_metrics}
    
    def _log_epoch(self, epoch:int, train_loss:float, val_metrics: dict):
        """Log epoch results to MLflow and/or TensorBoard."""#
        if self.mlflow_enabled:
            mlflow.log_metric("train_loss", train_loss, step=epoch)
            for k,v in val_metrics.items():
                mlflow.log_metric(k,v, step=epoch)

        if self.writer:
            self.writer.add_scalar("Loss/train", train_loss, epoch)
            for k,v in val_metrics.items():
                self.writer.add_scalar(f"Metrics/{k}",v, epoch)

    def _save_checkpoint(self,epoch:int, is_best:bool=False):
        """Save model checkpoint."""
        checkpoint = {
            "epoch":epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict":self.optim.state_dict(),
            "config":self.config
        }
        if is_best:
            path = self.model_save_dir / f"{self.model.__class__.__name__}_best_model.pt"
        else:
            path = self.model_save_dir / f"model_epoch_{epoch:03d}.pt"
        torch.save(checkpoint, path)
        logger.info(f"checkpoint saved to {path}")
    
    def fit(self):
        """
        Execute the full training loop.
        """
        #starts the mlflow run if enabled
        if self.mlflow_enabled:
            mlflow_config = self.config["tracking"]["mlflow"]
            mlflow.set_tracking_uri(mlflow_config.get("tracking_uri", "sqlite:///mlruns.db"))
            mlflow.set_experiment(mlflow_config.get("experiment_name", "unet-ipythonx"))
            mlflow.start_run()
            #now lets log all hyperparametrs from config
            mlflow.log_params(
                {
                    "epochs":self.epochs,
                    "batch_size":self.config["training"]["batch_size"],
                    "learning_rate": self.config["training"]["learning_rate"],
                    "image_size":str(self.config["training"]["image_size"]),
                    "loss_type":self.config["training"]["loss"].get("type","bce_dice"),
                    "base_filters": self.config["model"]["base_filters"]
                }
            )
            logger.info("Mlflow run started")
        try:
            for epoch in range(1, self.epochs+1):
                logger.info(f"---Epoch {epoch}/{self.epochs} ---")
                train_loss = self.train_one_epoch()
                val_results = self.validate()

                #step the scheduler
                if self.scheduler is not None:
                    #using reducelronplateau-this expects validation loss
                    if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                        self.scheduler.step(val_results["val_loss"])
                    else:
                        self.scheduler.step()
                #print metrics
                metric_str = " | ".join([f"{k}: {v:.4f}" for k,v in val_results.items()])
                logger.info(f"---Epoch: {epoch:3d} | Train_loss: {train_loss:.4f} | Val_loss: {metric_str}" )

                #loggging
                self._log_epoch(epoch,train_loss,val_results)

                #early stopping
                if self.early_stopping_patience:
                    current_iou = val_results.get("iou",0)
                    if current_iou - self.best_val_iou > self.early_stopping_min_delta:
                        self.best_val_iou = current_iou
                        self.patience_counter = 0
                        self._save_checkpoint(epoch, is_best=True)
                        logger.info(f"Best IoU improved to {current_iou:.4f} -saving best model")
                    else:
                        self.patience_counter += 1
                        logger.info(f"there is no improvement in IoU for {self.patience_counter}/{self.early_stopping_patience} epochs")

                        if self.patience_counter >= self.early_stopping_patience:
                            logger.info("Early stopping triggered")
                            break
                else:
                    #save best model based on current IoU (no early stopping)
                    current_iou = val_results.get("iou",0)
                    if current_iou > self.best_val_iou:
                        self.best_val_iou = current_iou
                        self._save_checkpoint(epoch, is_best=True)
                        logger.info(f"New best IoU {current_iou:.4f}-model saved")
        except Exception as e:
            raise ProjectException(f"training failed: {e}") from e
        finally:
            if self.writer:
                self.writer.close()
                logger.info("---tensorboard run ended---")
            if self.mlflow_enabled:
                mlflow.end_run()
                logger.info("---Mlflow run ended---")
        logger.info("training finished!!!")

#you can perfrom a standalone test  to see if the trainer class works
if __name__ == "__main__":
    import torch
    from torch.utils.data import Dataset, DataLoader
    from src.model.unet_model import UNetCustom
    from src.metrics.metrics import get_metrics
    from src.loss.losses import get_loss
    from src.utils.logger import get_logger
    from src.utils.utils import get_model_info

    logger = get_logger("trainer-test")
    
    # this is a dummy configuration dict
    dummy_config = {
        "training": {
            "epochs": 2,
            "batch_size": 2,
            "learning_rate": 1e-4,
            "weight_decay": 1e-5,
            "image_size": [128, 128],          # small size for speed
            "augment": False,
            "val_split": 0.5,
            "random_seed": 42,
            "loss": {"type": "bce_dice", "bce_weight": 0.5, "dice_weight": 0.5},
            "scheduler": {
                "type": "ReduceLROnPlateau",
                "factor": 0.5,
                "patience": 2
            },
            "early_stopping_patience": None,   # disable the early stopping for test
        },
        "model": {
            "n_channels": 3,
            "n_classes": 1,
            "base_filters": 64
        },
        "model_save_dir": "test_models",
        "tracking": {
            "mlflow": {"enabled": False},
            "tensorboard": {"enabled": False}
        }
    }

    # dummy dataset module
    class DummyDataset(Dataset):
        def __init__(self, num_samples=20, size=(3, 128, 128)):
            self.num_samples = num_samples
            self.size = size

        def __len__(self):
            return self.num_samples

        def __getitem__(self, idx):
            # Random image (normalized) and mask (binary)
            img = torch.randn(self.size)          # (3, H, W)
            mask = torch.randint(0, 2, (1, *self.size[1:])).float()  # (1, H, W)
            return img, mask

    
    train_ds = DummyDataset(num_samples=16)
    val_ds = DummyDataset(num_samples=8)
    train_loader = DataLoader(train_ds, batch_size=2, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=2, shuffle=False)

  
    model = UNetCustom(n_channels=3, n_classes=1, base_filters=64)
    logger.info(f"Model info: {get_model_info(model)}")

    criterion = get_loss(dummy_config)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=dummy_config["training"]["learning_rate"],
        weight_decay=dummy_config["training"]["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2, verbose=True
    )
    metrics = get_metrics(dummy_config)

   #initialize th trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        metrics=metrics,
        config=dummy_config,
        device=torch.device("cpu")
    )

    #running a short test
    logger.info("Starting dummy training test...")
    trainer.fit()
    logger.info("Dummy training test completed successfully!")
    print("✅ Trainer test passed.")

#please note that the testing is just to see if the trainer class works
#hence i am using dummy data to try
#this is how we can detect faults in the code before we pass to production
#eg:
#"""
# ##Traceback (most recent call last):
#   File "C:\Users\LENOVO\Desktop\image-segmentation-unet\Image-Seg-Unet\src\trainer\trainer.py", line 191, in fit
#     self.scheduler.step(val_results["val_loss"])
#                         ~~~~~~~~~~~^^^^^^^^^^^^
# KeyError: 'val_loss'

# The above exception was the direct cause of the following exception:

# Traceback (most recent call last):
#   File "<frozen runpy>", line 198, in _run_module_as_main
#   File "<frozen runpy>", line 88, in _run_code
#   File "C:\Users\LENOVO\Desktop\image-segmentation-unet\Image-Seg-Unet\src\trainer\trainer.py", line 328, in <module>
#     trainer.fit()
#   File "C:\Users\LENOVO\Desktop\image-segmentation-unet\Image-Seg-Unet\src\trainer\trainer.py", line 224, in fit
#     raise ProjectException(f"training failed: {e}") from e
# src.exceptions.ProjectException: [C:\Users\LENOVO\Desktop\image-segmentation-unet\Image-Seg-Unet\src\trainer\trainer.py:224] training failed: 'val_loss'
# """



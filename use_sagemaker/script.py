#this will be the training entry point for the sagemaker sdk
#I did this because I have local resource constraints of 16gb ram cpu

"""
SageMaker training entry point for the U‑Net segmentation project.
The PyTorch Estimator will call this script with the hyperparameters you define
in its `hyperparameters` dict.

Expected S3 data channel (named 'train') should contain 'train_images' and 'train_masks' folders.
"""

import argparse
import os
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent
sys.path.append(0,str(project_root))

#argparse arguments
def parse_args():
    parser = argparse.ArgumentParser(description="U-net sagemaker training")

    #hyperparameters
    parser.add_argument("--epoch", type=int, default=5, help="number of training epochs")
    parser.add_argument("--batch-size", type=int ,default=4, help="batch size for training and testing")
    parser.add_argument("--lr", type=float, default=0.001, help="learning rate")
    parser.add_argument("--weight-decay", type=float, default=0.0001, help="weight decay (L2 regularization)")
    parser.add_argument("--image-size", type=int, default=256, help="resize images to square size (e.g 256)")
    parser.add_argument("--base-filters", type=int, default=64, help="number of first for first u-net layer")
    parser.add_argument("--loss-type", type=str, default="bce_dice", choices=["bce_dice", "focal"], help="loss function type")
    parser.add_argument("--dice_weight", type=float, default=0.5, help="weight for bce term (if bce_dic loss)")
    parser.add_argument("--dice-weight", type=float, default=0.5, help="Weight for Dice term (if bce_dice loss)")
    parser.add_argument("--seed", type=int, default=42, help="random seed")

    #sagemaker specific argmuments (these are usually passed automatically by the estimator)
    parser.add_argument("--model-dir", type=str, default=os.environ.get("SM_MODEL_DIR", "models"))
    parser.add_argument("--train", type=str, default=os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"))
    parser.add_argument("--config", type=str, default="config/configs.yaml", help="base configurations file")

    return parser.parse_args()

#helper function to preint model summary
def print_model_info(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024**2)
    print(f"Model: {model.__class__.__name__}")
    print(f"All parameters: {total_params:,d}")
    print(f"Trainable parameters: {trainable_params:,d}")
    print(f"Model size: {size_mb:.2f} MB")


#main training function
def training_fn(args):
    import torch
    from src.utils.logger import get_logger
    from src.utils.utils import load_config
    from src.exceptions import ProjectException
    from src.data.dataset import create_dataset, create_dataloader
    from src.model.unet_model import UNetCustom
    from src.loss.losses import get_loss
    from src.metrics.metrics import get_metrics
    from src.trainer.trainer import Trainer

    logger = get_logger("sagemaker")

    #load config
    config = load_config(config_path=args.config) #this will pick from the args parsers above

    #override config with parsed args
    config["training"]["epochs"] = args.epochs
    config["training"]["batch_size"] = args.batch_size
    config["training"]["learning_rate"] = args.lr
    config["training"]["weight_decay"] = args.weight_decay
    config["training"]["image_size"] = args.image_size
    config["training"]["random_seed"] = args.random_seed
    config["model"]["base_filters"] = args.base_filters
    config["training"]["loss"]["loss_type"] = args.loss_type
    config["training"]["loss"]["bce_weight"] = args.bce_weight
    config["training"]["loss"]["dice_weight"] = args.dice_weight
    config["model_save_dir"] = args.model_dir

    #disabling experiment tracking inside sagemaker
    #this is because sagemaker does that

    if "tracking" in config:
        config["tracking"]["mlflow"]["enabled"]=False
        config["tracking"]["tensorboard"]["enabled"] = False

    #override dataset path
    data_path = Path(args.train)
    if not data_path.exists():
        raise ProjectException(f"training data path not found: {data_path}")
    config["dataset"]["raw_dir"] = str(data_path)
    logger.info(f"training data from: {data_path}")

    #create model
    model = UNetCustom(
        n_channels=config["model"]["n_channels"],
        n_classes=config["model"]["n_classes"],
        base_filters=config["model"]["base_filters"]
    )
    print_model_info(model)

    #datasets and loader
    train_ds, val_ds = create_dataset(config)
    train_loader, val_loader = create_dataloader(config, train_ds, val_ds)

    #loss
    criterion = get_loss(config)

    #optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr = config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"]
    )

    #scheduler
    scheduler = None
    if config["training"].get("scheduler"):
        sched_conf = config["training"]["scheduler"]
        if sched_conf["type"] == "ReduceLROnPlateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer=optimizer, 
                mode="min",
                factor = sched_conf["factor"],
                patience = sched_conf["patience"]
            )

    #metrics
    metrics = get_metrics(config)

    #sagemaker-compatible trainer (logs metrics in the right format)
    class SageMakerTrainer(Trainer): #it subclasses our defined trainer class from trainer.py
        def  _log_epoch(self, epoch, train_loss, val_metrics):
            print(f"train_loss: {train_loss:.5f}", flush=True)
            for k,v in val_metrics.items():
                print(f"val_{k}: {v:.5f}", flush=True)

    #trainer
    trainer = SageMakerTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        metrics=metrics,
        config=config,
        device=torch.device("cpu")   # or "cuda" if using GPU instances
    )

    logger.info("starting sagemaker training....")
    trainer.fit()
    logger.info("training complete. model saved to {}". format(args.model_dir))


#main entry pount
def main():
    args = parse_args()
    training_fn(args)

if __name__ == "__main__":
    main()
    
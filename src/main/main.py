"""
Main entry point for the image-segmentation-unet project.
Provides a CLI with commands:
  python main.py ingest           # download data and create symlink
  python main.py train            # train the U‑Net
  python main.py evaluate         # evaluate the trained model
  python main.py infer <img_path> # run inference on a single image
"""

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

from src.utils.logger import get_logger
from src.utils.utils import load_config
from src.exceptions import ProjectException

logger = get_logger("main")

def cmd_ingest(args):
     """Download dataset and create data/raw symlink."""
     from src.data.data_ingestion import main as ingest_main
     ingest_main(args.config)
     print("Ingestion completed")

def cmd_train(args):
    """Run the full training pipeline."""
    import torch
    from src.data.dataset import create_dataset, create_dataloader
    from src.model.unet_model import UNetCustom
    from src.loss.losses import get_loss
    from src.metrics.metrics import get_metrics
    from src.trainer.trainer import Trainer

    config = load_config(args.config)
    device = torch.device("cpu")

    #model
    model = UNetCustom(
         n_channels=config.get("model",{}).get("n_channels",3),
         n_classes = config.get("model",{}).get("n_classes",1),
         base_filters=config.get("model",{}).get("base_filters",64)
    ).to(device)

    #data
    train_ds, val_ds = create_dataset(config) #pass config because the function knows where to look
    train_loader, val_loader = create_dataloader(config, train_ds, val_ds)

    #loss, omptimizer, scheduler
    criterion = get_loss(config)
    optimizer = torch.optim.Adam(
         model.parameters(),
         lr = config.get("training",{}).get("learning_rate",1e-4),
         weight_decay=config.get("training",{}).get("weight_decay",0.0001)
    )
    scheduler = None
    if config["training"].get("scheduler"):
         sched_conf = config["training"]["scheduler"]
         if sched_conf.get("type") == "ReduceLROnPlateau":
              scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                   optimizer=optimizer, mode="min", factor=sched_conf["factor"], patience=sched_conf.get("patience",3),
                   verbose=True
              )
    metrics = get_metrics(config)

    #trainer
    trainer = Trainer(
         model = model,
         train_loader=train_loader,
         val_loader=val_loader,
         criterion=criterion,
         optimizer=optimizer,
         scheduler=scheduler,
         metrics = metrics,
         config=config,
         device=device
    )
    trainer.fit()

def cmd_evaluate(args):
    """Run evaluation on the validation set."""
    from src.evaluation.evaluate import run_evaluation
    run_evaluation(config_path=args.config, checkpoint_path=args.checkpoint)

def cmd_infer(args):
    """Run inference on a single image."""
    from src.inference import run_inference
    output = args.output if args.output else "outputs"
    run_inference(image_path=args.image, checkpoint_path=args.checkpoint, output_dir =output)

if __name__ == "__main__":
     
    from src.model.unet_model import UNetCustom

    parser = argparse.ArgumentParser(description="UNETCUSTOM IMage segmentation CLI")
    parser.add_argument("--config", type=str, default="config/configs.yaml", help="Path to the configs file")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    #ingest command
    subparsers.add_parser("ingest", help="download dataset and prepare data/raw symlink")

    #train
    subparsers.add_parser("train", help="train the unet model")

    #evaluate
    eval_parser = subparsers.add_parser("evaluate", help="Evalaute the trained model")
    eval_parser.add_argument("--checkpoint", type=str, default=f"models/{UNetCustom.__name__}_best_model.pt", help="Path to model checkpoint")

    #infer
    infer_parser = subparsers.add_parser("infer", help="run inference on a single image")
    infer_parser.add_argument("--image", type=str, help="Path to input image")
    infer_parser.add_argument("--checkpoint", type=str, default=f"test_models/{UNetCustom.__name__}_best_model.pt", help="path to model checkpoint")
    infer_parser.add_argument("--output", type=str, default="outputs", help="Directory to save outputs")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit()
    
    try:
        if args.command == "ingest":#
            cmd_ingest(args)
        elif args.command == "train":
            cmd_train(args)
        elif args.command == "evaluate":
            cmd_evaluate(args)
        elif args.command == "infer":
            cmd_infer(args)
    except ProjectException as e:
        logger.error(str(e))
        sys.exit(1)
    except Exception as e:
        logger.error(f"unexpected error: {e}")
        sys.exit(1)
     

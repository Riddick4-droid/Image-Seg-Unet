# src/utils.py
"""
Utility functions for the project.
Currently provides config loading with validation.
"""

import torch

import yaml
from pathlib import Path
from src.exceptions import ProjectException
from src.utils.logger import get_logger

logger = get_logger(__name__)

def load_config(config_path: str = "config/configs.yaml") -> dict:
    """
    Load the YAML configuration file and return it as a dictionary.

    Args:
        config_path: relative or absolute path to the YAML file

    Returns:
        dict containing all configuration parameters

    Raises:
        ProjectException if file not found or YAML parsing fails
    """
    path = Path(config_path)
    if not path.exists():
        raise ProjectException(f"Configuration file not found: {path.resolve()}")

    try:
        with open(path, "r") as f:
            config = yaml.safe_load(f)
        logger.info(f"Configuration loaded from {path.resolve()}")
        return config
    except yaml.YAMLError as e:
        raise ProjectException(f"Failed to parse YAML file: {e}") from e
    






def get_model_info(model: torch.nn.Module) -> dict:
    """
    Returns a dictionary with detailed model information:
        - total_params: total number of parameters
        - trainable_params: number of parameters that require gradients
        - size_mb: approximate memory footprint of the model's parameters (in MB)
        - model_class: name of the model's class
        - device: device on which the model's parameters are located
        - num_layers: total number of submodules (layers) in the model
        - input_shape: (optional) placeholder – you can fill it if you know the expected input
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Memory occupied by parameters (in bytes)
    param_size = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
    total_size_bytes = param_size + buffer_size
    size_mb = total_size_bytes / (1024 ** 2)

    # Device: assumes all parameters are on the same device
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")

    # Count all submodules (layers)
    num_layers = len(list(model.modules())) - 1  # subtract 1 for the top-level module itself

    info = {
        "model_class": model.__class__.__name__,
        "device": str(device),
        "total_params": f"{total_params:_}",
        "trainable_params": f"{trainable_params:_}",
        "size_mb": f"{round(size_mb, 2)}MB",
        "num_layers": num_layers,
    }
    logger.info(f"Model info: {info}")
    return info

if __name__ == "__main__":
    from src.model.unet_model import UNetCustom

    #initialize
    model = UNetCustom()

    info = get_model_info(model)
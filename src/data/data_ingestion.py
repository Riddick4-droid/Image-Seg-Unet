# src/data_ingestion.py (improved)
import os
import shutil
from pathlib import Path
from src.exceptions import ProjectException
from src.utils.logger import get_logger
from src.utils.utils import load_config

logger = get_logger(__name__)


def download_dataset(dataset_id: str) -> Path:
    """Download dataset using kagglehub and return the cache path."""
    import kagglehub
    try:
        logger.info(f"Downloading dataset {dataset_id} ...")
        path_str = kagglehub.dataset_download(dataset_id)
        cache_path = Path(path_str)
        logger.info(f"Dataset downloaded to cache: {cache_path}")
        return cache_path
    except Exception as e:
        raise ProjectException(f"Kaggle download failed: {e}") from e


def validate_cache(cache_path: Path):
    """Ensure the cache path exists and contains train/train_masks folders."""
    if not cache_path.exists():
        raise ProjectException(f"Cache path does not exist after download: {cache_path}")
    # The Carvana dataset should have 'train' and 'train_masks' subdirs
    if not (cache_path / "train_images").exists() or not (cache_path / "train_masks").exists():
        raise ProjectException(
            f"Expected 'train' and 'train_masks' not found in {cache_path}. "
            f"Contents: {list(cache_path.iterdir())}"
        )


def setup_raw_data(cache_path: Path, raw_dir: Path):
    """
    Make the dataset available at raw_dir.
    Tries to create a symlink; if it fails (Windows permission or missing target),
    falls back to copying the data.
    """
    if raw_dir.is_symlink():
        # Already a symlink: check if it points to the correct location
        current_target = os.readlink(str(raw_dir))
        if Path(current_target).resolve() == cache_path.resolve():
            logger.info(f"Symlink already points to correct cache: {raw_dir} -> {cache_path}")
            return
        else:
            logger.warning(f"Symlink points to {current_target}, replacing.")
            raw_dir.unlink()

    elif raw_dir.exists():
        logger.warning(f"{raw_dir} already exists and is not a symlink. Removing it to avoid conflicts.")
        shutil.rmtree(raw_dir)

    # Attempt symlink
    try:
        raw_dir.symlink_to(cache_path, target_is_directory=True)
        logger.info(f"Created symlink: {raw_dir} -> {cache_path}")
    except OSError as e:
        logger.warning(f"Symlink failed ({e}). Falling back to copying dataset into {raw_dir}.")
        # Copy the entire cache directory into raw_dir
        shutil.copytree(cache_path, raw_dir)
        logger.info("Dataset copied successfully.")


def main(config_path: str = "config/configs.yaml"):
    config = load_config(config_path)
    dataset_id = config["dataset"]["name"]
    raw_dir = Path(config["dataset"]["raw_dir"])

    # Download
    cache_path = download_dataset(dataset_id)

    # Validate cache contents
    validate_cache(cache_path)

    # Setup raw data (symlink or copy)
    setup_raw_data(cache_path, raw_dir)

    logger.info("Data ingestion completed successfully.")
    print(f"✅ Data ready at {raw_dir}")


if __name__ == "__main__":
    import sys
    config_arg = sys.argv[1] if len(sys.argv) > 1 else "config/configs.yaml"
    main(config_arg)
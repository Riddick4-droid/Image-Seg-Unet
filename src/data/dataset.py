"""
PyTorch Dataset and DataLoader factory for ipythonx images.
Uses configuration to set image size, batch size, augmentations, and split ratio.
"""

from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import (
    DataLoader, 
    Dataset,
    random_split
)
from torchvision import transforms
from sklearn.model_selection import train_test_split

#src imports
from src.utils.utils import ProjectException
from src.utils.logger import get_logger
from src.utils.utils import load_config

logger = get_logger(__name__)

#create the custom dataset class from pytorch's Dataset class
#in here we will utilize the __getitem__ and  __len__ static methods

class IpythonXDataset(Dataset):
    """loads the car images with their binary masks.
    Applies resizing, optional augmentation and normalization"""
    def __init__(self, image_path, mask_path, image_size=(256,256), augment=False):
        self.image_paths = image_path
        self.mask_paths = mask_path
        self.resize = image_size
        self.augment = augment

        #resizing all images 
        self.resize_img = transforms.Resize(size=self.resize, interpolation=transforms.InterpolationMode.BILINEAR)
        self.resize_mask = transforms.Resize(size=self.resize, interpolation=transforms.InterpolationMode.NEAREST)

        #other image transformations
        self.image_transforms = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485,0.456,0.406], 
                                 std=[0.229, 0.224, 0.225])
        ])

        #transformation on the mask
        self.mask_transforms = transforms.ToTensor()

        if self.augment:
            self.aug_transform = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15)
            ])
        else:
            self.aug_transform = None
        logger.info(f"Dataset created with  {len(self.image_paths)} samples (augment={augment})")
    
    #the len method
    def __len__(self):
        return len(self.image_paths)
    
    #the __getitem__ method
    def __getitem__(self,idx):
        #laod the image and mask
        try:
            image = Image.open(self.image_paths[idx]).convert("RGB")
            mask = Image.open(self.mask_paths[idx]).convert("L")
        except Exception as e:
            raise ProjectException(f"Failed to load image/mask at index {idx}: {e}") from e
        image = self.resize_img(image)
        mask = self.resize_mask(mask)

        if self.aug_transform:
            seed = torch.randint(0,2**32,(1,)).item() #lol, you can set just one number
            torch.manual_seed(seed)
            image = self.aug_transform(image)
            torch.manual_seed(seed)
            mask = self.aug_transform(mask)

        #comverting to tensors
        image = self.image_transforms(image) #(3,H,W)
        mask = self.mask_transforms(mask) #(1,H,W)
        mask = (mask>0.5).float() #ensures binarity

        return image, mask
    

def create_dataset(config:dict)->tuple:
    """
    Create training and validation datasets based on config.
    Returns:
        train_dataset, val_dataset
    """
    raw_dir = Path(config["dataset"]["raw_dir"])
    if not raw_dir.exists():
        raise ProjectException(f"{raw_dir} does not exist.., kindly run the data_ingestion module and check config")
    
    train_img_dir = raw_dir / "train_images"
    train_mask_dir = raw_dir /"train_masks"

    if not train_img_dir.exists() or not train_mask_dir.exists():
        raise ProjectException(f"missing [train_images] and [train_masks] in {raw_dir}")
    
    IMAGE_PATHS =  []
    MASK_PATHS = []


    for ext in ["*.jpg","*.jpeg","*.png"]:
        IMAGE_PATHS.extend(
            train_img_dir.glob(ext)
        )
    for ext in ["*.jpg","*.jpeg","*.png"]:
        MASK_PATHS.extend(
            train_mask_dir.glob(ext)
        )
    
    #image_paths = sorted(train_mask_dir.glob("*.JPG")) #kindly check file ext.. it could be .png
    #mask_paths = sorted(train_mask_dir.glob("*.PNG")) #these are .png ext

    if len(IMAGE_PATHS) == 0:
        raise ProjectException(f'No "*.jpg","*.jpeg","*.png"  images found in {train_img_dir}')
    if len(IMAGE_PATHS) != len(IMAGE_PATHS):
        raise ProjectException(f"there is a mismatch in the lenght of the images and their masks: {len(IMAGE_PATHS)} images != {len(MASK_PATHS)} masks")
    
    val_split = config["training"]["val_split"]
    seed = config["training"]["random_seed"]
    train_img,val_img,train_mask,val_mask = train_test_split(IMAGE_PATHS,MASK_PATHS, test_size=val_split, random_state=seed, shuffle=True)

    img_size = tuple(config["training"]["image_size"])
    train_dataset = IpythonXDataset(
        train_img,train_mask,image_size=img_size,augment=config["training"]["augment"]
    )
    val_dataset = IpythonXDataset(
        val_img,val_mask,image_size=img_size,augment=False
    )
    logger.info(f"train samples: [{len(train_dataset)}] | validation samples: [{len(val_dataset)}]")
    return train_dataset,val_dataset

#create the dataloader
def create_dataloader(config:dict, train_dataset, val_dataset)->tuple:
    """
    Build and return DataLoader objects.
    """
    batch_size = config["training"]["batch_size"]
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=False
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False
    )
    logger.info(f"DataLoaders created: train batches={len(train_loader)}, val batches={len(val_loader)}")
    return train_loader, val_loader

#standalone test
if __name__ == "__main__":
    cfg = load_config(config_path="config/configs.yaml")
    train_ds, val_ds = create_dataset(cfg)
    train_ldr, val_ldr = create_dataloader(cfg,train_ds, val_ds)
    img,msk = next(iter(train_ldr))
    logger.info(f"test batch: images {img.shape}, masks: {msk.shape}")
    print(f"total samples in each train batch:{train_ldr.batch_size} | number of train batches [{len(train_ldr)}] ")
    print(f"total samples in each test batch:{val_ldr.batch_size} | number of test batches [{len(val_ldr)}] ")
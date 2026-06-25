import torch
import os
import albumentations as A
import torchvision.transforms as transforms
import numpy as np
import cv2

from torch import nn
from torch.utils.data import DataLoader, random_split
from torch.utils.data.dataset import Dataset
from torchvision.datasets.vision import VisionDataset
from PIL import Image

class OmniCrack30kDataset(Dataset):
    def __init__(
        self, 
        image_path: str, 
        mask_path: str, 
        img_dim=(128, 128), 
        limit: int=None, 
        augment: bool=False
    ) -> None:

        self.img_dim = img_dim
        self.limit = limit
        self.augment = augment
        self.images = sorted([image_path + fname for fname in os.listdir(image_path)])[:self.limit]
        self.masks = sorted([mask_path + fname for fname in os.listdir(mask_path)])[:self.limit]

        if not self.images or not self.masks:
            raise FileNotFoundError(f"Files not found in {image_path}")

        if img_dim is None:
            self.transform = transforms.Compose([
                transforms.ToTensor()
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize(self.img_dim),
                transforms.ToTensor()
            ])

        if self.limit is None:
            self.limit = len(self.images)

    def __getitem__(self, index):
        img = Image.open(self.images[index]).convert("RGB")
        mask = Image.open(self.masks[index]).convert("L")

        mask = image_to_binary(mask)

        img = self.transform(img)
        mask = self.transform(mask) 

        return img, mask

    def __len__(self) -> int:
        return min(len(self.images), self.limit)

def image_to_binary(mask_image):
    mask_array = np.array(mask_image)

    _, binary_mask = cv2.threshold(mask_array, 127, 255, cv2.THRESH_BINARY_INV)
    binary_mask = binary_mask.astype(np.uint8) / 255

    binary_mask = Image.fromarray(binary_mask)

    return binary_mask
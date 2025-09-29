import os
import cv2
import torch
import math
import torchvision
import numpy as np
from torch.utils.data import Dataset, DataLoader
from utils.dataset_polypgen import read_mask_by_basename, read_rgb, list_images, IMG_DIR, MASK_DIR


IMAGE_SHAPE = (512,512)

class PolypgenDataSet(Dataset):
    def __init__(self, img_dir=IMG_DIR, mask_dir=MASK_DIR, resize_shape=IMAGE_SHAPE):
        self.img_paths = sorted(list_images(img_dir))
        self.mask_dir = mask_dir
        self.size = resize_shape
    def __getitem__(self, index):
        ip = self.img_paths[index]
        base = os.path.splitext(os.path.basename(ip))[0]

        img = read_rgb(ip)
        mask = read_mask_by_basename(base, self.mask_dir)

        img = cv2.resize(img, self.size, interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, self.size, interpolation=cv2.INTER_NEAREST)

        img_t  = torch.from_numpy(img).permute(2,0,1).float()/255.0
        mask_t = torch.from_numpy((mask>0).astype(np.float32)).unsqueeze(0)
        return img_t, mask_t, base
    
    def __len__(self):
        return len(self.img_paths)
    

# DataLoader: define cómo juntar N muestras por batch
train_ds = PolypgenDataSet(img_dir=IMG_DIR, mask_dir=MASK_DIR)
train_loader = DataLoader(
    train_ds,
    batch_size=8,
    shuffle=True,          # barajar por época
    num_workers=8,         # lectura en paralelo (ajusta a tu CPU/IO)
    pin_memory=True,       # si CUDA
    drop_last=False,       # True si batches del mismo tamaño
    persistent_workers=True  # si num_workers>0, acelera épocas siguientes
)
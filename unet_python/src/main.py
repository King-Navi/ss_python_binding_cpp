#import lib.unet_lib as u
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import random_split
import models.data as d
from tqdm import tqdm
from models.UNet import UNet
from models.DiceLoss import DiceLoss
from models.data import DataLoader, PolypgenDataSet
from utils.dataset_polypgen import IMG_DIR, MASK_DIR
@torch.no_grad()
def dice_coef(logits, target, thr=0.5, eps=1e-6):
    prob = torch.sigmoid(logits)
    pred = (prob > thr).float()
    inter = (pred * target).sum(dim=(1,2,3))
    union = pred.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3))
    return ((2*inter + eps) / (union + eps)).mean().item()

def train_one_epoch(model, loader, optimizer, device, bce, dice, scaler=None):
    model.train()
    loss_sum, dice_sum, n = 0.0, 0.0, 0
    for img, mask, _ in tqdm(loader, desc="Train", leave=False):
        img, mask = img.to(device), mask.to(device)
        optimizer.zero_grad()
        if scaler:
            with torch.autocast(device_type=device, dtype=torch.float16):
                logits = model(img)
                loss = bce(logits, mask) + dice(logits, mask)
            scaler.scale(loss).backward()
            scaler.step(optimizer); scaler.update()
        else:
            logits = model(img)
            loss = bce(logits, mask) + dice(logits, mask)
            loss.backward(); optimizer.step()
        bs = img.size(0); n += bs
        loss_sum += loss.item()*bs
        dice_sum += dice_coef(logits.detach(), mask)
    return loss_sum/n, dice_sum/(len(loader) if len(loader)>0 else 1)

@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    dsum = 0.0
    for img, mask, _ in tqdm(loader, desc="Val", leave=False):
        img, mask = img.to(device), mask.to(device)
        logits = model(img)
        dsum += dice_coef(logits, mask)
    return dsum / (len(loader) if len(loader)>0 else 1)

def main():
    # data
    ds = PolypgenDataSet(img_dir=IMG_DIR, mask_dir=MASK_DIR)
    val_ratio = 0.1
    n_val = max(1, int(len(ds)*val_ratio))
    n_trn = len(ds) - n_val
    trn_ds, val_ds = random_split(ds, [n_trn, n_val])

    trn_loader = DataLoader(trn_ds, batch_size=8, shuffle=True, num_workers=4,
                            pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=4,
                            pin_memory=True, persistent_workers=True)

    # model / opt / losses
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet(in_channels=3, out_channels=1, base_kernels=32).to(device)
    bce = nn.BCEWithLogitsLoss()
    dice = DiceLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler() if device == "cuda" else None

    # train
    best_val = -1.0
    os.makedirs("checkpoints", exist_ok=True)
    for epoch in range(1, 100):
        tr_loss, tr_dice = train_one_epoch(model, trn_loader, optimizer, device, bce, dice, scaler)
        val_dice = validate(model, val_loader, device)
        print(f"Epoch {epoch:02d} | loss={tr_loss:.4f} | dice_tr={tr_dice:.4f} | dice_val={val_dice:.4f}")
        if val_dice > best_val:
            best_val = val_dice
            torch.save(model.state_dict(), f"checkpoints/unet_best.pt")
    print("Best val dice:", best_val)
    parameters_print(model=model)

def parameters_print(model):
    total_params = sum(p.numel() for p in model.parameters())
    print("Total params:", total_params)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Trainable params:", trainable_params)

if __name__ == "__main__":
    print("torch.version:", torch.__version__)
    print("torch.cuda.is_available():", torch.cuda.is_available())
    print("torch.version.cuda:", torch.version.cuda)
    print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
    if torch.cuda.is_available():
        try:
            print("GPU count:", torch.cuda.device_count())
            for i in range(torch.cuda.device_count()):
                print(f"GPU{i}:", torch.cuda.get_device_name(i))
        except Exception as e:
            print("CUDA query error:", e)
            raise e
    main()
    
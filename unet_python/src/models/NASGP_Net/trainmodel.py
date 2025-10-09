#Author : http://github.com/pepetonof/NASGP-Net#
"""

python src/models/NASGP_Net/trainmodel.py \
  --train_img_dir /ruta/train/images \
  --train_msk_dir /ruta/train/masks \
  --val_img_dir   /ruta/val/images \
  --val_msk_dir   /ruta/val/masks \
  --in_ch 1 --out_ch 2 \
  --epochs 100 --batch_size 4 --lr 1e-3 \
  --outdir ./runs/exp1

Example


PYTHONPATH=src poetry run python -m models.NASGP_Net.trainmodel \
  --train_img_dir /home/ivan/Downloads/ss_python_cpp/unet_python/output/training/img \
  --train_msk_dir /home/ivan/Downloads/ss_python_cpp/unet_python/output/training/mask \
  --val_img_dir   /home/ivan/Downloads/ss_python_cpp/unet_python/output/valid/img \
  --val_msk_dir   /home/ivan/Downloads/ss_python_cpp/unet_python/output/valid/mask \
  --in_ch 1 --out_ch 2 \
  --epochs 150 --batch_size 4 --lr 1e-3 \
  --outdir /home/ivan/Downloads/ss_python_cpp/unet_python/checkpoints
  
Continuar desde un checkpoint (reanudar)

python trainmodel.py ... \
  --resume ./runs/exp1/last.pt

"""
import glob
import os, math, random, numpy as np, argparse, torch
from torch.utils.data import DataLoader
from torch import nn
from torch import amp
from torch import amp as torch_amp 

from .nasgp_model import build_model

#Maybe this package doesn't work because the format .mhd
from .lib.data.dataset import Dataset2D
from .lib.losses.loss_functions import DiceLoss
from .lib.metrics.segmentation_metrics import DiceMetric, IoUMetric

import numpy as np


from albumentations import Compose, Resize, Normalize
from albumentations.pytorch import ToTensorV2
from albumentations import Lambda


import cv2
import numpy as np

def binarize_mask(mask: np.ndarray, **kwargs) -> np.ndarray:
    # 0/1 para CrossEntropy (clases 0..1). mask son 0/255.
    return (mask > 0).astype(np.uint8)

def set_seed(seed=1337):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

def _list_images(dir_path):
    exts = ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff", "*.bmp")
    files = []
    for e in exts:
        files.extend(glob.glob(os.path.join(dir_path, e)))
    return sorted(files)

def get_loaders(train_img_dir, train_msk_dir, val_img_dir, val_msk_dir,
                batch_size=4, num_workers=4, size=512):
    train_imgs = _list_images(train_img_dir)
    train_msks = _list_images(train_msk_dir)
    val_imgs   = _list_images(val_img_dir)
    val_msks   = _list_images(val_msk_dir)

    assert len(train_imgs) == len(train_msks), f"Train mismatch: {len(train_imgs)} imgs vs {len(train_msks)} masks"
    assert len(val_imgs)   == len(val_msks),   f"Val mismatch: {len(val_imgs)} imgs vs {len(val_msks)} masks"
    assert len(train_imgs) > 0, f"Sin imágenes en {train_img_dir}"
    assert len(val_imgs)   > 0, f"Sin imágenes en {val_img_dir}"

    # --------- Transforms (mismo tamaño fijo para img y mask) ----------
    # Nota:
    # - Resize usa interpolación bilineal por defecto para la imagen y nearest para la máscara (con ToTensorV2 + transpose_mask)
    # - Normalize deja imagen en [0,1] aprox si tus PNG son 8-bit (0..255); ajusta si usas otro rango.
    tf_train = Compose([
        Resize(size, size),
        Normalize(mean=(0.0,), std=(1.0,), max_pixel_value=255.0),
        Lambda(mask=binarize_mask),
        ToTensorV2(transpose_mask=True)
    ])
    tf_val = Compose([
        Resize(size, size),
        Normalize(mean=(0.0,), std=(1.0,), max_pixel_value=255.0),
        Lambda(mask=binarize_mask),
        ToTensorV2(transpose_mask=True)
    ])

    train_ds = Dataset2D(train_imgs, train_msks, transform=tf_train)
    val_ds   = Dataset2D(val_imgs,   val_msks,   transform=tf_val)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader

def combo_loss_fn(num_classes):
    dice = DiceLoss()
    ce   = nn.CrossEntropyLoss()
    def _loss(logits, target):
        return 0.5*ce(logits, target) + 0.5*dice(logits, target)
    return _loss

@torch.no_grad()
def evaluate(model, loader, device, num_classes):
    model.eval()
    # Estas métricas usan forward(input, target) y devuelven un float por batch
    dice_metric = DiceMetric(average="micro", include_background=False, softmax=True)
    iou_metric  = IoUMetric (average="micro", include_background=False, softmax=True)

    total_loss, steps = 0.0, 0
    loss_fn = combo_loss_fn(num_classes)

    dice_sum = 0.0
    iou_sum  = 0.0

    for imgs, gts in loader:
        imgs = imgs.to(device, non_blocking=True)
        gts  = gts.to(device, non_blocking=True).long()

        logits = model(imgs)# [N,C,H,W] (sin softmax)
        loss = loss_fn(logits, gts)
        total_loss += loss.item()
        steps += 1

        dice_val = dice_metric(logits, gts)
        iou_val  = iou_metric (logits, gts)

        dice_sum += float(dice_val)
        iou_sum  += float(iou_val)

    mean_loss = total_loss / max(steps, 1)
    mean_dice = dice_sum  / max(steps, 1)
    mean_iou  = iou_sum   / max(steps, 1)
    return mean_loss, mean_dice, mean_iou

def save_ckpt(path, epoch, model, optimizer, scheduler, best_metric, in_ch, out_ch, string_used):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "best_metric": best_metric,
        "in_ch": in_ch,
        "out_ch": out_ch,
        "string": string_used
    }, path)

def main():
    parser = argparse.ArgumentParser()
    # Datos
    parser.add_argument("--train_img_dir", type=str, required=True)
    parser.add_argument("--train_msk_dir", type=str, required=True)
    parser.add_argument("--val_img_dir",   type=str, required=True)
    parser.add_argument("--val_msk_dir",   type=str, required=True)

    # Modelo
    parser.add_argument("--in_ch",  type=int, default=1)
    parser.add_argument("--out_ch", type=int, default=2)
    parser.add_argument("--string", type=str, default=None, help="Si omites, usa DEFAULT_STRING de nasgp_model.py")

    # Entrenamiento
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--wd", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--early_stop", type=int, default=15)

    # Checkpoints
    parser.add_argument("--resume", type=str, default="", help="Ruta a checkpoint .pt para reanudar")
    parser.add_argument("--init_weights", type=str, default="", help="Ruta a state_dict .pt para fine-tuning")
    parser.add_argument("--outdir", type=str, default="./runs/exp1")

    args = parser.parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    #Data
    train_loader, val_loader = get_loaders(
        args.train_img_dir, args.train_msk_dir,
        args.val_img_dir, args.val_msk_dir,
        batch_size=args.batch_size, num_workers=args.num_workers, size=512
    )

    #Modelo
    model = build_model(in_ch=args.in_ch, out_ch=args.out_ch,
                        string=args.string)
    model = model.to(device)

    #Optimizador
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)
    scaler = amp.GradScaler('cuda' if torch.cuda.is_available() else 'cpu')
    loss_fn = combo_loss_fn(args.out_ch)

    start_epoch, best_dice = 1, 0.0

    #Reanudar o inicializar con pesos
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ckpt["model_state"])
        if ckpt.get("optimizer_state"): optimizer.load_state_dict(ckpt["optimizer_state"])
        if ckpt.get("scheduler_state") is not None and scheduler is not None:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        best_dice = float(ckpt.get("best_metric", 0.0))
        start_epoch = int(ckpt.get("epoch", 1)) + 1
        print(f"Reanudado desde {args.resume}: epoch={start_epoch}, best_dice={best_dice:.4f}")
    elif args.init_weights and os.path.isfile(args.init_weights):
        # Fine-tuning desde state_dict “sueltos”
        sd = torch.load(args.init_weights, map_location="cpu")
        model.load_state_dict(sd, strict=False)
        print(f"Pesos iniciales cargados desde {args.init_weights}")

    #Entrenamiento
    os.makedirs(args.outdir, exist_ok=True)
    early_counter = 0

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        running_loss, steps = 0.0, 0

        for imgs, gts in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            gts  = gts.to(device, non_blocking=True).long()

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type='cuda', enabled=torch.cuda.is_available()):
                logits = model(imgs)              # [N,C,H,W] sin softmax
                loss = loss_fn(logits, gts)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item(); steps += 1

        # Validación
        val_loss, val_dice, val_iou = evaluate(model, val_loader, device, args.out_ch)
        scheduler.step(val_dice)

        print(f"[{epoch:03d}] train_loss={running_loss/max(steps,1):.4f} | "
              f"val_loss={val_loss:.4f} | val_dice={val_dice:.4f} | val_iou={val_iou:.4f}")

        # Guardar "last"
        save_ckpt(os.path.join(args.outdir, "last.pt"), epoch, model, optimizer, scheduler,
                  best_dice, args.in_ch, args.out_ch, args.string)

        # Guardar "best"
        if val_dice > best_dice:
            best_dice = val_dice
            early_counter = 0
            save_ckpt(os.path.join(args.outdir, "best.pt"), epoch, model, optimizer, scheduler,
                      best_dice, args.in_ch, args.out_ch, args.string)
        else:
            early_counter += 1
            if early_counter >= args.early_stop:
                print(f"Early stopping (sin mejora {args.early_stop} épocas). Mejor Dice: {best_dice:.4f}")
                break

    print(f"Entrenamiento finalizado. Mejor Dice: {best_dice:.4f}")

if __name__ == "__main__":
    main()
"""
EXPERIMENTAL

"""
import os
import cv2
import numpy as np
from glob import glob

def compute_iou_and_dice(pred, gt):
    pred = pred > 0  # binarize
    gt = gt > 0

    intersection = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()

    iou = intersection / union if union != 0 else 1.0
    dice = (2 * intersection) / (pred.sum() + gt.sum()) if (pred.sum() + gt.sum()) != 0 else 1.0

    return iou, dice

pred_dir = "/home/ivan/Downloads/ss_python_cpp/unet_python/output/preds"
gt_dir = "/home/ivan/Downloads/ss_python_cpp/unet_python/output/valid/mask"

ious, dices = [], []

for pred_path in sorted(glob(os.path.join(pred_dir, "*_pred.png"))):
    name = os.path.basename(pred_path).replace("_pred.png", "")
    gt_path = os.path.join(gt_dir, f"{name}.png")  # asegúrate de coincidir nombres

    if not os.path.exists(gt_path):
        print(f"Missing GT for {name}")
        continue

    pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
    gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
    gt = cv2.resize(gt, (pred.shape[1], pred.shape[0]), interpolation=cv2.INTER_NEAREST)

    iou, dice = compute_iou_and_dice(pred, gt)
    ious.append(iou)
    dices.append(dice)

    print(f"{name}: IoU={iou:.4f}, Dice={dice:.4f}")

print(f"\nMean IoU: {np.mean(ious):.4f}")
print(f"Mean Dice: {np.mean(dices):.4f}")

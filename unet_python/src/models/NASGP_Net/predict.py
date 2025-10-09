import argparse
import glob
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from albumentations import Compose, Resize, Normalize
from albumentations.pytorch import ToTensorV2
from torchvision.utils import save_image

from .nasgp_model import build_model


"""

PYTHONPATH=src poetry run python -m models.NASGP_Net.predict \
  --ckpt /home/ivan/Downloads/ss_python_cpp/unet_python/checkpoints/best.pt \
  --img_dir /home/ivan/Downloads/ss_python_cpp/unet_python/output/valid/img \
  --out_dir /home/ivan/Downloads/ss_python_cpp/unet_python/output/preds \
  --size 512 --in_ch 1 --out_ch 2 --overlay

"""

def list_images(dir_path: str):
    exts = ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff", "*.bmp")
    files = []
    for e in exts:
        files.extend(glob.glob(os.path.join(dir_path, e)))
    return sorted(files)

def load_image_gray(path: str) -> np.ndarray:
    # Read as grayscale [H,W] uint8 (0..255)
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read {path}")
    return img

def build_transform(size: int):
    return Compose([
        Resize(size, size, interpolation=cv2.INTER_LINEAR),
        Normalize(mean=(0.0,), std=(1.0,), max_pixel_value=255.0),
        ToTensorV2()
    ])


@torch.no_grad()
def predict_dir(
    ckpt_path: str,
    img_dir: str,
    out_dir: str,
    size: int,
    in_ch: int,
    out_ch: int,
    overlay: bool = False,
    overlay_alpha: float = 0.35,
    overlay_color=(0, 0, 255),
    string: str | None = None
):
    """
    Predict segmentation masks for all images in img_dir using a trained NASGP-Net model.

    Saves:
      - <stem>_pred.png : binary (0/255) mask in out_dir/
      - <stem>_overlay.png : color overlay (if overlay=True) in out_dir/overlay/
    """
    import cv2, torch, numpy as np, os
    from pathlib import Path
    from .nasgp_model import build_model
    from albumentations import Compose, Resize, Normalize
    from albumentations.pytorch import ToTensorV2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    model = build_model(in_ch=in_ch, out_ch=out_ch, string=string)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    model = model.to(device).eval()

    # Albumentations transform (same as training)
    tfm = Compose([
        Resize(size, size, interpolation=cv2.INTER_LINEAR),
        Normalize(mean=(0.0,), std=(1.0,), max_pixel_value=255.0),
        ToTensorV2(),
    ])

    os.makedirs(out_dir, exist_ok=True)
    overlay_dir = os.path.join(out_dir, "overlay")
    if overlay:
        os.makedirs(overlay_dir, exist_ok=True)

    exts = ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.bmp")
    paths = []
    for e in exts:
        paths.extend(Path(img_dir).glob(e))
    paths = sorted(paths)

    assert len(paths) > 0, f"No images found in {img_dir}"

    for path in paths:
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"Could not read {path}")
            continue
        h0, w0 = img.shape

        sample = tfm(image=img)
        x = sample["image"].unsqueeze(0).to(device)  # [1,1,H,W]

        with torch.amp.autocast(device_type="cuda", enabled=torch.cuda.is_available()):
            logits = model(x)  # [1,C,H,W]


        pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)  # [H,W]
        pred_resized = cv2.resize(pred, (w0, h0), interpolation=cv2.INTER_NEAREST)

        stem = path.stem
        out_mask_path = os.path.join(out_dir, f"{stem}_pred.png")
        cv2.imwrite(out_mask_path, pred_resized * 255)  # 0/255

        if overlay:
            overlay_path = os.path.join(overlay_dir, f"{stem}_overlay.png")
            base_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR).astype(np.float32)
            color = np.array(overlay_color, dtype=np.float32)
            mask_bool = pred_resized > 0  # [H,W] bool

            base_rgb[mask_bool] = (1 - overlay_alpha) * base_rgb[mask_bool] + overlay_alpha * color
            cv2.imwrite(overlay_path, np.clip(base_rgb, 0, 255).astype(np.uint8))

        print(f"Saved: {out_mask_path}")
        if overlay:
            print(f"   Overlay: {overlay_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Path to best.pt or last.pt")
    ap.add_argument("--img_dir", required=True, help="Directory with input images")
    ap.add_argument("--out_dir", required=True, help="Output directory for predictions")
    ap.add_argument("--size", type=int, default=512, help="Resize used in training")
    ap.add_argument("--in_ch", type=int, default=1)
    ap.add_argument("--out_ch", type=int, default=2)
    ap.add_argument("--string", type=str, default=None, help="If you used a custom NAS string")
    ap.add_argument("--overlay", action="store_true", help="Save color overlay")
    ap.add_argument("--overlay_alpha", type=float, default=0.35)
    ap.add_argument("--overlay_color", type=str, default="0,0,255", help="B,G,R (OpenCV order)")
    args = ap.parse_args()

    color = tuple(int(c) for c in args.overlay_color.split(","))
    predict_dir(
        ckpt_path=args.ckpt,
        img_dir=args.img_dir,
        out_dir=args.out_dir,
        size=args.size,
        in_ch=args.in_ch,
        out_ch=args.out_ch,
        overlay=args.overlay,
        overlay_alpha=args.overlay_alpha,
        overlay_color=color,
        string=args.string
    )

if __name__ == "__main__":
    main()

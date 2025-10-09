import os, glob
import cv2
import numpy as np
from typing import Optional, Tuple, Dict, List


try:
    ROOT = os.path.dirname(os.path.abspath(__file__))
except NameError:
    ROOT = os.getcwd()

DATASET_ROOT = os.path.abspath(
    "/home/ivan/Documents/UV/SS/PolypGen/PolypGen2021_MultiCenterData_v3/PolypGen2021_MultiCenterData_v3"
)

IMG_DIR   = os.path.join(DATASET_ROOT, "data_C1", "images_C1")
MASK_DIR  = os.path.join(DATASET_ROOT, "data_C1", "masks_C1")
LABEL_DIR = os.path.join(DATASET_ROOT, "data_C1", "bbox_C1")


IMAGE_EXTS = [".jpg"]
MASK_EXTS  = [".jpg"]
LABEL_EXT  = ".txt"

MASK_NAME_SUFFIX  = "_mask"
LABEL_NAME_SUFFIX = "_mask"


def list_images(img_dir: str) -> List[str]:
    paths = []
    for ext in IMAGE_EXTS:
        paths.extend(glob.glob(os.path.join(img_dir, f"*{ext}")))
    return sorted(set(paths))

def read_rgb(path: str) -> np.ndarray:
    """Read image from disk as RGB uint8 HxWx3."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Image not found: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def read_mask_by_basename(base: str, mask_dir: str) -> np.ndarray:
    """Read mask image as grayscale HxW (uint8)."""
    for ext in MASK_EXTS:
        candidate = os.path.join(mask_dir, base + MASK_NAME_SUFFIX + ext)
        if os.path.exists(candidate):
            mask = cv2.imread(candidate, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise FileNotFoundError(f"Mask found but failed to load: {candidate}")
            return mask
    raise FileNotFoundError(f"No mask found for {base} in {mask_dir}")

def find_with_basename_and_suffix(
    base: str, folder: str, exts: List[str], suffix: str, recursive: bool = True
) -> Optional[str]:
    """
    Try '<base><suffix><ext>' first; optionally fallback to '<base><ext>'.
    """
    if not (folder and os.path.isdir(folder)):
        return None

    patterns = []
    for ext in exts:
        name_with_suffix = base + suffix + ext
        if recursive:
            patterns.append(os.path.join(folder, "**", name_with_suffix))
        else:
            patterns.append(os.path.join(folder, name_with_suffix))

    for pat in patterns:
        hits = glob.glob(pat, recursive=recursive)
        if hits:
            return hits[0]

    patterns = []
    for ext in exts:
        name_plain = base + ext
        if recursive:
            patterns.append(os.path.join(folder, "**", name_plain))
        else:
            patterns.append(os.path.join(folder, name_plain))

    for pat in patterns:
        hits = glob.glob(pat, recursive=recursive)
        if hits:
            return hits[0]

    return None

def find_label_with_suffix(base: str, folder: str, ext: str, suffix: str, recursive: bool = True) -> Optional[str]:
    if not (folder and os.path.isdir(folder)):
        return None

    name_with_suffix = base + suffix + ext
    pat = os.path.join(folder, "**", name_with_suffix) if recursive else os.path.join(folder, name_with_suffix)
    hits = glob.glob(pat, recursive=recursive)
    if hits:
        return hits[0]

    name_plain = base + ext
    pat = os.path.join(folder, "**", name_plain) if recursive else os.path.join(folder, name_plain)
    hits = glob.glob(pat, recursive=recursive)
    return hits[0] if hits else None

def validate_pairs() -> List[Dict]:
    if not os.path.isdir(IMG_DIR):
        raise FileNotFoundError(f"Images folder not found: {IMG_DIR}")
    rows = []
    img_paths = list_images(IMG_DIR)
    for ip in img_paths:
        base = os.path.splitext(os.path.basename(ip))[0]

        mask_p = find_with_basename_and_suffix(base, MASK_DIR, MASK_EXTS, suffix=MASK_NAME_SUFFIX, recursive=True)
        label_p = find_label_with_suffix(base, LABEL_DIR, LABEL_EXT, suffix=LABEL_NAME_SUFFIX, recursive=True)
        rows.append({
            "image": ip,
            "mask": mask_p,
            "label": label_p,
            "ok_mask": mask_p is not None,
            "ok_label": label_p is not None
        })
    return rows

if __name__ == "__main__":
    rows = validate_pairs()
    n = len(rows)
    ok_mask = sum(r["ok_mask"] for r in rows)
    ok_lbl  = sum(r["ok_label"] for r in rows)
    both    = sum(r["ok_mask"] and r["ok_label"] for r in rows)
    print(f"Images: {n} | with mask: {ok_mask} | with label: {ok_lbl} | both: {both}")

    # Print a few missing cases to inspect quickly
    missing = [r for r in rows if not (r["ok_mask"] and r["ok_label"])]
    for r in missing[:10]:
        print("MISSING →", os.path.basename(r["image"]), "mask:", bool(r["ok_mask"]), "label:", bool(r["ok_label"]))
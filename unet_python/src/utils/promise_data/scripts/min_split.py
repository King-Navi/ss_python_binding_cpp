import os
import numpy as np
from PIL import Image
from pathlib import Path

from ..data import list_files



"""

PYTHONPATH=src poetry run python -m utils.promise_data.scripts.min_split

"""

DATA_BASE_FOLDER = "/home/ivan/Downloads/ss_rust_mhd/out/test_data"


NPY_FOLDER = DATA_BASE_FOLDER + "/npy"
META_FOLDER = DATA_BASE_FOLDER + "/meta"
HDR_FOLDER = DATA_BASE_FOLDER + "/hdr"


OUT_BASE   = Path("/home/ivan/Downloads/ss_python_cpp/unet_python/output/valid")
#OUT_BASE   = Path("/home/ivan/Downloads/ss_python_cpp/unet_python/output/training")

IMG_OUT_DIR  = OUT_BASE / "img"
MASK_OUT_DIR = OUT_BASE / "mask"
IMG_OUT_DIR.mkdir(parents=True, exist_ok=True)
MASK_OUT_DIR.mkdir(parents=True, exist_ok=True)

def apply_wl(arr, window, level):
    lo = level - window/2.0
    hi = level + window/2.0
    arr = np.clip((arr - lo) * 255.0 / max(hi - lo, 1e-6), 0, 255)
    return arr.astype(np.uint8)

def middle_slice(vol: np.ndarray) -> np.ndarray:
    """Returns the middle axial slice (Z/2)."""
    z = vol.shape[0] // 2
    return vol[z]


def save_png(vol: np.ndarray, out_path: Path):
    """Applies WL and saves the middle slice as PNG."""
    p1, p99 = np.percentile(vol, [1, 99])
    window = float(p99 - p1)
    level = float((p99 + p1) / 2.0)

    slice_u8 = apply_wl(middle_slice(vol), window, level)
    Image.fromarray(slice_u8).save(out_path)


def paths_img_mask() -> tuple[list , list] :
    print(f"Carpeta: {NPY_FOLDER}\n")
    list_mask = []
    list_img = []
    for filename in list_files(NPY_FOLDER):
        if "_segmentation" in filename:
            list_mask.append(NPY_FOLDER+"/"+filename)
        else:
            list_img.append(NPY_FOLDER+"/"+filename)
    return list_img , list_mask
    

def convert_mask_png(list_mask: list[str]):
    for mask_path in list_mask:
        npy_path = Path(mask_path)
        vol = np.load(npy_path)
        assert vol.ndim == 3, f"Expected 3D mask volume, got {vol.shape}"
        out_path = MASK_OUT_DIR / (npy_path.stem + "_middle.png")
        save_png(vol, out_path)


def convert_img_png(list_img: list[str]):
    for img_path in list_img:
        npy_path = Path(img_path)
        vol = np.load(npy_path)
        assert vol.ndim == 3, f"Expected 3D image volume, got {vol.shape}"
        out_path = IMG_OUT_DIR / (npy_path.stem + "_middle.png")
        save_png(vol, out_path)


if __name__ == '__main__':
    imgs, masks = paths_img_mask()
    print(f"Found {len(imgs)} image volumes and {len(masks)} mask volumes.\n")

    if imgs:
        print("Converting image volumes...")
        convert_img_png(imgs)

    if masks:
        print("Converting mask volumes...")
        convert_mask_png(masks)

    print("\nAll middle slices exported to:")
    print(f"   - Images: {IMG_OUT_DIR}")
    print(f"   - Masks:  {MASK_OUT_DIR}")
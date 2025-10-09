import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button

# -----------------------------
# Config
# -----------------------------
"""
change if needed
"""
NPY_PATH = Path("/home/ivan/Downloads/ss_rust_mhd/out/npy/Case00.npy")
JSON_PATH = Path("/home/ivan/Downloads/ss_rust_mhd/out/meta/Case00_meta.npy")    


# -----------------------------
# Load volume and metadata
# -----------------------------
vol = np.load(NPY_PATH)
assert vol.ndim == 3, f"Expected 3D volume, got shape {vol.shape}"


# print("shape:", vol.shape, "dtype:", vol.dtype)
# print("min/max:", float(vol.min()), float(vol.max()))
# p = np.percentile(vol, [0, 1, 50, 99, 100])
# print("percentiles [0,1,50,99,100]:", p)

# # ¿parece máscara?
# u = np.unique(vol)
# print("unique count:", u.size, "first uniques:", u[:10])

# Output
# shape: (47, 512, 512) dtype: float32
# min/max: 0.0 12435.0
# percentiles [0,1,50,99,100]: [    0.    15.   141.  1279. 12435.]
# unique count: 5764 first uniques: [0. 1. 2. 3. 4. 5. 6. 7. 8. 9.]

# shape: (47, 512, 512)
# min/max: 0–12435
# percentiles: 1 % = 15 , 99 % = 1279
# unique count: 5764


meta = {}
if JSON_PATH.exists():
    with open(JSON_PATH) as f:
        meta = json.load(f)

# expected order (sz, sy, sx) matching (Z,Y,X)
spacing = meta.get("spacing", [1.0, 1.0, 1.0]) 
sz, sy, sx = spacing


# Robust initial window/level from percentiles
p1, p50, p99 = np.percentile(vol, [1, 50, 99])
window_init = float(p99 - p1)
level_init  = float((p99 + p1) / 2.0)


# Initial indices
z_idx = vol.shape[0] // 2
y_idx = vol.shape[1] // 2
x_idx = vol.shape[2] // 2

def apply_wl(arr, window, level):
    lo = level - window/2.0
    hi = level + window/2.0
    arr = np.clip((arr - lo) * 255.0 / max(hi - lo, 1e-6), 0, 255)
    return arr.astype(np.uint8)

def wl_volume(window, level):
    return apply_wl(vol, window, level)

# -----------------------------
# Figure layout
# -----------------------------
plt.close("all")
fig = plt.figure(figsize=(11, 9))
plt.subplots_adjust(left=0.06, right=0.94, top=0.95, bottom=0.20, hspace=0.18)

# 3 axes for images
ax_axial    = fig.add_subplot(2, 2, 1)  # Z fixed -> (Y,X)
ax_sagittal = fig.add_subplot(2, 2, 2)  # X fixed -> (Z,Y) -> transpose to (Y,Z)
ax_coronal  = fig.add_subplot(2, 2, 3)  # Y fixed -> (Z,X) -> transpose to (X,Z)


# Slider axes
ax_slider_z = plt.axes([0.06, 0.14, 0.40, 0.03])
ax_slider_y = plt.axes([0.06, 0.10, 0.40, 0.03])
ax_slider_x = plt.axes([0.06, 0.06, 0.40, 0.03])

ax_slider_w = plt.axes([0.58, 0.14, 0.36, 0.03])
ax_slider_l = plt.axes([0.58, 0.10, 0.36, 0.03])
ax_btn_auto = plt.axes([0.58, 0.055, 0.15, 0.045])
ax_btn_reset= plt.axes([0.78, 0.055, 0.16, 0.045])


# Build initial 8-bit volume for display
vol8 = wl_volume(window_init, level_init)

# Extents to honor spacing (in mm)
def extent_axial(img):    # (Y,X)
    h, w = img.shape
    return [0, w*sx, 0, h*sy]

def extent_sagittal(img): # after .T => (Y,Z)
    h, w = img.shape
    return [0, w*sz, 0, h*sy]

def extent_coronal(img):  # after .T => (X,Z)
    h, w = img.shape
    return [0, w*sz, 0, h*sx]


# Initial renders (use origin='lower' to align with physical intuition)
im_axial = ax_axial.imshow(
    vol8[z_idx], cmap="gray", origin="lower", interpolation="nearest",
    extent=extent_axial(vol8[z_idx])
)
ax_axial.set_title(f"Axial Z={z_idx}/{vol.shape[0]-1}  spacing (sy={sy:.3g}, sx={sx:.3g})")
ax_axial.set_xlabel("X [mm]"); ax_axial.set_ylabel("Y [mm]"); ax_axial.set_aspect('equal')

sag = vol8[:, :, x_idx].T
im_sagittal = ax_sagittal.imshow(
    sag, cmap="gray", origin="lower", interpolation="nearest",
    extent=extent_sagittal(sag)
)
ax_sagittal.set_title(f"Sagittal X={x_idx}/{vol.shape[2]-1}  spacing (sz={sz:.3g}, sy={sy:.3g})")
ax_sagittal.set_xlabel("Z [mm]"); ax_sagittal.set_ylabel("Y [mm]"); ax_sagittal.set_aspect('equal')

cor = vol8[:, y_idx, :].T
im_coronal = ax_coronal.imshow(
    cor, cmap="gray", origin="lower", interpolation="nearest",
    extent=extent_coronal(cor)
)
ax_coronal.set_title(f"Coronal Y={y_idx}/{vol.shape[1]-1}  spacing (sz={sz:.3g}, sx={sx:.3g})")
ax_coronal.set_xlabel("Z [mm]"); ax_coronal.set_ylabel("X [mm]"); ax_coronal.set_aspect('equal')

# Sliders for indices
slider_z = Slider(ax_slider_z, "Z", 0, vol.shape[0]-1, valinit=z_idx, valstep=1)
slider_y = Slider(ax_slider_y, "Y", 0, vol.shape[1]-1, valinit=y_idx, valstep=1)
slider_x = Slider(ax_slider_x, "X", 0, vol.shape[2]-1, valinit=x_idx, valstep=1)

# Sliders for window/level
# window must be > 0; give a broad range starting from small to big
w_min = 1.0
w_max = max(float(p99 - p1)*4.0, 256.0)
l_min = float(p1) - window_init
l_max = float(p99) + window_init
slider_w = Slider(ax_slider_w, "Window", w_min, w_max, valinit=window_init, valstep=1.0)
slider_l = Slider(ax_slider_l, "Level",  l_min, l_max, valinit=level_init,  valstep=1.0)

btn_auto  = Button(ax_btn_auto,  "Auto (p1–p99)")
btn_reset = Button(ax_btn_reset, "Reset WL")

def refresh_images():
    z = int(slider_z.val)
    y = int(slider_y.val)
    x = int(slider_x.val)
    # recompute 8-bit using current WL
    w = float(slider_w.val)
    l = float(slider_l.val)
    v8 = wl_volume(w, l)

    # Axial
    sl = v8[z]
    im_axial.set_data(sl)
    im_axial.set_extent(extent_axial(sl))
    ax_axial.set_title(f"Axial Z={z}/{vol.shape[0]-1}  spacing (sy={sy:.3g}, sx={sx:.3g})")

    # Sagittal (transpose)
    sl = v8[:, :, x].T
    im_sagittal.set_data(sl)
    im_sagittal.set_extent(extent_sagittal(sl))
    ax_sagittal.set_title(f"Sagittal X={x}/{vol.shape[2]-1}  spacing (sz={sz:.3g}, sy={sy:.3g})")

    # Coronal (transpose)
    sl = v8[:, y, :].T
    im_coronal.set_data(sl)
    im_coronal.set_extent(extent_coronal(sl))
    ax_coronal.set_title(f"Coronal Y={y}/{vol.shape[1]-1}  spacing (sz={sz:.3g}, sx={sx:.3g})")

    fig.canvas.draw_idle()

def on_index_change(_):
    refresh_images()

def on_wl_change(_):
    refresh_images()

def do_auto(_):
    slider_w.set_val(float(p99 - p1))
    slider_l.set_val(float((p99 + p1) / 2.0))

def do_reset(_):
    slider_w.set_val(window_init)
    slider_l.set_val(level_init)

slider_z.on_changed(on_index_change)
slider_y.on_changed(on_index_change)
slider_x.on_changed(on_index_change)
slider_w.on_changed(on_wl_change)
slider_l.on_changed(on_wl_change)
btn_auto.on_clicked(do_auto)
btn_reset.on_clicked(do_reset)

plt.suptitle(f"Orthogonal Viewer – shape(Z,Y,X)={vol.shape}", y=0.985)
plt.show()
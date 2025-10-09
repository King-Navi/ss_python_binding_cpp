import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

"""

# Sagittal (X fijo)
x = vol.shape[2] // 2
plt.imshow(vol[:, :, x], cmap="gray")   # (Z, Y)
plt.title("Sagittal view")
plt.show()

# Coronal (Y fijo)
y = vol.shape[1] // 2
plt.imshow(vol[:, y, :], cmap="gray")   # (Z, X)
plt.title("Coronal view")
plt.show()

"""
TEST_NPY="/home/ivan/Downloads/ss_rust_mhd/out/npy/Case00.npy"
TEST_JSON="/home/ivan/Downloads/ss_rust_mhd/out/meta/Case00_meta.json"

vol = np.load(TEST_NPY)
with open(TEST_JSON) as f:
    meta = json.load(f)

print("shape:", vol.shape)

# Initial slice index
z = vol.shape[0] // 2

fig, ax = plt.subplots()
plt.subplots_adjust(bottom=0.25)

vmin, vmax = np.percentile(vol, [1, 99])
img = ax.imshow(vol[z], cmap="gray", vmin=vmin, vmax=vmax)
ax.set_title(f"Axial slice {z}/{vol.shape[0]}")

# Slider
ax_slider = plt.axes([0.2, 0.1, 0.6, 0.03])
slider = Slider(ax_slider, "Z", 0, vol.shape[0]-1, valinit=z, valstep=1)

def update(val):
    z = int(slider.val)
    img.set_data(vol[z])
    ax.set_title(f"Axial slice {z}/{vol.shape[0]}")
    fig.canvas.draw_idle()

slider.on_changed(update)
plt.show()
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

TEST_NPY="/home/ivan/Downloads/rust_cli_mhd/volume.npy"
TEST_JSON="/home/ivan/Downloads/rust_cli_mhd/volume.json"


vol = np.load(TEST_NPY)

vmin, vmax = np.percentile(vol, [1, 99])
fig, ax = plt.subplots()
img = ax.imshow(vol[0], cmap="gray", vmin=vmin, vmax=vmax)
ax.axis("off")

def update(z):
    img.set_data(vol[z])
    ax.set_title(f"Slice {z}/{vol.shape[0]}")
    return [img]

ani = FuncAnimation(fig, update, frames=range(vol.shape[0]), interval=50, blit=True)
plt.show()

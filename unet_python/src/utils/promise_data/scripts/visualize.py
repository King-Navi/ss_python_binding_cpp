import json
import numpy as np
import matplotlib.pyplot as plt


TEST_NPY="/home/ivan/Downloads/ss_rust_mhd/out/npy/Case00.npy"
TEST_JSON="/home/ivan/Downloads/ss_rust_mhd/out/meta/Case00_meta.json"

vol = np.load(TEST_NPY)        
with open(TEST_JSON) as f:
    meta = json.load(f)

print("shape:", vol.shape, "spacing:", meta.get("spacing"), "order:", meta["dim_order"])

z = vol.shape[0] // 2
img = vol[z]

vmin, vmax = np.percentile(vol, [1, 99])
plt.imshow(np.clip(img, vmin, vmax), cmap="gray", vmin=vmin, vmax=vmax)
plt.title(f"Axial z={z}")
plt.axis("off")
plt.show()

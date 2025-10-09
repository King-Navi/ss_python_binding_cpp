import torch
from PIL import Image
import numpy as np
import torchvision.transforms as T

model = torch.hub.load("DengPingFan/PraNet", "PraNet", pretrained=True)
model.eval()

# Cargar imagen de colonoscopía
img = Image.open("/home/ivan/Documents/UV/SS/ss_python_binding_cpp/unet_python/src/tests/100H0050.jpg").convert("RGB")
tfm = T.Compose([T.Resize((352, 352)), T.ToTensor()])
x = tfm(img).unsqueeze(0)

# Inferencia
with torch.no_grad():
    pred = model(x)[0]

mask = (torch.sigmoid(pred) > 0.5).cpu().numpy().squeeze()

Image.fromarray((mask * 255).astype(np.uint8)).save("polipo_mask.png")

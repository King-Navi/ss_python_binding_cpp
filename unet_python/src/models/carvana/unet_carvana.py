import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import torchvision.transforms as T

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
net = torch.hub.load('milesial/Pytorch-UNet', 'unet_carvana', pretrained=True, scale=0.5)
net.eval().to(device)


def preprocess_image(image_path, size=(512, 512)):
    img = Image.open(image_path).convert('RGB')
    tfm = T.Compose([
        T.Resize(size),
        T.ToTensor(),
    ])
    x = tfm(img).unsqueeze(0)
    return img, x


def postprocess_mask(logits: torch.Tensor):
    """
    pred: tensor con forma [B, C, H, W]
    Devuelve: máscara binaria numpy con forma [H, W] (0/1)
    """
    # print("logits shape:", tuple(logits.shape))

    if logits.dim() != 4:
        raise ValueError(f"Se esperaba [B,C,H,W], recibido {tuple(logits.shape)}")

    # quitar batch si B==1
    if logits.size(0) == 1:
        logits = logits[0]         # -> [C,H,W]
    else:
        # Si tienes batch>1, procesa cada elemento aparte (no tratado aquí)
        raise ValueError("Este ejemplo asume batch=1.")

    C = logits.size(0)
    if C == 1:
        prob = torch.sigmoid(logits[0])        # [H,W]
    elif C == 2:
        prob = torch.softmax(logits, dim=0)[1] # canal de la clase "car"
    else:
        raise ValueError(f"Se esperaban 1 o 2 canales, recibido C={C}")

    mask = (prob > 0.5).to(torch.uint8).cpu().numpy()  # [H,W]
    return mask

image_path = "/home/ivan/Documents/UV/SS/ss_python_binding_cpp/unet_python/src/models/carvana/Carro.jpg"
orig_img, x = preprocess_image(image_path)
x = x.to(device)

with torch.no_grad():
    logits = net(x)  


mask = postprocess_mask(logits)


plt.figure(figsize=(10,5))
plt.subplot(1,2,1); plt.title("Imagen original"); plt.imshow(orig_img); plt.axis("off")
plt.subplot(1,2,2); plt.title("Máscara segmentada"); plt.imshow(mask, cmap="gray"); plt.axis("off")
plt.tight_layout()
plt.savefig("resultado_visual.png")
# -------- 6) Guardados opcionales
# máscara binaria
Image.fromarray((mask*255).astype(np.uint8)).save("mascara_resultado.png")

# overlay (rojo donde hay máscara)
overlay = np.array(orig_img.resize(mask.shape[::-1])).copy()
overlay[mask == 1] = [255, 0, 0]
Image.fromarray(overlay).save("overlay_resultado.png")
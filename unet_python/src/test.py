import os
import torch
import cv2
import numpy as np
from models.UNet import UNet
from models.data import IMAGE_SHAPE

ROOT = os.path.dirname(os.path.abspath(__file__))
ckpt_path = os.path.join(ROOT, "..", "checkpoints_3060_12", "unet_best.pt")
ckpt_path = os.path.abspath(ckpt_path)

device = "cuda" if torch.cuda.is_available() else "cpu"

# MISMOS hiperparámetros en entrenamiento
model = UNet(in_channels=3, out_channels=1, base_kernels=32).to(device)
model.load_state_dict(torch.load(ckpt_path, map_location=device))
model.eval()

def preprocess_image(img_path, resize_shape=IMAGE_SHAPE):
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h0, w0 = img.shape[:2]
    
    img_resized = cv2.resize(img, resize_shape, interpolation=cv2.INTER_LINEAR)

    x = torch.from_numpy(img_resized).permute(2,0,1).float() / 255.0
    x = x.unsqueeze(0)
    return x, (h0, w0)

@torch.no_grad()
def predict_mask(model, img_path, threshold=0.5):
    model.eval()
    x, (h0, w0) = preprocess_image(img_path)
    x = x.to(device)

    logits = model(x)
    
    prob = torch.sigmoid(logits)[0,0].cpu().numpy()
    
    mask = (prob > threshold).astype(np.uint8)
    mask_up = cv2.resize(mask, (w0, h0), interpolation=cv2.INTER_NEAREST)
    return mask_up

if __name__ == '__main__':

    mask = predict_mask(model, "src/tests/100H0050.jpg")
    cv2.imwrite("src/tests/100H0050_pred.png", mask*255) 
    mask = predict_mask(model, "src/tests/100S0001.jpg")
    cv2.imwrite("src/tests/100S0001_pred.png", mask*255) 
    mask = predict_mask(model, "src/tests/100S0003.jpg")
    cv2.imwrite("src/tests/100S0003_pred.png", mask*255) 
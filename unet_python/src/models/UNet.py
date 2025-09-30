import torch
import torch.nn as nn
from torchvision import models
from torch.nn.functional import relu
import torch.nn.functional as F

class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, base_kernels=64):
        super().__init__()

        # Encoder
        self.enc1_conv1 = nn.Conv2d(in_channels, base_kernels, 3, padding=1)
        self.enc1_conv2 = nn.Conv2d(base_kernels, base_kernels, 3, padding=1)
        self.enc1_pool  = nn.MaxPool2d(2)

        self.enc2_conv1 = nn.Conv2d(base_kernels, base_kernels*2, 3, padding=1)
        self.enc2_conv2 = nn.Conv2d(base_kernels*2, base_kernels*2, 3, padding=1)
        self.enc2_pool  = nn.MaxPool2d(2)

        self.enc3_conv1 = nn.Conv2d(base_kernels*2, base_kernels*4, 3, padding=1)
        self.enc3_conv2 = nn.Conv2d(base_kernels*4, base_kernels*4, 3, padding=1)
        self.enc2_pool  = nn.MaxPool2d(2)

        self.enc4_conv1 = nn.Conv2d(base_kernels*4, base_kernels*8, 3, padding=1)
        self.enc4_conv2 = nn.Conv2d(base_kernels*8, base_kernels*8, 3, padding=1)
        self.enc4_pool  = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck_conv1  = nn.Conv2d(base_kernels*8, base_kernels*16, 3, padding=1)
        self.bottleneck_conv2  = nn.Conv2d(base_kernels*16, base_kernels*16, 3, padding=1)

        # Decoder
        self.up4  = nn.ConvTranspose2d(base_kernels*16, base_kernels*8, 2, 2)
        self.dec4_conv1 = nn.Conv2d(base_kernels*16, base_kernels*8, 3, padding=1)
        self.dec4_conv2 = nn.Conv2d(base_kernels*8,  base_kernels*8, 3, padding=1)

        self.up3  = nn.ConvTranspose2d(base_kernels*8, base_kernels*4, 2, 2)
        self.dec3_conv1 = nn.Conv2d(base_kernels*8, base_kernels*4, 3, padding=1)
        self.dec3_conv2 = nn.Conv2d(base_kernels*4, base_kernels*4, 3, padding=1)

        self.up2 = nn.ConvTranspose2d(base_kernels*4, base_kernels*2, 2, 2)
        self.dec2_conv1 = nn.Conv2d(base_kernels*4, base_kernels*2, 3, padding=1)
        self.dec2_conv2 = nn.Conv2d(base_kernels*2, base_kernels*2, 3, padding=1)

        self.up1  = nn.ConvTranspose2d(base_kernels*2, base_kernels, 2, 2)
        self.dec1_conv1 = nn.Conv2d(base_kernels*2, base_kernels, 3, padding=1)
        self.dec1_conv2 = nn.Conv2d(base_kernels,    base_kernels, 3, padding=1)

        self.out = nn.Conv2d(base_kernels, out_channels, 1)

    def forward(self, x):
        x1 = F.relu(self.enc1_conv1(x))
        x1 = F.relu(self.enc1_conv2(x1))
        p1 = self.enc1_pool(x1)
        
        x2 = F.relu(self.enc2_conv1(p1))
        x2 = F.relu(self.enc2_conv2(x2))
        p2 = self.enc2_pool(x2)
        
        x3 = F.relu(self.enc3_conv1(p2))
        x3 = F.relu(self.enc3_conv2(x3))
        p3 = self.enc2_pool(x3)
        
        x4 = F.relu(self.enc4_conv1(p3))
        x4 = F.relu(self.enc4_conv2(x4))
        p4 = self.enc4_pool(x4)

        # Bottleneck
        b  = F.relu(self.bottleneck_conv1(p4));  
        b  = F.relu(self.bottleneck_conv2(b))

        y  = self.up4(b)
        y = torch.cat([y, x4], 1)
        y = F.relu(self.dec4_conv1(y)); 
        y = F.relu(self.dec4_conv2(y))
        
        y  = self.up3(y)
        y = torch.cat([y, x3], 1)
        y = F.relu(self.dec3_conv1(y)); 
        y = F.relu(self.dec3_conv2(y))
        
        y  = self.up2(y)
        y = torch.cat([y, x2], 1)
        y = F.relu(self.dec2_conv1(y))
        y = F.relu(self.dec2_conv2(y))
        
        y  = self.up1(y)
        y = torch.cat([y, x1], 1)
        y = F.relu(self.dec1_conv1(y))
        y = F.relu(self.dec1_conv2(y))

        return self.out(y)

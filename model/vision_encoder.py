# model/vision_encoder.py
import torch
import torch.nn as nn

class Simple3DEncoder(nn.Module):
    def __init__(self, in_channels=1, embed_dim=768):
        super().__init__()
        
        self.conv = nn.Sequential(
            nn.Conv3d(in_channels, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv3d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d((4, 4, 4))
        )
        
        self.fc = nn.Linear(64 * 4 * 4 * 4, embed_dim)

    def forward(self, x):
        x = self.conv(x)
        x = x.flatten(1)
        return self.fc(x)
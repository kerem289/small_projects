import torch
import torch.nn as nn

"""
conv = nn.Conv2d(in_channels=64, out_channels=32, kernel_size=3, padding=1, groups=2)
out = conv(x)  # Shape: (2, 32, 32, 32)
"""

"""
gives out same output width and height but does more inferenece
"""
class SplitConvBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_dim//2, out_dim, kernel_size=3, padding=1) # Out size: out_dim x h x w
        self.conv2 = nn.Conv2d(in_dim//2, out_dim, kernel_size=5, padding=2)

    def forward(self, x):
        x1, x2 = torch.chunk(x, 2, dim=1)
        
        out1 = self.conv1(x1)
        out2 = self.conv2(x2)
        # torch.cat([out1, out2], dim=1) or out1 + out2 ??? both do different things
        return out1 + out2
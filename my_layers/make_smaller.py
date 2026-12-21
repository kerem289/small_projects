import math
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

class conv_add(nn.Module):
    def __init__(self, dimensions: list[int], channels: int):
        super().__init__()
        self.kernels = nn.ParameterList()
        self.biases = nn.ParameterList()

        for i in range(0, len(dimensions), 2):
            w, h = dimensions[i], dimensions[i + 1]
            fan_in = w * h * channels
            weight = torch.randn(1, channels, h, w) * math.sqrt(2.0 / fan_in)
            self.kernels.append(nn.Parameter(weight))
            self.biases.append(nn.Parameter(torch.zeros(1)))

    def forward(self, x: torch.Tensor):
        _, _, h, w = x.shape
        out = torch.zeros_like(x)
        
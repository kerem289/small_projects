import torch
import torch.nn as nn

class cosa(nn.Module):
    def __init__(self, alpha=0.1):
        super().__init__()

        self.alpha = nn.Parameter(torch.tensor(alpha))

    def forward(self, x):
        return x - self.alpha * torch.cos(x)
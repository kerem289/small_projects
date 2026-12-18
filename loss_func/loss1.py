import torch
import torch.nn as nn
import math
import torch.nn.functional as F

class RangeLoss(nn.Module):
    def __init__(self, lower_bound: float = 0.0, higher_bound: float = 1.0):
        super().__init__()

        self.range = higher_bound - lower_bound

    def forward(self, pred: torch.Tensor, target: torch.Tensor):
        return torch.mean((torch.square(pred - target))/(self.range**2))

class MSEmulti(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred: torch.Tensor, target: torch.Tensor):
        target_one_hot = F.one_hot(target, num_classes=pred.size(1)).float()
        return torch.mean(torch.square(pred - target_one_hot))

class CrossEntroty(nn.Module):
    def __init__(self, eps: float = 1e-7):
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = torch.clamp(pred, self.eps, 1.0 - self.eps)
        return -torch.mean(target * torch.log(pred) + (1.0 - target) * torch.log(1.0 - pred))
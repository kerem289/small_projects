import math
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


class resize_infer(nn.Module):
    def __init__(self, groups: list[int], channels: int):
        super().__init__()

        self.kernels = nn.ParameterList()
        self.biases = nn.ParameterList()

        for i in range(groups[-1]):
           pass
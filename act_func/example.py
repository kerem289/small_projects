import torch

def my_leaky_relu(x: torch.Tensor, alpha: float = 0.01) -> torch.Tensor:
    return torch.where(x > 0, x, alpha * x)

def my_cos_activation(x: torch.Tensor) -> torch.Tensor:
    return x * torch.cos(x)

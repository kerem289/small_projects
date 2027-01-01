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

class MinimizeLayers(nn.Module):
    def __init__(self, base_loss):
        super().__init__()

        self.base_loss = base_loss
        self.eps = 0
        self.max_eps = 0.25 # ? dynamically change this

    def calculate_c_loss(self, model, current_epoch):
        if current_epoch <= model.wait_until or current_epoch >= model.train_until:
            self.eps = 0.0
            return torch.tensor(0.0, device=next(model.parameters()).device)
        else:
            progress = min(1,(current_epoch - model.wait_until) / (model.train_until - model.wait_until))
            self.eps = self.max_eps * progress
            all_gates = []
            for module in model.modules():
                if module.__class__.__name__ == "scalable_conv" and not module.deploy:
                    soft_gate = module.current_attention
                    all_gates.append(soft_gate.to(device=next(model.parameters()).device))
            if not all_gates:
                return torch.tensor(0.0, device=next(model.parameters()).device)

            mean_gate_val = torch.mean(torch.cat([g.flatten() for g in all_gates]))
            return self.eps * mean_gate_val

    def forward(self, pred: torch.Tensor, target: torch.Tensor, model, current_epoch) -> torch.Tensor:
        return self.base_loss(pred, target) + self.calculate_c_loss(model, current_epoch)
import torch.nn as nn
import torch

class Zero(nn.Module):
    def forward(self, x):
        return 0

class infer_block(nn.Module): # you can condense this into a single block. Work on that after training (pruning)
    def __init__(self, in_dim: int, out_dim: int, act_func=nn.LeakyReLU, include_res = False):
        super().__init__()

        self.conv1 = nn.Conv2d(in_dim, out_dim, kernel_size=3, padding=1, stride=1, bias=False)
        self.conv2 = nn.Conv2d(in_dim, out_dim, kernel_size=5, padding=2, stride=1, bias=False)

        self.act_f = act_func()
        self.bn1 = nn.BatchNorm2d(out_dim)
        self.bn2 = nn.BatchNorm2d(out_dim)

        if not include_res:
            self.residual = Zero()
        elif in_dim != out_dim:
            self.residual = nn.Sequential(
                nn.Conv2d(in_dim, out_dim, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(out_dim),
            )
        else:
            self.residual = nn.Identity()
    
    def forward(self, x):
        out = self.bn1(self.conv1(x)) + self.bn2(self.conv2(x))
        return self.act_f(out + self.residual(x))


class conv_block(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, kernel_s: int = 3):
        super().__init__()

        self.conv = nn.Conv2d(in_dim, out_dim, kernel_size=kernel_s, padding=1, stride=1, bias=False)
        self.bn = nn.BatchNorm2d(out_dim)
        self.activation = nn.ReLU()
    
    def forward(self, x):
        return self.activation(self.bn(self.conv(x)))

class resize_block(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()

        self.conv = nn.Conv2d(in_dim, out_dim, kernel_size=1, padding=0, stride=1, bias=False)
        self.bn = nn.BatchNorm2d(out_dim)
        self.activation = nn.ReLU()
    
    def forward(self, x):
        return self.activation(self.bn(self.conv(x)))

"""
class depth_infer(nn.Module):
    # 
    def __init__(self, in_dim: int, mid_dim_3: int, out_dim_3: int, act_func=nn.LeakyReLU, dropout = 0.0, include_res = False):
        super().__init__()


        self.branch1 = nn.Sequential(
            conv_block(in_dim, mid_dim_3, kernel_s=1),
            conv_block(mid_dim_3, mid_dim_3, kernel_s=3),
            conv_block(mid_dim_3, out_dim_3, kernel_s=1)
        )

        self.branch2  nn.Sequential(

        )
        
        

        if not include_res:
            self.residual = Zero()
        else
            self.residual = nn.Sequential(
                nn.Conv2d(in_dim, out_dim, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(out_dim),
            )
        else:
            self.residual = nn.Identity()
    
    def forward(self, x):
        out = self.bn1(self.conv1(x)) + self.bn2(self.conv2(x))
        return self.act_f(out + self.residual(x))
"""
class PerPixelChannelMix(nn.Module):
    def __init__(self, in_channels: int, height: int, width: int, bias: bool = True):
        super().__init__()
        init = torch.full((1, in_channels, height, width), 1.0 / in_channels)
        init += 0.01 * torch.randn_like(init)
        self.weight = nn.Parameter(init)
        self.bias = nn.Parameter(torch.zeros(1, 1, height, width)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W) -> out: (B, 1, H, W)
        out = (x * self.weight).sum(dim=1, keepdim=True)
        if self.bias is not None:
            out = out + self.bias
        return out


class small_res(nn.Module):
    def __init__(self, in_dim: int, mid_dim:int, out_dim: int, act_func=nn.LeakyReLU):
        super().__init__()

        self.resize1 = resize_block(in_dim, mid_dim)
        self.conv = conv_block(mid_dim, mid_dim, kernel_s=3)
        self.resize2 = nn.Sequential(
            nn.Conv2d(mid_dim, out_dim, kernel_size=1, padding=0, stride=1, bias=False),
            nn.BatchNorm2d(out_dim)
        )

        self.activation = act_func()

        self.shortcut = nn.Identity()
        if in_dim != out_dim:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_dim, out_dim, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(out_dim),  # Normalize only the projection shortcut
            )

    def forward(self, x):
        residual = x
        x = self.resize1(x)
        x = self.conv(x)
        x = self.resize2(x)
        return self.activation(self.shortcut(residual) + x)
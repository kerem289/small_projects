import torch.nn as nn
import torch
import torch.nn.functional as F
class Zero(nn.Module):
    def forward(self, x):
        return 0

class infer_block(nn.Module): # you can merge this into a single block. Work on that after training (pruning)
    def __init__(self, in_dim: int, out_dim: int, act_func=nn.ReLU):
        super().__init__()

        self.conv1 = nn.Conv2d(in_dim, out_dim, kernel_size=3, padding=1, stride=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_dim)

        self.conv2 = nn.Conv2d(in_dim, out_dim, kernel_size=1, stride=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_dim)

        self.act_f = act_func()
    
    def forward(self, x):
        out = self.bn1(self.conv1(x)) + self.bn2(self.conv2(x))
        return self.act_f(out)

    def get_equivalent(self):
        pass


class fuse_infer_block(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, deploy = False, act_func=nn.ReLU):
        super().__init__()

        # [out_dim, in_dim, kernel_height, kernel_width]
        # [out_dim]

        self.deploy = deploy

        if self.deploy:
            self.fused_conv = nn.Conv2d(in_dim, out_dim, kernel_size=3, padding=1, stride=1, bias=True)
        else:
            self.conv1 = nn.Conv2d(in_dim, out_dim, kernel_size=3, padding=1, stride=1, bias=False)
            self.bn1 = nn.BatchNorm2d(out_dim)

            self.conv2 = nn.Conv2d(in_dim, out_dim, kernel_size=1, stride=1, bias=False)
            self.bn2 = nn.BatchNorm2d(out_dim)

        self.act_f = act_func()
    
    def forward(self, x):
        if self.deploy:
            return self.act_f(self.fused_conv(x))
        else:
            out = self.bn1(self.conv1(x)) + self.bn2(self.conv2(x))
            return self.act_f(out)        

    def pad_weights(self, weight, kernel_size=3):
        h, w = weight.shape[-2], weight.shape[-1]
        pad_h = max(0, kernel_size - h)
        pad_w = max(0, kernel_size - w)

        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left

        # bias = [out_dim, 1, 1, 1]
        # weight = [out_dim, in_dim, kernel_in, kernel_in]


        return F.pad(weight, (pad_left, pad_right, pad_top, pad_bottom), mode='constant', value=0)

    def _fuse_bn_tensor(self, conv, bn):
        std = (bn.running_var + bn.eps).sqrt()
        t = (bn.weight / std).reshape(-1, 1, 1, 1)
        return conv.weight * t, bn.bias - bn.running_mean * bn.weight / std

    def get_equivalent_kernel_bias(self):
        k_1, b_1 = self._fuse_bn_tensor(self.conv1, self.bn1)
        k_2, b_2 = self._fuse_bn_tensor(self.conv2, self.bn2)
        kernel_1 = self.pad_weights(k_1, 3)
        kernel_2 = self.pad_weights(k_2, 3)

        return kernel_1 + kernel_2, b_1 + b_2

    def get_equivalent(self):
        if self.deploy:
            return
        self.deploy = True
        deploy_k, deploy_b = self.get_equivalent_kernel_bias()
        self.fused_conv = nn.Conv2d(self.conv1.in_channels, self.conv1.out_channels, kernel_size=3, padding=1, stride=1, bias=True).to(deploy_k.device, dtype=deploy_k.dtype)
        self.fused_conv.weight.data.copy_(deploy_k)
        self.fused_conv.bias.data.copy_(deploy_b)
        del self.conv1, self.conv2, self.bn1, self.bn2
        self.deploy = True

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
    def __init__(self, in_dim: int, mid_dim:int, out_dim: int, act_func=nn.ReLU):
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
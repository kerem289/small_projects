import torch.nn as nn
import torch
import torch.nn.functional as F
import math

"""

!!!!! instead of strict 1 and 0, have 0 and others (max = 1), then fuse others into conv layer (can do without losing accuracy)
!!!!! during training, force some of the layers being 0
this can cause batch norm to have 100 and attention have 0.01, counter that by adding additional loss

"""
class scalable_conv(nn.Module):
    def __init__(self, in_dim, out_dim, wait_until=30, train_until=120, max_epoch = 130, deploy=False):
        super().__init__()
        self.deploy = deploy

        # ! dynamically calculate scaling_param when initialized

        if self.deploy:
            self.fused_conv = nn.Conv2d(in_dim, out_dim, kernel_size=3, padding=1, stride=1, bias=True)
        else:
            self.conv1 = nn.Conv2d(in_dim, out_dim, kernel_size=3, padding=1, stride=1, bias=False)
            self.bn1 = nn.BatchNorm2d(out_dim)

            self.conv2 = nn.Conv2d(in_dim, out_dim, kernel_size=1, stride=1, bias=False)
            self.bn2 = nn.BatchNorm2d(out_dim)

        self.sigmoid = nn.Sigmoid()
        self.activation = nn.ReLU()

        self.register_buffer("active_layers", torch.ones(1, out_dim, 1, 1))

        self.train_until = train_until
        self.max_epoch = max_epoch
        self.wait_until = wait_until

        self.total_attention_epochs = max(1, train_until - wait_until) # (b)
        self.target_scale = 9.0 # ? decide this at beginning (a), do not increase this until self.eps in loss reaches max
        self.base = 1.6 # ? decide this at beginning (c)

        self.k = (self.target_scale - 1) / (self.base - 1)

        self.scale = 1 # ! must go up down then up again (do it)
        self.c = nn.Parameter(torch.ones(out_dim) - 0.4)
        
        self.current_epoch = 1
        self.current_attention = torch.ones(out_dim) - 0.4

    def update_scale(self):
        if self.current_epoch <= self.wait_until or self.deploy: # ? remove self.current_epoch <= self.wait_until
            return
        if self.current_epoch >= self.train_until:
            return
        #self.scale += min(0.5 + self.scale, 100)
        #self.scale = min(math.pow(self.scaling_param, self.current_epoch - self.wait_until), 10000.0)
        #self.scale = min(self.init_scale * (self.scaling_param ** (self.current_epoch - self.wait_until)), self.target_scale)
        self.scale = 1 + (self.k) * (self.base ** (min(self.current_epoch - self.wait_until, self.total_attention_epochs) / self.total_attention_epochs) - 1)

    def lock_attention(self):  # ! must be called
        with torch.no_grad():
            mask = torch.round(self.sigmoid(self.scale * self.c)).view(1, -1, 1, 1)
            self.active_layers.copy_(mask)

    def step_epoch(self):
        self.current_epoch += 1
        self.update_scale()

    def update_current_attention(self, sigmoid_result):
        self.current_attention = sigmoid_result

    def forward(self, x):
        if self.deploy:
            return self.activation(self.fused_conv(x)) * self.active_layers

        soft_gate = self.sigmoid(self.scale * self.c)
        self.update_current_attention(soft_gate)
        # STE
        # the network sees only 1s and 0s but pytorch tracks only soft_gate gradients
        if self.current_epoch > self.wait_until:
            hard_gate = torch.round(soft_gate)
            gate = soft_gate + (hard_gate - soft_gate).detach()
        else:
            gate = soft_gate
        
        out = self.bn1(self.conv1(x)) + self.bn2(self.conv2(x))
        out = self.activation(out)
        out = out * gate.view(1, -1, 1, 1)
        return out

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

    def remove_unused_channels(self, in_channels): # ! after fusion
        active_mask = self.active_layers.squeeze().bool()
        output_channels = int(torch.sum(active_mask).item())
        new_layer = nn.Conv2d(
            in_channels=in_channels,
            out_channels=output_channels,
            kernel_size=3,
            padding=1,
            stride=1,
            bias=True
        ).to(self.fused_conv.weight.device, dtype=self.fused_conv.weight.dtype)

        with torch.no_grad():
            # conv shape: [out_dim, in_dim, 3, 3], active mask is for out_dim
            pruned_weights = self.fused_conv.weight[active_mask, :in_channels]
            new_layer.weight.copy_(pruned_weights)

            if self.fused_conv.bias is not None:
                new_layer.bias.copy_(self.fused_conv.bias[active_mask])

        self.fused_conv = new_layer
        self.register_buffer("active_layers", torch.ones(1, output_channels, 1, 1).to(new_layer.weight.device))
        return output_channels




"""
class scalable_conv(nn.Module):
    def __init__(self, in_dim, out_dim, wait_until=30, train_until=120, max_epoch = 130, deploy=False):
        super().__init__()
        self.deploy = deploy

        # ! dynamically calculate scaling_param when initialized

        if self.deploy:
            self.fused_conv = nn.Conv2d(in_dim, out_dim, kernel_size=3, padding=1, stride=1, bias=True)
        else:
            self.conv1 = nn.Conv2d(in_dim, out_dim, kernel_size=3, padding=1, stride=1, bias=False)
            self.bn1 = nn.BatchNorm2d(out_dim)

            self.conv2 = nn.Conv2d(in_dim, out_dim, kernel_size=1, stride=1, bias=False)
            self.bn2 = nn.BatchNorm2d(out_dim)

        self.sigmoid = nn.Sigmoid()
        self.activation = nn.ReLU()

        self.register_buffer("active_layers", torch.ones(1, out_dim, 1, 1))

        self.train_until = train_until
        self.max_epoch = max_epoch
        self.wait_until = wait_until

        self.total_attention_epochs = max(1, train_until - wait_until) # (b)
        self.target_scale = 9.0 # ? decide this at beginning (a), do not increase this until self.eps in loss reaches max
        self.base = 1.6 # ? decide this at beginning (c)

        self.k = (self.target_scale - 1) / (self.base - 1)

        self.scale = 1 # ! must go up down then up again (do it)
        self.c = nn.Parameter(torch.ones(out_dim))
        
        self.current_epoch = 1
        self.current_attention = torch.ones(out_dim)

    def update_scale(self):
        if self.current_epoch <= self.wait_until or self.deploy: # ? remove self.current_epoch <= self.wait_until
            return
        if self.current_epoch >= self.train_until:
            return
        #self.scale += min(0.5 + self.scale, 100)
        #self.scale = min(math.pow(self.scaling_param, self.current_epoch - self.wait_until), 10000.0)
        #self.scale = min(self.init_scale * (self.scaling_param ** (self.current_epoch - self.wait_until)), self.target_scale)
        self.scale = 1 + (self.k) * (self.base ** (min(self.current_epoch - self.wait_until, self.total_attention_epochs) / self.total_attention_epochs) - 1)

    def lock_attention(self):  # ! must be called
        with torch.no_grad():
            mask = torch.round(self.sigmoid(self.scale * self.c)).view(1, -1, 1, 1)
            self.active_layers.copy_(mask)

    def step_epoch(self):
        self.current_epoch += 1
        self.update_scale()

    def update_current_attention(self, sigmoid_result):
        self.current_attention = sigmoid_result

    def forward(self, x):
        if self.deploy:
            return self.activation(self.fused_conv(x)) * self.active_layers

        soft_gate = self.sigmoid(self.scale * self.c)
        self.update_current_attention(soft_gate)
        # STE
        # the network sees only 1s and 0s but pytorch tracks only soft_gate gradients
        if self.current_epoch > self.wait_until:
            hard_gate = torch.round(soft_gate)
            gate = soft_gate + (hard_gate - soft_gate).detach()
        else:
            gate = soft_gate
        
        out = self.bn1(self.conv1(x)) + self.bn2(self.conv2(x))
        out = self.activation(out)
        out = out * gate.view(1, -1, 1, 1)
        return out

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
"""
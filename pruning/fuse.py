from torch.nn.utils.fusion import fuse_conv_bn_eval
import torch.nn as nn
import torch
from my_layers.inference import conv_block



def fuse_conv_block(model):
    for module in model.modules():
        if isinstance(module, conv_block):
            module.conv = fuse_conv_bn_eval(module.conv, module.bn)
            module.bn = nn.Identity()

def fuse_seq_block(model, layers_to_fuse):
    fused_model = torch.ao.quantization.fuse_modules(model, layers_to_fuse)
    return fused_model

"""
model.eval()  # Must be in eval mode first

layers_to_fuse = [
    ["conv1", "bn1"],
    ["conv2", "bn2"],
    ["conv3", "bn3"],
    ["conv4", "bn4"],
    ["conv5", "bn5"],
]

fused_model = torch.ao.quantization.fuse_modules(model, layers_to_fuse)
"""
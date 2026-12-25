import torch.nn as nn


class Zero(nn.Module):
    def forward(self, x):
        return 0
class infer_block(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, act_func=nn.LeakyReLU, include_res = False):
        super().__init__()

        self.conv1 = nn.Conv2d(in_dim, out_dim, kernel_size=1, padding=0, stride=1, bias=False)
        self.conv2 = nn.Conv2d(in_dim, out_dim, kernel_size=3, padding=1, stride=1, bias=False)
        self.conv3 = nn.Conv2d(in_dim, out_dim, kernel_size=5, padding=2, stride=1, bias=False)

        self.act_f = act_func()
        self.bn1 = nn.BatchNorm2d(out_dim)
        self.bn2 = nn.BatchNorm2d(out_dim)
        self.bn3 = nn.BatchNorm2d(out_dim)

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
        out = self.bn1(self.conv1(x)) + self.bn2(self.conv2(x)) + self.bn3(self.conv3(x))
        return self.act_f(out + self.residual(x))
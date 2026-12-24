import torch.nn as nn

class res_block(nn.Module):
    def __init__(self, in_dim: int, mid_dim: int, act_func=nn.LeakyReLU):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(in_dim, mid_dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(mid_dim),
            act_func(),
            nn.Conv2d(mid_dim, in_dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(in_dim)
        )

        self.activation = act_func()

    def forward(self, x):
        return self.activation(x + self.conv(x))
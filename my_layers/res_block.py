import torch.nn as nn

class res_block(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, act_func=nn.LeakyReLU, drop_rate=0.0):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_dim, out_dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_dim),
            act_func()
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(out_dim, out_dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_dim)
        )

        self.dropout = nn.Dropout2d(drop_rate)
        self.activation = act_func()

        self.shortcut = nn.Identity()
        if in_dim != out_dim:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_dim, out_dim, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(out_dim),  # Normalize only the projection shortcut
            )

    def forward(self, x):
        residual = x
        x = self.conv1(x)
        x = self.dropout(x)
        x = self.conv2(x)
        return self.activation(self.shortcut(residual) + x)




"""
class expand_res(nn.Module):
    def __init__(self, in_dim: int, mid_dim: int, act_func=nn.LeakyReLU, drop_rate=0.0):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_dim, out_dim, kernel_size=1, stride=0, padding=1, bias=False),
            nn.BatchNorm2d(out_dim),
            act_func()
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(out_dim, out_dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_dim)
        )

        self.dropout = nn.Dropout2d(drop_rate)
        self.activation = act_func()

        self.shortcut = nn.Identity()
        if in_dim != out_dim:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_dim, out_dim, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(out_dim),  # Normalize only the projection shortcut
            )

    def forward(self, x):
        residual = x
        x = self.conv1(x)
        x = self.dropout(x)
        x = self.conv2(x)
        return self.activation(self.shortcut(residual) + x)
        """
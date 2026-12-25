import torch.nn as nn
import torch

class patch(nn.Module):
    def __init__(self, patch_size, in_dim: int, out_dim: int):
        super().__init__()
        self.patch_size = patch_size
        self.change =  nn.Conv2d(in_dim, out_dim, kernel_size=patch_size, padding=0, stride=patch_size)

    def forward(self, x):
        x = self.change(x).flatten(2).transpose(1,2)
        return x

class pos_embed(nn.Module):
    def __init__(self, seq_length, dim):
        super().__init__()

        self.embed = nn.Parameter(torch.randn(1, seq_length, dim))
    
    def forward(self, x):
        return x + self.embed

class attention(nn.Module):
    def __init__(self, dim, num_heads, dropout):
        super().__init__()

        self.att = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)


    def forward(self, x):
        q = self.q(x)
        k = self.k(x)
        v = self.v(x)
        attn_out, weights = self.att(q,k,v)
        return attn_out

class vision_transformer(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x
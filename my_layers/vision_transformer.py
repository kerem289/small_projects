import torch
import torch.nn as nn
import torch.nn.functional as F


class patch(nn.Module): # convert the image into patches with out_dim dimensions
    def __init__(self, patch_size: int, in_dim: int, out_dim: int):
        super().__init__()
        self.patch_size = patch_size
        self.change = nn.Conv2d(
            in_dim, out_dim, kernel_size=patch_size, padding=0, stride=patch_size
        )

    def forward(self, x):
        # (B, C, H, W) -> (B, num_patches, out_dim)
        # change makes it so that it has num_patches
        # flatten concats H and W into a single one
        # transpose switches up the new H-W (num_patches) concat with C
        # Out: B, H-W (num_patches), C
        x = self.change(x).flatten(2).transpose(1, 2)
        return x


class pos_embed(nn.Module): # add a learnable parameter to each position
    def __init__(self, seq_length: int, dim: int):
        super().__init__()
        self.embed = nn.Parameter(torch.randn(1, seq_length, dim))

    def forward(self, x):
        return x + self.embed


class attention(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)

        self.attn_dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(dim, dim)
        self.proj_dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, N, C = x.shape # x: B x num_batches + 1 x embed_dim
        # N = num_batches + 1
        # (B, N, 768) -> (B, N, num_heads, head_dim) -> (B, num_heads, N, head_dim)
        q = self.q(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention: (B, num_heads, N, N)
        attn_scores = (q @ k.transpose(-2, -1)) * self.scale # Out: (B, num_heads, N, N)
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        # Weighted sum & merge heads: (B, num_heads, N, head_dim) -> (B, N, C)
        out = (attn_weights @ v).transpose(1, 2).contiguous().view(B, N, C)

        # Final output projection
        out = self.proj_dropout(self.proj(out))
        return out


class TransformerEncoderBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, mlp_dim: int, dropout: float = 0.1):
        super().__init__()
        self.attn = attention(embed_dim, num_heads, dropout=dropout) # apply attention
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, embed_dim),
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class VisionTransformer(nn.Module):
    def __init__(
        self,
        img_size: int = 224, # image size
        patch_size: int = 16, # splitting image into 16 x 16 patches
        num_classes: int = 10, # num classes to output
        embed_dim: int = 768, # dim to embed image into
        num_heads: int = 8,
        depth: int = 6, # depth of the model, stack layers
        mlp_dim: int = 1024, # transform dim to make model learn
        dropout: float = 0.1, # dropout rate
    ):
        super().__init__()
        assert img_size % patch_size == 0, "img_size must be divisible by patch_size"
        num_patches = (img_size // patch_size) ** 2 # total patches we have

        self.patch_embedding = patch(patch_size, 3, embed_dim) # get the patch embedding Out: B num_patches embed_dim
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim)) # get the cls token 1 1 embed_dim
        self.pos_encoding = pos_embed(num_patches + 1, embed_dim) # cls token + x mixup

        self.transformer_blocks = nn.ModuleList([
            TransformerEncoderBlock(embed_dim, num_heads, mlp_dim, dropout=dropout)
            for _ in range(depth) # get depth amount of TransformerEncoderBlock
        ])
        self.norm = nn.LayerNorm(embed_dim) # normalization
        self.mlp_head = nn.Linear(embed_dim, num_classes) # output classification

    def forward(self, x): # x.size = B C H W
        B = x.size(0) # B
        x = self.patch_embedding(x) # Out: B num_patches embed_dim
        cls_tokens = self.cls_token.expand(B, -1, -1) # one cls token for eatch batch, Out: B x 1 x embed_dim
        x = torch.cat((cls_tokens, x), dim=1) # Out: B x num_patches + 1 x embed_dim
        x = self.pos_encoding(x) # positional embedding, to make it learn this patch is above that patch for example

        for block in self.transformer_blocks: # attention thing
            x = block(x)

        x = self.norm(x) # normalization
        return self.mlp_head(x[:, 0]) # classification
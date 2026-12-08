"""Vision Transformer (ViT) written from scratch.
Follows the architecture of Dosovitskiy et al. (2021) [14], in a small version with 
about as many parameters as cnn_medium, so that both can be compared fairly."""

import torch
import torch.nn as nn

class PatchEmbedding(nn.Module):
    """Cut the image into patches and turn every patch into a vector of size embed_dim.
    A Conv2d with kernel_size = stride = patch_size does this in one step:
    each filter position covers one patch and projects it linearly to embed_dim numbers,
    the same as flattening the patch and applying a linear layyer, as described in the
    ViT layer."""

    def __init__(self, image_size=150, patch_size=10, in_channels=3, embed_dim=96):
        super().__init__()
        patches_per_side = image_size // patch_size # 150 / 10 = 15
        self.num_patches = patches_per_side ** 2    # N = 15 * 15 = 225
        self.projection = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x):
        # x: (B, 3, 150, 150)
        x = self.projection(x)  # (B, D, 15, 15): one D-vector per patch
        x = torch.flatten(x, start_dim=2)   # (B, D, 225)
        x= x.transpose(1, 2)    # (B, 225, D): a sequence of N = 225 tokens
        return x

class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention, as in Vaswani et. al (2017).
    Every token builds a query(What is it searching), a key(What it contains), and a value(What it passes on).
    Each token then becomes a weighted average of all values, with weights being given by how well its query matches every key:
    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_head)) V
    With several heads this is done in parallel on smaller pieces of the vector, so each head cal learn a different kinf of relation between patches."""

    def __init__(self, embed_dim=96, num_heads=4):
        super().__init__()
        self.num_heads = num_heads # h
        self.head_dim = embed_dim // num_heads  # d_head = 96 / 4 = 24
        # One Linear layer computes Q, K and V for all heads at once (3 * D outputs)
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        # Mixes the results of the heads back into one D-vector per token
        self.output = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        batch_size, num_tokens, embed_dim = x.shape # (B, N, D)

        qkv = self.qkv(x)   # (B, N, 3D)

        # The next lines only rearrange the numbers, nothing is computed.
        # They split the 3D numbers of each token into Q / K / V and into heads,
        # and move the heads before the tokens, so every head is processed separately.
        qkv = qkv.reshape(batch_size, num_tokens, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)    # (3, B, h, N, d_head)
        queries = qkv[0]    # (B, h, N, d_head)
        keys = qkv[1]
        values = qkv[2]

        # Similarity of every query with every key (@ = matrix multiplication)
        scores = queries @ keys.transpose(-2, -1)   # (B, h, N, N)
        # Divide by sqrt(d_head) so the scores do not grow with the vector size
        scores = scores / (self/self.head_dim ** 0.5)
        # Each row becomes a probability distribution: how much token i looks at token j
        weights = scores.softmax(dim=-1)    # (B, h, N, N)

        # Weighted average of the values
        out = weights @ values  # (B, h, N, d_head)

        # Put the heads back side by side: (B, h, N, d_head) -> (B, N, h, d_head) -> (B, N, D)
        out = out.transpose(1, 2).reshape(batch_size, num_tokens, embed_dim)
        out = self.output(out)  # (B, N, D)
        return out

class TransformerBlock(nn.Module):
    """One Transformer encoder block, in the pre-norm used by ViT:
    x = x + Attention(LayerNorm(x))
    x= x + MLP(LayerNorm(x))
    The "x + ..." are residual connections, like ResNet does."""

    def __init__(self, embed_dim=96, num_heads=4, mlp_ratio=2, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attention = MultiHeadSelfAttention(embed_dim, num_heads)
        self.norm2 = nn.LayerNorm(embed_dim)

        hidden_dim = embed_dim * mlp_ratio # 96 * 2 = 192
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(), # smooth version of ReLU, used in ViT
            nn.Dropout(dropout), # p (dropout probability)
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        # x: (B, N+1, D); the shape stays the same inside a block
        attention_out = self.attention(self.norm1(x))
        x = x + attention_out # residual connection
        mlp_out = self.mlp(self.norm2(x))
        x = x + mlp_out # residual connection
        return x

class VisionTransformer (nn.Module):
    """Small ViT: patch embedding + [CLS] token + positions + Transformer blocks + classifier."""

    def __init__(self, image_size=150, patch_size=10, embed_dim=96, depth=5,
                 num_heads=4, mlp_ratio=2, dropout=0.1, num_classes=6):
        super().__init__()
        self.patch_embedding = PatchEmbedding(image_size, patch_size, 3, embed_dim)
        num_patches = self.patch_embedding.num_patches # N = 225

        # Learned [CLS] token, placed in front of the patch tokens. Through attention it gathers information from the whole image.
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # Learned position embedding: one vector per position (N patches + 1 CLS)
        # Without it the model would not know where each patch was in the image.
        # Small random start values, as in the ViT implementation
        self.position_embedding = nn.Parameter(torch.randn(1, num_patches + 1, embed_dim) * 0.02)

        blocks = []
        for _ in range(depth): # L blocks
            blocks.append(TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout))
        self.blocks = nn.Sequential(*blocks)

        self.norm = nn.LayerNorm(embed_dim)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        batch_size = x.shape[0]

        tokens = self.patch_embedding(x)    # (B, N, D)

        # The same learned CLS token for every image in the batch
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)  # (B, 1, D)
        tokens = torch.cat([cls_tokens, tokens], dim=1) # (B, N+1, D)
        tokens = tokens + self.position_embedding   # (B, N+1, D)

        tokens = self.blocks(tokens)
        tokens = self.norm(tokens)

        cls_output = tokens[:, 0]  # (B, D): only the CLS token
        y_hat = self.classifier(cls_output)     # y_hat: (B, 6) class scores
        return y_hat
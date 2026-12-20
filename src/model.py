"""Step 4: the model. A small Llama style decoder only transformer."""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int = 2048
    context: int = 256        # how many tokens the model can look at
    dim: int = 256            # size of the vector for each token
    layers: int = 6           # number of transformer blocks
    heads: int = 8            # attention heads per block
    hidden: int = 704         # inner size of the feed forward network
    dropout: float = 0.1


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        size = x.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
        return x / size * self.scale


def rope_table(context, head_dim, base=10000.0):
    """One angle for each (position, pair of numbers)."""
    speed = 1.0 / base ** (torch.arange(0, head_dim, 2).float() / head_dim)
    angle = torch.outer(torch.arange(context).float(), speed)
    return angle.cos(), angle.sin()


def rotate(x, cos, sin):
    """Rotate each pair of numbers in x by the angle of its position."""
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.heads = cfg.heads
        self.dropout = cfg.dropout
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim, bias=False)
        self.out = nn.Linear(cfg.dim, cfg.dim, bias=False)

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        # split into heads: (B, T, C) -> (B, heads, T, C / heads)
        q, k, v = [t.view(B, T, self.heads, -1).transpose(1, 2) for t in (q, k, v)]
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)

        if cache is not None:                                  # only used while generating
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v

        x = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=(T > 1),                                 # no peeking at future tokens
            dropout_p=self.dropout if self.training else 0.0,
        )
        x = x.transpose(1, 2).reshape(B, T, C)                 # join the heads again
        return self.out(x)


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.up = nn.Linear(cfg.dim, cfg.hidden, bias=False)
        self.gate = nn.Linear(cfg.dim, cfg.hidden, bias=False)
        self.down = nn.Linear(cfg.hidden, cfg.dim, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = RMSNorm(cfg.dim)
        self.attention = Attention(cfg)
        self.norm2 = RMSNorm(cfg.dim)
        self.feed_forward = FeedForward(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, cache=None):
        x = x + self.drop(self.attention(self.norm1(x), cos, sin, cache))
        x = x + self.drop(self.feed_forward(self.norm2(x)))
        return x


class SLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = RMSNorm(cfg.dim)
        self.head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.apply(self.init_weights)
        for block in self.blocks:                              # keep the sum of many layers small
            for layer in (block.attention.out, block.feed_forward.down):
                nn.init.normal_(layer.weight, std=0.02 / (2 * cfg.layers) ** 0.5)
        self.head.weight = self.embed.weight                   # weight tying

        cos, sin = rope_table(cfg.context, cfg.dim // cfg.heads)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @staticmethod
    def init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)

    def forward(self, ids, targets=None, caches=None):
        start = caches[0]["k"].shape[2] if caches and "k" in caches[0] else 0
        stop = start + ids.shape[1]
        cos, sin = self.cos[start:stop], self.sin[start:stop]

        x = self.embed(ids)                                    # (B, T) -> (B, T, dim)
        for i, block in enumerate(self.blocks):
            x = block(x, cos, sin, caches[i] if caches else None)
        logits = self.head(self.norm(x))                       # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-100)
        return logits, loss

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


if __name__ == "__main__":
    torch.manual_seed(0)
    model = SLM(Config())
    ids = torch.randint(0, 2048, (2, 16))
    logits, loss = model(ids, targets=ids.roll(-1, 1))
    print("input: ", tuple(ids.shape))
    print("output:", tuple(logits.shape))
    print("loss:  ", round(loss.item(), 2))
    print(f"parameters: {model.num_params():,}")

"""Step 3a: attention written out line by line, checked against PyTorch's fast version."""
import torch
import torch.nn.functional as F


def attention(q, k, v):
    T, size = q.shape
    scores = q @ k.T / size ** 0.5                             # how well does each q match each k?
    future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(future, float("-inf"))         # hide the words that come later
    weights = scores.softmax(dim=-1)                           # scores -> percentages
    return weights @ v, weights                                # mix the values


torch.manual_seed(0)
x = torch.randn(4, 8)                                          # 4 tokens, 8 numbers each
make_q, make_k, make_v = torch.randn(3, 8, 8)                  # three learned matrices
q, k, v = x @ make_q, x @ make_k, x @ make_v
out, weights = attention(q / 3, k / 3, v)

print((weights * 100).round().int())
print("same as PyTorch:", torch.allclose(out, F.scaled_dot_product_attention(q / 3, k / 3, v, is_causal=True), atol=1e-5))

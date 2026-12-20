"""Attention on the three tokens "rabbit ran it", first in plain Python, then in PyTorch."""
import math

import torch

# Part 1: plain Python

# Three tokens (rabbit, ran, it), each with vectors of 2 numbers
q = [
    [1, 0],
    [1, 1],
    [2, 0]
]

k = [
    [2, 0],
    [0, 2],
    [0.5, 0]
]

v = [
    [10, 0],
    [0, 10],
    [2, 2]
]

T = len(q)
size = len(q[0])


# Calculate the dot product of two vectors
def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


# Convert scores into weights that add up to 1
def softmax(scores):
    exp_scores = [math.exp(x) for x in scores]
    total = sum(exp_scores)
    return [x / total for x in exp_scores]


all_weights = []
output = []

for i in range(T):

    # 1. Compare this token's query with every key
    scores = [
        dot(q[i], k[j]) / math.sqrt(size)
        for j in range(T)
    ]

    # 2. Hide future tokens so the model cannot look ahead
    scores = [
        score if j <= i else float("-inf")
        for j, score in enumerate(scores)
    ]

    # 3. Convert scores into attention weights
    weights = softmax(scores)
    all_weights.append(weights)

    # 4. Combine the value vectors using those weights
    result = [
        sum(weights[j] * v[j][d] for j in range(T))
        for d in range(size)
    ]

    output.append(result)


print("Attention weights:")
for row in all_weights:
    print([round(x * 100) for x in row])

print("\nOutput vectors:")
for row in output:
    print([round(x, 3) for x in row])


# Part 2: the same calculation with PyTorch

def attention(q, k, v):
    T, size = q.shape

    # Compare every query with every key
    scores = q @ k.T / size ** 0.5

    # Hide future tokens so the model cannot look ahead
    future = torch.triu(
        torch.ones(T, T, dtype=torch.bool, device=q.device),
        diagonal=1
    )
    scores = scores.masked_fill(future, float("-inf"))

    # Convert scores into attention weights
    weights = scores.softmax(dim=-1)

    # Combine values using the attention weights
    return weights @ v, weights


q = torch.tensor([[1.0, 0.0], [1.0, 1.0], [2.0, 0.0]])
k = torch.tensor([[2.0, 0.0], [0.0, 2.0], [0.5, 0.0]])
v = torch.tensor([[10.0, 0.0], [0.0, 10.0], [2.0, 2.0]])

result, weights = attention(q, k, v)
print((weights * 100).round())
print(result[2])  # the new vector for "it"

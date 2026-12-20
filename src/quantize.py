"""Step 9: store each weight as an 8 bit (or 4 bit) whole number."""
import torch


def quantize(weight, bits=8):
    """One scale per row. Returns small whole numbers plus the scales needed to undo it."""
    top = 2 ** (bits - 1) - 1                                  # 127 for 8 bits, 7 for 4 bits
    scale = weight.abs().amax(dim=1, keepdim=True) / top
    scale = scale.clamp_min(torch.finfo(weight.dtype).tiny)    # avoid dividing by zero
    whole = (weight / scale).round().clamp(-top, top).to(torch.int8)
    return whole, scale


def dequantize(whole, scale):
    return whole * scale


def quantized_copy(model, bits):
    """Round every matrix, and report how many bytes the weights would need on disk."""
    size = 0
    with torch.no_grad():
        for p in model.parameters():                           # tied weights are visited once
            if p.dim() == 2:
                whole, scale = quantize(p, bits)
                p.copy_(dequantize(whole, scale))
                size += p.numel() * bits / 8 + scale.numel() * 4
            else:
                size += p.numel() * 4
    return model, size

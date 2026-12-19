from typing import Optional
import torch


def fake_quantize_group(x: torch.Tensor, bits: int, dim: int) -> torch.Tensor:
    qmax = (1 << bits) - 1
    x_min = x.amin(dim=dim, keepdim=True)
    x_max = x.amax(dim=dim, keepdim=True)
    span = x_max - x_min
    scale = span / qmax
    safe_scale = torch.where(span > 0, scale, torch.ones_like(scale))
    q = torch.round((x - x_min) / safe_scale).clamp(0, qmax)
    x_hat = q * scale + x_min
    return torch.where(span > 0, x_hat, x)


def fake_quantize_kv(
    tensor: torch.Tensor,
    bits: Optional[int],
    mode: str,
    group_size: Optional[int] = None,
) -> torch.Tensor:
    """Fake-quantize a KV tensor of shape (..., seq_len, head_dim).

    mode:
      - 'none': return unchanged
      - 'per_token': share (scale, min) across head_dim (dim=-1) per token row
      - 'per_channel': share (scale, min) across seq_len (dim=-2) per channel column
    group_size:
      - None: quantize over the entire chosen axis
      - int G: partition the chosen axis into contiguous groups of size G
               (trailing remainder < G forms its own smaller group)
    """
    if mode == "none" or bits is None:
        return tensor.clone()
    if bits not in (2, 3, 4, 8):
        raise ValueError(f"Unsupported bit width: {bits}")
    if mode not in ("per_token", "per_channel"):
        raise ValueError(f"Unsupported mode: {mode}")

    axis = -1 if mode == "per_token" else -2
    axis_len = tensor.shape[axis]

    if group_size is None or group_size >= axis_len:
        return fake_quantize_group(tensor, bits=bits, dim=axis)

    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")

    n_full = axis_len // group_size
    rem = axis_len % group_size

    if axis == -1:
        main = tensor[..., : n_full * group_size]
        main_q = fake_quantize_group(
            main.reshape(*tensor.shape[:-1], n_full, group_size),
            bits=bits,
            dim=-1,
        ).reshape_as(main)
        if rem == 0:
            return main_q
        tail_q = fake_quantize_group(tensor[..., n_full * group_size :], bits=bits, dim=-1)
        return torch.cat([main_q, tail_q], dim=-1)

    # axis == -2 (seq_len)
    main = tensor[..., : n_full * group_size, :]
    main_q = fake_quantize_group(
        main.reshape(*tensor.shape[:-2], n_full, group_size, tensor.shape[-1]),
        bits=bits,
        dim=-2,
    ).reshape_as(main)
    if rem == 0:
        return main_q
    tail_q = fake_quantize_group(tensor[..., n_full * group_size :, :], bits=bits, dim=-2)
    return torch.cat([main_q, tail_q], dim=-2)

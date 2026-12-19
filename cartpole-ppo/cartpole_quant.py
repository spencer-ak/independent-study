"""Weight-only quantization, PPO-compatible fake quantization, and packed actors.

Packed files reduce storage. The reference evaluator unpacks to FP32 tensors;
there is no integer arithmetic, activation quantization, or speed claim.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.policies import ActorCriticPolicy
from torch import nn
from torch.nn import functional as F

ACTOR_LAYERS = ["mlp_extractor.policy_net.0", "mlp_extractor.policy_net.2", "action_net"]
MAGIC = b"CPACT01\x00"


def quantize_weight(weight, bits):
    if bits not in {4, 8}:
        raise ValueError("Supported quantized weight widths: 4 and 8")
    maximum = 2 ** (bits - 1) - 1
    # One detached scale per output neuron. Master weights remain FP32.
    scale = weight.detach().abs().amax(dim=1).clamp_min(1e-8) / maximum
    zero_point = torch.zeros(scale.shape, dtype=torch.int32, device=weight.device)
    output = torch.fake_quantize_per_channel_affine(weight, scale, zero_point, 0, -maximum, maximum)
    return output, scale


class FakeQuantLinear(nn.Module):
    def __init__(self, source, bits):
        super().__init__()
        self.weight = source.weight
        self.bias = source.bias
        self.bits = bits

    def forward(self, inputs):
        weight, _ = quantize_weight(self.weight, self.bits)
        return F.linear(inputs, weight, self.bias)


def replace_linears(module, bits):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, FakeQuantLinear(child, bits))
        else:
            replace_linears(child, bits)


class QuantizedActorCriticPolicy(ActorCriticPolicy):
    def __init__(self, *args, weight_bits=4, **kwargs):
        if weight_bits not in {4, 8}:
            raise ValueError("Use 4 or 8 bits")
        self.weight_bits = weight_bits
        super().__init__(*args, **kwargs)
        # Reuse the actual Parameter objects already held by the optimizer.
        replace_linears(self, weight_bits)

    def _get_constructor_parameters(self):
        return {**super()._get_constructor_parameters(), "weight_bits": self.weight_bits}


def pack_codes(codes, bits):
    if bits not in {4, 8}:
        raise ValueError("Use 4 or 8 bits")
    codes = np.asarray(codes)
    if not np.issubdtype(codes.dtype, np.integer) or np.any(codes < 0) or np.any(codes >= 2**bits):
        raise ValueError("Integer codes do not fit the requested bit width")
    codes = codes.astype(np.uint8).ravel()
    group = 8 // bits
    padded = np.pad(codes, (0, (-len(codes)) % group))
    packed = np.zeros(len(padded) // group, dtype=np.uint8)
    for offset in range(group):
        packed |= padded[offset::group] << (offset * bits)
    return packed.tobytes()


def unpack_codes(raw, count, bits):
    if bits not in {4, 8} or count < 0 or len(raw) != (count * bits + 7) // 8:
        raise ValueError("Invalid packed code length or bit width")
    group = 8 // bits
    packed = np.frombuffer(raw, dtype=np.uint8)
    result = np.empty(len(packed) * group, dtype=np.uint8)
    for offset in range(group):
        result[offset::group] = (packed >> (offset * bits)) & (2**bits - 1)
    return result[:count]


def export_actor(model, path, bits):
    if bits not in {4, 8, 32}:
        raise ValueError("Use 32, 8 or 4 bits")
    payload = bytearray()
    layers = []
    squared_error = squared_weight = 0.0
    weight_count = bias_count = zero_weights = 0

    def append(raw):
        part = dict(offset=len(payload), bytes=len(raw))
        payload.extend(raw)
        return part

    for name in ACTOR_LAYERS:
        layer = model.policy.get_submodule(name)
        weight = layer.weight.detach().cpu().to(torch.float32)
        bias = layer.bias.detach().cpu().numpy().astype("<f4")
        spec = dict(name=name, shape=list(weight.shape))
        if bits == 32:
            rounded = weight
            spec["weights"] = append(weight.numpy().astype("<f4").tobytes())
        else:
            rounded, scale = quantize_weight(weight, bits)
            maximum = 2 ** (bits - 1) - 1
            integer = torch.round(rounded / scale[:, None]).to(torch.int32)
            assert integer.min() >= -maximum and integer.max() <= maximum
            codes = (integer + maximum).numpy().astype(np.uint8)
            spec["weights"] = append(pack_codes(codes, bits))
            spec["scales"] = append(scale.numpy().astype("<f4").tobytes())
        spec["biases"] = append(bias.tobytes())
        layers.append(spec)
        squared_error += float(torch.sum((weight - rounded) ** 2))
        squared_weight += float(torch.sum(weight**2))
        zero_weights += int(torch.count_nonzero(rounded == 0))
        weight_count += weight.numel()
        bias_count += len(bias)
    header = dict(format="cartpole-actor-v1", weight_bits=bits, activation="tanh",
                  bias_dtype="float32-le", scale_dtype="float32-le", bit_order="least significant code first",
                  layers=layers, payload_bytes=len(payload), critic_included=False, optimizer_included=False)
    encoded = json.dumps(header, separators=(",", ":"), sort_keys=True).encode()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(MAGIC + struct.pack("<I", len(encoded)) + encoded + payload)
    return dict(file=str(path), file_bytes=path.stat().st_size, payload_bytes=len(payload),
                weight_bits=bits, matrix_weights=weight_count, fp32_biases=bias_count,
                relative_weight_l2_error=(squared_error / max(squared_weight, 1e-30)) ** 0.5,
                zero_matrix_weights=zero_weights)


class PackedActor:
    """Independent reference inference from an actor-only binary file."""
    def __init__(self, path):
        raw = Path(path).read_bytes()
        if raw[:8] != MAGIC or len(raw) < 12:
            raise ValueError("Not a CartPole packed actor")
        length = struct.unpack("<I", raw[8:12])[0]
        self.header = json.loads(raw[12:12 + length])
        data = raw[12 + length:]
        if self.header["format"] != "cartpole-actor-v1" or len(data) != self.header["payload_bytes"]:
            raise ValueError("Truncated or incompatible actor")
        self.bits = self.header["weight_bits"]
        self.layers = []

        def get(part):
            value = data[part["offset"]:part["offset"] + part["bytes"]]
            if len(value) != part["bytes"]:
                raise ValueError("Truncated array")
            return value

        for spec in self.header["layers"]:
            rows, columns = spec["shape"]
            if self.bits == 32:
                weight = np.frombuffer(get(spec["weights"]), dtype="<f4").reshape(rows, columns).copy()
            else:
                codes = unpack_codes(get(spec["weights"]), rows * columns, self.bits).reshape(rows, columns)
                maximum = 2 ** (self.bits - 1) - 1
                if np.any(codes > 2 * maximum):
                    raise ValueError("Unused signed quantization code")
                scale = np.frombuffer(get(spec["scales"]), dtype="<f4").copy()
                if len(scale) != rows or np.any(scale <= 0) or not np.all(np.isfinite(scale)):
                    raise ValueError("Invalid row scales")
                weight = (codes.astype(np.float32) - maximum) * scale[:, None]
            bias = np.frombuffer(get(spec["biases"]), dtype="<f4").copy()
            self.layers.append((torch.from_numpy(weight), torch.from_numpy(bias)))

    @torch.inference_mode()
    def logits(self, observations):
        values = torch.as_tensor(np.asarray(observations), dtype=torch.float32)
        for index, (weight, bias) in enumerate(self.layers):
            values = F.linear(values, weight, bias)
            if index < len(self.layers) - 1:
                values = torch.tanh(values)
        return values

    def predict(self, observations, deterministic=True):
        if not deterministic:
            raise ValueError("Reference packed inference supports deterministic actions")
        return self.logits(observations).argmax(dim=-1).numpy(), None

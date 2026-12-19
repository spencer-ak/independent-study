"""Actor-only weight quantization and an NF4 + LoRA CPU reference variant.

All matrix multiplications are FP32. Low-bit exports contain packed codes, but
this implementation does not provide native integer kernels or RAM savings.
"""
import io
import json
import math
import zipfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from stable_baselines3.sac.policies import SACPolicy


NF4 = torch.tensor([
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634,
    0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
    0.7229568362236023, 1.0,
], dtype=torch.float32)
LAYER_NAMES = ["latent_pi.0", "latent_pi.2", "mu", "log_std"]


def pack_nibbles(codes):
    codes = np.asarray(codes, dtype=np.uint8).ravel()
    if np.any(codes > 15):
        raise ValueError("4-bit code out of range")
    if len(codes) % 2:
        codes = np.pad(codes, (0, 1))
    return codes[0::2] | (codes[1::2] << 4)


def unpack_nibbles(packed, count):
    packed = np.asarray(packed, dtype=np.uint8)
    codes = np.empty(packed.size * 2, dtype=np.uint8)
    codes[0::2], codes[1::2] = packed & 15, packed >> 4
    return codes[:count]


def uniform_components(weight, bits):
    maximum = 2 ** (bits - 1) - 1
    scales = weight.detach().abs().amax(dim=1).clamp_min(1e-8) / maximum
    codes = torch.round(weight.detach() / scales[:, None]).clamp(-maximum, maximum)
    return codes.to(torch.int8), scales


class QATLinear(nn.Linear):
    @classmethod
    def from_linear(cls, layer, bits):
        result = cls.__new__(cls)
        nn.Module.__init__(result)
        result.in_features, result.out_features = layer.in_features, layer.out_features
        result.weight, result.bias, result.bits = layer.weight, layer.bias, bits
        return result

    def forward(self, value):
        maximum = 2 ** (self.bits - 1) - 1
        scales = self.weight.detach().abs().amax(dim=1).clamp_min(1e-8) / maximum
        quantized = torch.fake_quantize_per_channel_affine(
            self.weight, scales, torch.zeros_like(scales, dtype=torch.int32),
            0, -maximum, maximum,
        )
        return F.linear(value, quantized, self.bias)


def nf4_encode(weight, block_size=64):
    flat = weight.detach().flatten()
    padding = (-flat.numel()) % block_size
    blocks = F.pad(flat, (0, padding)).reshape(-1, block_size)
    scales = blocks.abs().amax(dim=1).clamp_min(1e-8)
    normalized = blocks / scales[:, None]
    boundaries = (NF4[1:] + NF4[:-1]) / 2
    codes = torch.bucketize(normalized.contiguous(), boundaries).flatten()[:flat.numel()]
    packed = torch.from_numpy(pack_nibbles(codes.cpu().numpy()))
    return packed, scales


def nf4_decode(packed, scales, shape, block_size=64):
    count = math.prod(shape)
    codes = torch.from_numpy(unpack_nibbles(packed.cpu().numpy(), count).astype(np.int64))
    return (NF4[codes] * scales.repeat_interleave(block_size)[:count]).reshape(shape)


class NF4LoRALinear(nn.Module):
    def __init__(self, layer, rank=8, alpha=16):
        super().__init__()
        self.in_features, self.out_features = layer.in_features, layer.out_features
        self.rank, self.alpha, self.block_size = rank, alpha, 64
        codes, scales = nf4_encode(layer.weight)
        self.register_buffer("packed_codes", codes)
        self.register_buffer("scales", scales)
        self.register_buffer("bias", layer.bias.detach().clone())
        self.register_buffer("base_weight", nf4_decode(codes, scales, layer.weight.shape), persistent=False)
        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self.base_weight.copy_(nf4_decode(
            self.packed_codes, self.scales, (self.out_features, self.in_features), self.block_size,
        ))

    def forward(self, value):
        base = F.linear(value, self.base_weight, self.bias)
        return base + F.linear(F.linear(value, self.lora_A), self.lora_B) * (self.alpha / self.rank)


def replace_actor_layers(actor, mode, rank=8, alpha=16, fp32_actor=None):
    for name in LAYER_NAMES:
        layer = actor.get_submodule(name)
        source = fp32_actor.get_submodule(name) if fp32_actor is not None else layer
        if mode in ("qat8", "qat4"):
            replacement = QATLinear.from_linear(source, int(mode[3:]))
        elif mode == "nf4_lora":
            replacement = NF4LoRALinear(source, rank, alpha)
        elif mode == "fp32":
            continue
        else:
            raise ValueError(mode)
        parent_name, _, leaf = name.rpartition(".")
        parent = actor.get_submodule(parent_name) if parent_name else actor
        setattr(parent, leaf, replacement)


class QuantSACPolicy(SACPolicy):
    def __init__(self, *args, quant_mode="fp32", lora_rank=8, lora_alpha=16, **kwargs):
        self.quant_mode, self.lora_rank, self.lora_alpha = quant_mode, lora_rank, lora_alpha
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        replace_actor_layers(self.actor, self.quant_mode, self.lora_rank, self.lora_alpha)
        self.reset_actor_optimizer(lr_schedule(1))

    def reset_actor_optimizer(self, learning_rate):
        self.actor.optimizer = self.optimizer_class(
            [p for p in self.actor.parameters() if p.requires_grad],
            lr=learning_rate, **self.optimizer_kwargs,
        )


def export_actor(actor, path):
    """Uncompressed ZIP: actual packed matrix codes and explicitly FP32 extras."""
    metadata = {"format": "pendulum-actor-v1", "layers": [], "computation": "FP32", "action_scale": 2.0}
    arrays = {}
    for index, name in enumerate(LAYER_NAMES):
        layer = actor.get_submodule(name)
        prefix = f"layer{index}"
        shape = [layer.out_features, layer.in_features]
        item = {"name": name, "prefix": prefix, "shape": shape}
        arrays[prefix + "/bias"] = layer.bias.detach().cpu().numpy()
        if isinstance(layer, NF4LoRALinear):
            item.update(kind="nf4_lora", block_size=64, rank=layer.rank, alpha=layer.alpha)
            arrays[prefix + "/codes"] = layer.packed_codes.cpu().numpy()
            arrays[prefix + "/scales"] = layer.scales.cpu().numpy()
            arrays[prefix + "/A"] = layer.lora_A.detach().cpu().numpy()
            arrays[prefix + "/B"] = layer.lora_B.detach().cpu().numpy()
        elif isinstance(layer, QATLinear):
            item.update(kind="uniform", bits=layer.bits)
            codes, scales = uniform_components(layer.weight, layer.bits)
            arrays[prefix + "/scales"] = scales.cpu().numpy()
            raw = codes.cpu().numpy()
            arrays[prefix + "/codes"] = pack_nibbles((raw.astype(np.int16) + 7).astype(np.uint8)) if layer.bits == 4 else raw
        else:
            item.update(kind="fp32")
            arrays[prefix + "/weight"] = layer.weight.detach().cpu().numpy()
        metadata["layers"].append(item)
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("metadata.json", json.dumps(metadata))
        for name, array in arrays.items():
            data = io.BytesIO()
            np.save(data, array, allow_pickle=False)
            archive.writestr(name + ".npy", data.getvalue())


class ExportedActor:
    def __init__(self, path):
        self.layers = []
        with zipfile.ZipFile(path) as archive:
            self.metadata = json.loads(archive.read("metadata.json"))
            def read(name):
                return np.load(io.BytesIO(archive.read(name + ".npy")), allow_pickle=False)
            for item in self.metadata["layers"]:
                prefix, shape = item["prefix"], item["shape"]
                extra = None
                bias = torch.from_numpy(read(prefix + "/bias"))
                if item["kind"] == "fp32":
                    weight = torch.from_numpy(read(prefix + "/weight"))
                elif item["kind"] == "uniform":
                    packed = read(prefix + "/codes")
                    codes = unpack_nibbles(packed, math.prod(shape)).astype(np.int16) - 7 if item["bits"] == 4 else packed
                    weight = torch.from_numpy(codes.reshape(shape).astype(np.float32)) * torch.from_numpy(read(prefix + "/scales"))[:, None]
                else:
                    weight = nf4_decode(torch.from_numpy(read(prefix + "/codes")), torch.from_numpy(read(prefix + "/scales")), shape)
                    extra = (torch.from_numpy(read(prefix + "/A")), torch.from_numpy(read(prefix + "/B")), item["alpha"] / item["rank"])
                self.layers.append((weight, bias, extra))

    @torch.no_grad()
    def predict(self, observation, deterministic=True):
        value = torch.as_tensor(observation, dtype=torch.float32)
        def linear(value, spec):
            weight, bias, extra = spec
            result = F.linear(value, weight, bias)
            if extra is not None:
                a, b, scale = extra
                result = result + F.linear(F.linear(value, a), b) * scale
            return result
        value = F.relu(linear(value, self.layers[0]))
        value = F.relu(linear(value, self.layers[1]))
        scaled = torch.tanh(linear(value, self.layers[2])).cpu().numpy()
        return -2.0 + 0.5 * (scaled + 1.0) * 4.0, None

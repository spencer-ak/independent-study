import tempfile
import unittest
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC
from torch import nn

from quant_policy import (ExportedActor, NF4, NF4LoRALinear, QATLinear, QuantSACPolicy,
                          export_actor, nf4_decode, nf4_encode, pack_nibbles, unpack_nibbles)


class QuantizationChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_actual_nibble_packing_and_odd_count(self):
        codes = np.array([0, 15, 7, 8, 3], dtype=np.uint8)
        packed = pack_nibbles(codes)
        np.testing.assert_array_equal(packed, [240, 135, 3])
        np.testing.assert_array_equal(unpack_nibbles(packed, 5), codes)

    def test_qat_numerical_values_and_gradient(self):
        layer = nn.Linear(3, 1)
        with torch.no_grad():
            layer.weight.copy_(torch.tensor([[0.7, -0.35, 0.04]]))
            layer.bias.zero_()
        quantized = QATLinear.from_linear(layer, 4)
        value = torch.tensor([[1.0, 1.0, 1.0]], requires_grad=True)
        # scale=0.1, rounding produces [7,-4,0].
        torch.testing.assert_close(quantized(value), torch.tensor([[0.3]]))
        quantized(value).sum().backward()
        self.assertGreater(float(quantized.weight.grad.abs().sum()), 0)
        self.assertIs(quantized.weight, layer.weight)

    def test_nf4_codebook_and_block_scales(self):
        values = torch.cat([NF4.repeat(4), 2 * NF4.repeat(4)]).reshape(2, 64)
        packed, scales = nf4_encode(values)
        self.assertEqual(packed.numel(), 64)
        torch.testing.assert_close(scales, torch.tensor([1.0, 2.0]))
        torch.testing.assert_close(nf4_decode(packed, scales, values.shape), values)
        zero = torch.zeros(1, 3)
        codes, scales = nf4_encode(zero)
        torch.testing.assert_close(nf4_decode(codes, scales, zero.shape), zero)

    def test_lora_changes_adapters_and_preserves_base(self):
        torch.manual_seed(12)
        layer = NF4LoRALinear(nn.Linear(5, 4), rank=2, alpha=4)
        base = {name: value.clone() for name, value in layer.named_buffers()}
        optimizer = torch.optim.Adam(layer.parameters(), lr=0.01)
        optimizer.zero_grad()
        layer(torch.ones(3, 5)).square().sum().backward()
        optimizer.step()
        self.assertGreater(int(torch.count_nonzero(layer.lora_B)), 0)
        for name, value in layer.named_buffers():
            torch.testing.assert_close(value, base[name], rtol=0, atol=0)
        self.assertEqual(set(dict(layer.named_parameters())), {"lora_A", "lora_B"})

    def test_policy_optimizer_export_and_checkpoint_round_trip(self):
        observations = np.array([[1, 0, 0], [-1, 0, 1], [0, 1, -2]], dtype=np.float32)
        for mode in ["fp32", "qat8", "qat4", "nf4_lora"]:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                env = gym.make("Pendulum-v1")
                model = SAC(QuantSACPolicy, env, seed=42, buffer_size=100,
                            policy_kwargs=dict(quant_mode=mode), device="cpu")
                actor_ids = {id(p) for p in model.actor.parameters() if p.requires_grad}
                optimizer_ids = {id(p) for g in model.actor.optimizer.param_groups for p in g["params"]}
                self.assertEqual(actor_ids, optimizer_ids)
                # Perform actual actor optimization before checkpointing.
                model.actor.optimizer.zero_grad()
                actions = model.actor(torch.from_numpy(observations), deterministic=True)
                (actions - 0.25).square().sum().backward()
                model.actor.optimizer.step()
                expected, _ = model.predict(observations, deterministic=True)
                packed = Path(directory) / "actor.zip"
                export_actor(model.actor, packed)
                actual, _ = ExportedActor(packed).predict(observations)
                np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-6)
                checkpoint = Path(directory) / "model.zip"
                model.save(checkpoint)
                loaded = SAC.load(checkpoint, device="cpu")
                reloaded, _ = loaded.predict(observations, deterministic=True)
                np.testing.assert_array_equal(reloaded, expected)
                env.close()


if __name__ == "__main__":
    unittest.main()

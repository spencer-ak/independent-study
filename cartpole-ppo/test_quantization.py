import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from cartpole_quant import PackedActor, QuantizedActorCriticPolicy, export_actor, pack_codes, quantize_weight, unpack_codes


class QuantizationTests(unittest.TestCase):
    def test_known_four_bit_bytes_and_odd_length(self):
        packed = pack_codes(np.array([1, 2, 3]), 4)
        self.assertEqual(packed, bytes([0x21, 0x03]))
        np.testing.assert_array_equal(unpack_codes(packed, 3, 4), [1, 2, 3])

    def test_known_eight_bit_bytes_and_invalid_codes(self):
        self.assertEqual(pack_codes(np.array([0, 255, 17]), 8), bytes([0, 255, 17]))
        with self.assertRaises(ValueError):
            pack_codes(np.array([16]), 4)
        with self.assertRaises(ValueError):
            unpack_codes(b"", 3, 4)

    def test_known_quantization_values_and_zero_row(self):
        weight = torch.tensor([[-1.0, -0.6, 0.2, 1.0], [0, 0, 0, 0]], requires_grad=True)
        rounded, scale = quantize_weight(weight, 4)
        torch.testing.assert_close(rounded[0], torch.tensor([-1.0, -4 / 7, 1 / 7, 1.0]))
        torch.testing.assert_close(rounded[1], torch.zeros(4))
        self.assertTrue(torch.isfinite(scale).all())
        rounded.sum().backward()
        self.assertTrue(torch.isfinite(weight.grad).all())
        self.assertGreater(float(weight.grad.abs().sum()), 0)

    def test_packed_actor_matches_independent_layer_calculation(self):
        model = PPO("MlpPolicy", "CartPole-v1", seed=1, device="cpu")
        observation = np.array([[0.1, -0.2, 0.03, 0.1], [-1, 0.1, -0.1, 0.2]], dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            for bits in [32, 8, 4]:
                path = Path(directory) / f"actor-{bits}.bin"
                export_actor(model, path, bits)
                actor = PackedActor(path)
                values = torch.from_numpy(observation)
                for index, name in enumerate(["mlp_extractor.policy_net.0", "mlp_extractor.policy_net.2", "action_net"]):
                    layer = model.policy.get_submodule(name)
                    weight = layer.weight if bits == 32 else quantize_weight(layer.weight, bits)[0]
                    values = torch.nn.functional.linear(values, weight, layer.bias)
                    if index < 2:
                        values = torch.tanh(values)
                torch.testing.assert_close(actor.logits(observation), values)
        model.get_env().close()

    def test_quantized_policy_keeps_optimizer_parameters_and_reloads(self):
        model = PPO(QuantizedActorCriticPolicy, "CartPole-v1", seed=2, device="cpu", policy_kwargs={"weight_bits": 4})
        optimized = {id(p) for group in model.policy.optimizer.param_groups for p in group["params"]}
        self.assertEqual(optimized, {id(p) for p in model.policy.parameters()})
        observations = np.array([[0.1, 0, 0.02, -0.1]], dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            model.save(Path(directory) / "qat")
            loaded = PPO.load(Path(directory) / "qat.zip", device="cpu")
            self.assertEqual(loaded.policy.weight_bits, 4)
            np.testing.assert_array_equal(model.predict(observations, deterministic=True)[0], loaded.predict(observations, deterministic=True)[0])
        model.get_env().close()


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()

import torch
from quantize import fake_quantize_kv


def test_axis_broadcasting_vertical_vs_horizontal():
    torch.manual_seed(0)
    T, D = 128, 64

    # Pure vertical stripes: constant down every column (seq_len), wildly varying across channels
    col_values = torch.linspace(-100.0, 100.0, D)
    vertical = col_values.unsqueeze(0).expand(T, D).clone()
    q_ch = fake_quantize_kv(vertical, bits=2, mode="per_channel")
    q_tok = fake_quantize_kv(vertical, bits=2, mode="per_token")
    assert torch.allclose(q_ch, vertical, atol=1e-6), "Per-channel must be exact on constant columns"
    assert (q_tok - vertical).abs().max().item() > 10.0, "Per-token must incur large error on wide channel spread"

    # Pure horizontal stripes: constant across every row (head_dim), wildly varying across tokens
    row_values = torch.linspace(-100.0, 100.0, T)
    horizontal = row_values.unsqueeze(1).expand(T, D).clone()
    q_tok_h = fake_quantize_kv(horizontal, bits=2, mode="per_token")
    q_ch_h = fake_quantize_kv(horizontal, bits=2, mode="per_channel")
    assert torch.allclose(q_tok_h, horizontal, atol=1e-6), "Per-token must be exact on constant rows"
    assert (q_ch_h - horizontal).abs().max().item() > 10.0, "Per-channel must incur large error on wide token spread"


def test_level_counts_and_endpoints():
    torch.manual_seed(1)
    x = torch.randn(2, 128, 64) * 3.5 + 1.2
    for bits in (2, 4, 8):
        max_levels = 1 << bits
        for mode in ("per_token", "per_channel"):
            xh = fake_quantize_kv(x, bits=bits, mode=mode)
            assert torch.isfinite(xh).all()
            if mode == "per_token":
                for t in range(10):
                    row = xh[0, t]
                    assert len(torch.unique(row)) <= max_levels
                    assert torch.isclose(row.min(), x[0, t].min(), atol=1e-5)
                    assert torch.isclose(row.max(), x[0, t].max(), atol=1e-5)
            else:
                for c in range(10):
                    col = xh[0, :, c]
                    assert len(torch.unique(col)) <= max_levels
                    assert torch.isclose(col.min(), x[0, :, c].min(), atol=1e-5)
                    assert torch.isclose(col.max(), x[0, :, c].max(), atol=1e-5)


def test_monotonicity_across_bits():
    torch.manual_seed(2)
    x = torch.randn(2, 256, 64)
    for mode in ("per_token", "per_channel"):
        for gs in (None, 64):
            errs = []
            for bits in (2, 4, 8):
                xh = fake_quantize_kv(x, bits=bits, mode=mode, group_size=gs)
                errs.append(float(torch.linalg.norm(x - xh) / torch.linalg.norm(x)))
            assert errs[0] > errs[1] > errs[2] > 0.0, f"Non-monotonic error for {mode}, G={gs}: {errs}"


def test_constant_and_remainder_groups():
    zeros = torch.zeros(2, 100, 64)
    for mode in ("per_token", "per_channel"):
        z_hat = fake_quantize_kv(zeros, bits=2, mode=mode, group_size=64)
        assert torch.isfinite(z_hat).all() and (z_hat == 0).all()

    torch.manual_seed(3)
    x_rem = torch.randn(2, 100, 64)  # 100 % 64 = 36 remainder
    xh_g = fake_quantize_kv(x_rem, bits=2, mode="per_channel", group_size=64)
    xh_full = fake_quantize_kv(x_rem, bits=2, mode="per_channel", group_size=None)
    assert xh_g.shape == x_rem.shape
    err_g = float(torch.linalg.norm(x_rem - xh_g))
    err_full = float(torch.linalg.norm(x_rem - xh_full))
    assert err_g < err_full, "Smaller group size should reduce or maintain reconstruction error"


def test_matches_analytical_2bit_mse_on_uniform():
    # On Uniform[0, 1], 2-bit asymmetric uniform quantizer has step s=1/3, max err 1/6, MSE = s^2/12 = 1/108 = 0.009259...
    torch.manual_seed(4)
    u = torch.rand(1, 50000, 1)
    u[0, 0, 0] = 0.0
    u[0, 1, 0] = 1.0
    u_hat = fake_quantize_kv(u, bits=2, mode="per_channel")
    mse = float(((u - u_hat) ** 2).mean().item())
    expected = (1.0 / 3.0) ** 2 / 12.0
    assert abs(mse - expected) < 3e-4, f"Expected ~{expected:.5f}, got {mse:.5f}"


if __name__ == "__main__":
    test_axis_broadcasting_vertical_vs_horizontal()
    test_level_counts_and_endpoints()
    test_monotonicity_across_bits()
    test_constant_and_remainder_groups()
    test_matches_analytical_2bit_mse_on_uniform()
    print("ALL 5 QUANTIZATION UNIT TESTS PASSED.")

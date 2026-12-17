import torch
from voltron_lab import GPT, Config, HybridLinear


def test_hybrid_matches_manual_sum():
    torch.manual_seed(0)
    l = HybridLinear(32, 48, rank=4, density=0.05, n_terms=3)
    W = l.weight()
    assert W.shape == (48, 32)
    manual = l.U @ l.V.T
    flat = torch.zeros(48 * 32); flat[l.s_idx] = l.s_val
    manual = manual + flat.view(48, 32)
    i = torch.arange(48).float()[:, None] / 48; j = torch.arange(32).float()[None] / 32
    for k in range(3):
        manual = manual + l.amp[k] * torch.cos(2 * torch.pi * (l.fi[k] * i + l.fj[k] * j) + l.phase[k])
    assert torch.allclose(W, manual, atol=1e-5)


def test_grads_reach_all_three_parts():
    l = HybridLinear(16, 16, rank=2, density=0.1, n_terms=2)
    l(torch.randn(3, 16)).sum().backward()
    for n in ("amp", "U", "V", "s_val"):
        assert getattr(l, n).grad is not None and getattr(l, n).grad.abs().sum() > 0


def test_gpt_forward_and_storage():
    for kind in ("dense", "hybrid"):
        m = GPT(Config(n_layer=1, d_model=64, n_head=2, ctx=16, linear=kind))
        x = torch.randint(0, 256, (2, 16))
        _, loss = m(x, x)
        assert loss.item() > 0
        r = m.storage_report()
        assert (r["linear_storage_ratio"] == 1.0) == (kind == "dense")

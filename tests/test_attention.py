import math

import torch

from lewm.models.encoder import MultiHeadSelfAttention


def attention_by_hand(module: MultiHeadSelfAttention, x: torch.Tensor) -> torch.Tensor:
    """The textbook formula, with every step written out."""
    B, N, D = x.shape

    def split(projection):
        return projection(x).view(B, N, module.num_heads, module.head_dim).transpose(1, 2)

    q, k, v = split(module.query), split(module.key), split(module.value)
    weights = (q @ k.transpose(-2, -1) / math.sqrt(module.head_dim)).softmax(dim=-1)
    out = (weights @ v).transpose(1, 2).reshape(B, N, D)
    return module.out(out)


def test_attention_equals_the_written_out_formula():
    torch.manual_seed(0)
    module = MultiHeadSelfAttention(hidden_size=32, num_heads=4).double().eval()
    x = torch.randn(2, 7, 32, dtype=torch.float64)

    assert torch.allclose(module(x), attention_by_hand(module, x), atol=1e-12)


def test_attention_dropout_is_only_active_in_training():
    torch.manual_seed(0)
    module = MultiHeadSelfAttention(hidden_size=32, num_heads=4, dropout=0.5)
    # switch the output dropout off, to look at the attention dropout alone
    module.out_dropout.p = 0.0
    x = torch.randn(2, 7, 32)

    module.eval()
    assert torch.equal(module(x), module(x))
    assert torch.allclose(module(x), attention_by_hand(module, x), atol=1e-5)

    module.train()
    assert not torch.allclose(module(x), module(x))
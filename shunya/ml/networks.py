"""Ready-made networks. Each maps ``(days, stocks, features)`` to one output per day and stock.

With ``lookback`` the input has a time axis, ``(days, stocks, lookback, features)``, oldest day first. Any
``torch.nn.Module`` with the same input and output works; set ``uses_mask = True`` on it to be called as
``net(x, mask)``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch import nn

NetworkFactory = Callable[[int], nn.Module]


class _Squeeze(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Drop the last axis."""
        return x.squeeze(-1)


def linear() -> NetworkFactory:
    """A weighted sum of the features: the baseline every deeper network has to beat."""
    return lambda n: nn.Sequential(nn.Linear(n, 1), _Squeeze())


def mlp(hidden: Sequence[int] = (32, 16), dropout: float = 0.2) -> NetworkFactory:
    """A feed-forward network that scores each stock on its own."""

    def build(n: int) -> nn.Module:
        layers: list[nn.Module] = []
        for size in hidden:
            layers += [nn.Linear(n, size), nn.LayerNorm(size), nn.GELU(), nn.Dropout(dropout)]
            n = size
        return nn.Sequential(*layers, nn.Linear(n, 1), _Squeeze())

    return build


class _Recurrent(nn.Module):
    def __init__(self, n: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.gru = nn.GRU(n, hidden, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """One score per stock and day from ``(day, stock, step, feature)``."""
        if x.ndim != 4:
            raise ValueError("gru() needs lookback to be set")
        days, stocks, steps, n = x.shape
        _, last = self.gru(x.reshape(days * stocks, steps, n))
        return self.head(last[-1]).reshape(days, stocks)


def gru(hidden: int = 32, dropout: float = 0.2) -> NetworkFactory:
    """A recurrent network that reads the last ``lookback`` days of each stock."""
    return lambda n: _Recurrent(n, hidden, dropout)


class _CrossAttention(nn.Module):
    uses_mask = True

    def __init__(self, n: int, width: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.embed = nn.Linear(n, width)
        self.block = nn.TransformerEncoderLayer(
            width, heads, 2 * width, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """One score per stock and day; ``mask`` marks the stocks that exist."""
        # A day without stocks would give attention nothing to look at, and NaN; let it see itself instead.
        hidden = ~mask & mask.any(-1, keepdim=True)
        return self.head(self.block(self.embed(x), src_key_padding_mask=hidden)).squeeze(-1)


def attention(width: int = 32, heads: int = 4, dropout: float = 0.2) -> NetworkFactory:
    """A transformer layer across the stocks of a day, so a stock's score depends on the others."""
    return lambda n: _CrossAttention(n, width, heads, dropout)


def run(net: nn.Module, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Call ``net`` and check its output shape."""
    out = net(x, mask) if getattr(net, "uses_mask", False) else net(x)
    if out.shape != mask.shape:
        raise ValueError(f"the network must return one value per day and stock {tuple(mask.shape)}, got {tuple(out.shape)}")
    return out


def describe(net: nn.Module) -> dict[str, object]:
    """Printable architecture and its size."""
    return {
        "text": str(net),
        "parameters": sum(p.numel() for p in net.parameters() if p.requires_grad),
        "layers": [
            {"name": name or "network", "type": type(m).__name__, "parameters": sum(p.numel() for p in m.parameters())}
            for name, m in net.named_modules()
            if not list(m.children()) and not isinstance(m, _Squeeze)
        ],
    }

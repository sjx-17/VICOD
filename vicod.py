"""Minimal reference implementation derived from the VICOD manuscript.

This is not the original experimental source code or a trained model.
"""
import torch
from torch import nn
from torch.nn import functional as F


class VICOD(nn.Module):
    """Classify one query per episode from precomputed visual features.

    Labels are episode-local integers in [0, n_way). Logits use the same
    local ordering; the caller is responsible for mapping them to classes.
    """

    def __init__(self, max_ways: int = 4):
        super().__init__()
        if max_ways < 2:
            raise ValueError("max_ways must be at least 2")
        self.max_ways = max_ways
        self.visual_proj = nn.Linear(768, 512)
        self.label_proj = nn.Linear(max_ways, 512)
        layer = nn.TransformerEncoderLayer(
            d_model=1024, nhead=4, dim_feedforward=2048,
            dropout=0.2, batch_first=True,
        )
        self.learner = nn.TransformerEncoder(layer, num_layers=4)
        self.head = nn.Sequential(
            nn.Linear(1024, 512), nn.GELU(), nn.Linear(512, max_ways)
        )

    def forward(self, support: torch.Tensor, labels: torch.Tensor,
                query: torch.Tensor, n_way: int) -> torch.Tensor:
        """support: [B, S, 768]; labels: [B, S]; query: [B, 768]."""
        if not isinstance(n_way, int) or not 2 <= n_way <= self.max_ways:
            raise ValueError("n_way must be between 2 and max_ways")
        if support.ndim != 3 or support.size(-1) != 768:
            raise ValueError("support must have shape [B, S, 768]")
        b, s, _ = support.shape
        if b == 0 or s < n_way or labels.shape != (b, s):
            raise ValueError("invalid support or label shape")
        if query.shape != (b, 768):
            raise ValueError("query must have shape [B, 768]")
        if labels.dtype != torch.long:
            raise TypeError("labels must have dtype torch.long")
        if bool(((labels < 0) | (labels >= n_way)).any()):
            raise ValueError("labels must be episode-local indices")
        one_hot = F.one_hot(labels, self.max_ways).to(dtype=support.dtype)
        if not bool((one_hot[..., :n_way].sum(dim=1) > 0).all()):
            raise ValueError("each active class needs a support example")
        masked = support.new_full((b, 1, self.max_ways), -1)
        visual = torch.cat((support, query.unsqueeze(1)), dim=1)
        label_tokens = torch.cat((one_hot, masked), dim=1)
        tokens = torch.cat((self.visual_proj(visual),
                            self.label_proj(label_tokens)), dim=-1)
        contextual = self.learner(tokens)
        return self.head(contextual[:, -1, :])[:, :n_way]

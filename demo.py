"""Smoke test on synthetic features; no clinical or accuracy claims."""
import torch
from vicod import VICOD


def main():
    torch.manual_seed(47)
    model = VICOD(max_ways=4).eval()
    for ways, shots in [(4, 5), (2, 2)]:
        support = torch.randn(1, ways * shots, 768)
        labels = torch.arange(ways).repeat_interleave(shots).unsqueeze(0)
        query = torch.randn(1, 768)
        with torch.inference_mode():
            logits = model(support, labels, query, n_way=ways)
            assert logits.shape == (1, ways)
            assert torch.isfinite(logits).all()
        print(f"{ways}-way {shots}-shot: logits {tuple(logits.shape)}")
    print("Synthetic forward-pass smoke test passed.")


if __name__ == "__main__":
    main()

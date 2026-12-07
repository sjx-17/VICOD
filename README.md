# VICOD: Visual In-Context Learning for Ophthalmic Diagnosis

VICOD conditions ophthalmic classification on labeled visual examples. The method combines frozen visual representations and episode-local labels, then uses a Transformer-based in-context learner to predict the query label.

## Release Status

This initial repository contains a minimal PyTorch reference implementation derived from the manuscript and a synthetic-feature demo. It is not the original experimental code, and equivalence to the original training implementation and reported results has not yet been verified. The full training pipeline, clinical data, trained checkpoints, and baseline experiments are not included in this release.

## Quick Start

```bash
pip install -r requirements.txt
python demo.py
```

The demo runs randomly initialized weights on synthetic 768-dimensional features in 4-way 5-shot and 2-way 2-shot settings. It checks output shapes and finite logits only; it does not reproduce the paper's metrics or provide a clinically valid diagnosis.

## Implementation Notes

The reference model uses the visual and label projections, concatenated 1024-dimensional tokens, and four-layer bidirectional Transformer encoder described in the paper. It accepts precomputed features, rather than raw images. The frozen VisionFM encoder and its weights are not redistributed here.

To accommodate the paper's 4-way training and 2-way evaluation settings with a fixed label projection, this reference uses four label slots by default, an all-minus-one query label vector before projection, and the first `n_way` output logits. Linear projections and a two-layer GELU prediction head are reference implementation choices; these details have not been checked against the original source. Labels are zero-indexed within each episode.

## Data Availability

The fundus fluorescein angiography (FFA) dataset used in this study is not publicly available at present. The approval process for data sharing is currently ongoing. Any future release of the dataset will be subject to the required institutional approvals and applicable patient privacy and data protection requirements.

## Model Weights

Trained VICOD checkpoints are not publicly available at present.

## License

A code license has not yet been selected. No additional permissions to use, modify, or redistribute this code are granted by this README.

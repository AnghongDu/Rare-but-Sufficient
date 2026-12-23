# Rare but Sufficient

**Extremely Sparse Native Supports in Frozen Vision Representations** · ICLR 2027

Anghong Du, Junkai Liu, Le Zhang · University of Birmingham

[Project page](https://anghongdu.github.io/Rare-but-Sufficient/) · [Paper](https://arxiv.org/abs/2612.14001) · [OpenReview](https://openreview.net/forum?id=yW1ozHEaaK) · [MIT License](LICENSE)

PA-BFE searches for a fixed subset of native feature maps. It ranks channels by knockout loss and tests each proposed deletion by training a fresh decoder.

## Setup

Use Python 3.10+ and PyTorch 2.5 or later within the 2.x series.

```bash
python -m pip install -e .
```

Provide cached frozen features and segmentation labels in the [documented format](guides/DATA.md). Set the cache path in the dataset config. The examples use CUDA by default.

## Search and evaluate

```bash
python -m rare_support search --config configs/acdc.json --output runs/acdc
python -m rare_support evaluate --cache data/acdc --checkpoint runs/acdc/selected.pt
```

Search starts from all channels by default. To use a Dense-STG proposal, pass its output to `--initial`.

```bash
python -m rare_support stg --config configs/acdc.json --regularization 0.001 --output initial.json
python -m rare_support search --config configs/acdc.json --initial initial.json --output runs/stg_start
```

## Train the published ACDC support

```bash
python -m rare_support train --config configs/acdc.json --channels 26,30,122,257 --output runs/fixed.pt
python -m rare_support evaluate --cache data/acdc --checkpoint runs/fixed.pt
```

<p align="center">
  <a href="https://anghongdu.github.io/Rare-but-Sufficient/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset=".github/readme/cover-dark.png">
      <img src=".github/readme/cover.png" width="100%" alt="Rare but Sufficient: Extremely Sparse Native Supports in Frozen Vision Representations · ICLR 2027 · Anghong Du, Junkai Liu and Le Zhang · University of Birmingham">
    </picture>
  </a>
</p>

<p align="center">
  <a href="https://anghongdu.github.io/Rare-but-Sufficient/"><img src=".github/readme/project.png" height="46" alt="Project Page"></a>&nbsp;
  <a href="https://arxiv.org/pdf/2612.14001"><img src=".github/readme/paper.png" height="46" alt="Paper"></a>&nbsp;
  <a href="https://anghongdu.github.io/Rare-but-Sufficient/#overview-video"><img src=".github/readme/video.png" height="46" alt="Video"></a>&nbsp;
  <a href="https://openreview.net/forum?id=yW1ozHEaaK"><img src=".github/readme/review.png" height="46" alt="OpenReview"></a>&nbsp;
  <a href="#citation"><img src=".github/readme/cite.png" height="46" alt="BibTeX"></a>
</p>

<p align="center">
  <a href="https://anghongdu.github.io/Rare-but-Sufficient/#method">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset=".github/readme/support-dark.webp">
      <img src=".github/readme/support.webp" width="100%" alt="PA-BFE selects channels 26, 30, 122 and 257 from 384 frozen DINOv3 feature maps. A U-Net trained on those four retains 95.2% of full-model Dice on the ACDC test set.">
    </picture>
  </a>
</p>

How much of a frozen vision encoder does a segmentation model need? On **ACDC**, a U-Net trained on just **four fixed channels** scores **0.772 Dice** on unseen patients, compared with 0.811 using all 384.

[PA-BFE](rare_support/search.py) ranks channels by the change in loss when each map is zeroed out. It then removes candidate channels and trains a fresh decoder. On ACDC, it accepts a deletion if development Dice drops by at most 0.020 relative to the full model.

## Quick start

Use Python 3.10+ and PyTorch 2.5 or later in the 2.x series. The examples use CUDA by default.

```bash
git clone https://github.com/AnghongDu/Rare-but-Sufficient.git
cd Rare-but-Sufficient
python -m pip install -e .
```

Prepare frozen feature maps and segmentation labels in the [cache format](guides/DATA.md). Place the cache in `data/acdc` or update the path in [acdc.json](configs/acdc.json) and the evaluation command below.

### Train the four-channel support

Use the published ACDC indices to skip the search and train a new decoder.

```bash
python -m rare_support train --config configs/acdc.json \
  --channels 26,30,122,257 --output runs/fixed.pt
python -m rare_support evaluate --cache data/acdc --checkpoint runs/fixed.pt
```

### Search from all 384 channels

```bash
python -m rare_support search --config configs/acdc.json --output runs/acdc
python -m rare_support evaluate --cache data/acdc --checkpoint runs/acdc/selected.pt
```

The search writes the selected indices to `runs/acdc/support.json` and saves both the full and selected decoders.

<details>
<summary><strong>Optional · Start from a Dense-STG proposal</strong></summary>

Pass the proposed channel indices to PA-BFE with `--initial`.

```bash
python -m rare_support stg --config configs/acdc.json \
  --regularization 0.001 --output initial.json
python -m rare_support search --config configs/acdc.json \
  --initial initial.json --output runs/stg_start
```

</details>

## Segmentation examples

Each row compares predictions for one image. The random support uses the same number of channels as the selected support.

| Dataset | Ground truth | Full · 384 | Selected | Random |
|:--|:--:|:--:|:--:|:--:|
| **ACDC**<br>4 channels | ![Cardiac MRI reference](docs/assets/ex0.webp) | ![Full](docs/assets/ex1.webp) | ![Selected](docs/assets/ex2.webp) | ![Random](docs/assets/ex3.webp) |
| **COCO**<br>148 channels | ![Sheep reference](docs/assets/ex12.webp) | ![Full](docs/assets/ex13.webp) | ![Selected](docs/assets/ex14.webp) | ![Random](docs/assets/ex15.webp) |
| **ADE20K**<br>106 channels | ![Street reference](docs/assets/ex28.webp) | ![Full](docs/assets/ex29.webp) | ![Selected](docs/assets/ex30.webp) | ![Random](docs/assets/ex31.webp) |

[Compare test scores across six datasets](https://anghongdu.github.io/Rare-but-Sufficient/#results) · [Explore all examples](https://anghongdu.github.io/Rare-but-Sufficient/#examples)

## Citation

```bibtex
@article{du2026rare,
  title   = {Rare but Sufficient: Extremely Sparse Native Supports
             in Frozen Vision Representations},
  author  = {Du, Anghong and Liu, Junkai and Zhang, Le},
  journal = {arXiv preprint arXiv:2612.14001},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.14001}
}
```

[arXiv](https://arxiv.org/abs/2612.14001) · [MIT License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)

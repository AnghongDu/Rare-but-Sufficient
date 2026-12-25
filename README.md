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

[PA-BFE](search.py) ranks channels by the increase in development loss when each mean-centered map is set to zero. For each proposed deletion, a fresh decoder is trained on the remaining maps. In the primary ACDC search, a deletion passes if development Dice drops by no more than 0.020 relative to the full decoder.

## ACDC training code

Use Python 3.10+, NumPy 1.26+ and PyTorch 2.5 or later in the 2.x series. In both `data/acdc/train/` and `data/acdc/val/`, store frozen features in `features.npy` with shape `[N, C, H, W]` and integer masks in `labels.npy` with shape `[N, H, W]` and class IDs 0–3.

| File | Purpose |
| --- | --- |
| [train_stg.py](train_stg.py) | Train Dense-STG. The final gates at or above 0.5 define a candidate support. |
| [train.py](train.py) | Train a fresh decoder on one supplied support and return the model with the highest development Dice and its score. |
| [search.py](search.py) | Rank channel knockouts and run PA-BFE with caller-supplied evaluation and ranking functions. |
| [models.py](models.py) | U-Net, Transformer, pointwise MLP and Local CNN decoders. |
| [random_support.py](random_support.py) | Sample 512 distinct controls of the same width, excluding the supplied support. The default seeds reproduce the 4- and 13-channel ACDC panels. |

Import `Trainer` from `train` and create `trainer = Trainer("data/acdc")` once. Each call to `trainer.train_unet(candidate)` trains a new U-Net on the supplied native indices. For example, import `Transformer` from `models` and call `trainer.train_decoder(candidate, decoder=Transformer)` to train the query decoder on the same support.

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

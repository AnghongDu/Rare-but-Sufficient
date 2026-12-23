# Frozen feature cache

```text
data/acdc/
  dataset.json
  train/features.npy
  train/labels.npy
  val/features.npy
  val/labels.npy
  test/features.npy
  test/labels.npy
```

* Features are floating-point arrays `[N,C,H,W]` containing the frozen encoder's original spatial feature maps. They are memory-mapped; batches gather the chosen native channels and subtract their training means.
* Labels are integer arrays `[N,H,W]`. Label resolution can differ from feature resolution; the reader logits are bilinearly resized to the label grid.
* Each split can include `records.json`, either a list or `{"records": [...]}`, with one `patient_id` or `subject_id` per image. Supplied patient identities are checked for overlap between splits.

For medical segmentation with background `0`:

```json
{"num_classes": 4, "metric": "image", "layout": "NCHW"}
```

`image` computes foreground-class Dice within each image, then averages images. A class with empty prediction and empty target receives one; exactly one empty mask receives zero.

For natural-image category segmentation, use `metric: "pooled"`. Counts are pooled across the whole split before averaging foreground-category Dice. Set `ignore_index: 0` for ADE20K void pixels; leave it unset for COCO's supervised background. Specify an evaluated category list with `foreground_classes` in the training configuration and, when needed, `test_foreground_classes` in `dataset.json` or `evaluate --foreground-classes 1,2,3`. The segmentation loss uses all supervised foreground classes independently of this evaluation list.

The training mean and inverse-square-root class weights are calculated from training arrays once. Weights have mean one over supervised classes. The checkpoint stores both vectors for later evaluation.

To use an existing cache with different filenames or layout, set these fields in `dataset.json`:

```json
{
  "num_classes": 4,
  "metric": "image",
  "layout": "NHWC",
  "feature_file": "patch_features.npy",
  "label_file": "mask32.npy"
}
```

Keep encoder preprocessing, native channel coordinates, patient splits, foreground categories and metric aggregation fixed within each Full-versus-support comparison. Freeze the final support before evaluating the test split.

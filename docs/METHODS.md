# Methods and experiment log

Street-scene semantic segmentation with DINOv3 ViT-S/16 on BDD100K and Mapillary Vistas v2.0.
This file records every method tried: what it is, why it was tried, the exact configuration,
the result, the source it follows, and its caveats. It is the source for the final report.

Last updated: 2026-12-16.

## 0. Common setup

**Task.** Five classes: road, pole, traffic sign, traffic light, other. Label 255 = ignore.

**Data** (`street_scene_5k/*_5k.zip`, built with seed 42, images capped at 1024 px on the long side):

| Dataset | Train | Val | Typical size | Notes |
|---|---|---|---|---|
| BDD100K | 5,000 (random sample of official train) | 998 (official val) | 1024 x 576 (16:9) | |
| Mapillary Vistas v2.0 | 5,000 (random sample of official train) | 2,000 (official val) | 82% 1024 x 768 (4:3) | mixed sizes |

Held-out test sets: `street_scene_test/`. Final numbers for the report should come from these;
validation is used for decisions.

**Class balance (BDD).** Pixel share: road 25%, pole 1.12%, sign 0.27-0.33%, light 0.16%,
other 73%. Median object width at 1024 px: pole 7 px, sign 15 px, light 11 px. At 640 px
width, 82% of poles, 74% of signs and 87% of lights are narrower than one 16-px ViT patch (BDD 5k training masks; tools/audit/object_widths.py).
This is why thin classes are the hard part of the problem.

**Metric** (`dinov3_stack/src/img_seg/metrics.py`). One confusion matrix accumulated over the
whole dataset; per-class IoU = TP / (TP + FP + FN); a class absent from both prediction and
ground truth is NaN (not 0); mIoU = nanmean. Ignore pixels excluded. Reported at native mask
resolution (`evaluate_segmentation.py --mask-res native`) unless stated otherwise.

**Backbone.** DINOv3 ViT-S/16 (`dinov3_vits16_pretrain_lvd1689m`, 21.6M parameters):
12 blocks, width 384, 6 heads, RoPE position encoding, 4 register tokens.

**Hardware.** Google Colab, NVIDIA L4 (22 GB). Two accounts run in parallel.

## 1. Metric fix (evaluation bug)

**What.** The tutorial code (`sovit-123/dinov3_stack`, adapted from ESPNet's `IOUEval`)
averaged IoU per batch, scored classes absent from a batch as 0, and had an off-by-one.
Rewritten as a dataset-wide confusion matrix (section 0). A user-found follow-up bug
(`ignore_index` stored but not applied) was also fixed; a self-check covers both.

**Effect.** Same model (320 x 320, last layer, batch 2, lr 1e-4, best epoch 25):
reported mIoU 0.418 -> true mIoU **0.478**. All numbers below use the fixed metric.

**Caveat.** Earlier logs before the fix are not comparable.

## 2. Frozen backbone + linear-style head (tutorial baseline)

**What.** DINOv3 frozen; features from the last block (`last`, 384 channels) or blocks
[3, 5, 7, 11] concatenated (`multi`, 1,536 channels); head = 3x3 conv (256) + ReLU + 1x1 conv,
predicting at 1/16 resolution, upsampled bilinearly. Code: `src/img_seg/model.py`, `SimpleDecoder`.

**Source.** `sovit-123/dinov3_stack` tutorial. Meta's own linear evaluation uses the last
layer with BatchNorm + 1x1 conv (`dinov3/eval/segmentation/models/heads/linear_head.py`).

### 2a. Resolution and feature-layer pilot (5 epochs, batch 2, lr 1e-4)

| Run | mIoU | pole | sign | light | Train time |
|---|---|---|---|---|---|
| 320 x 320, last | 0.4287 | 0.050 | 0.178 | 0.039 | 6.1 min |
| 640 x 368, last | 0.5092 | 0.214 | 0.298 | 0.141 | 7.0 min |
| 640 x 368, multi | 0.5170 | 0.171 | 0.264 | 0.261 | 7.3 min |

**Finding.** Input resolution is the largest single factor (+0.08). Multi-layer vs last layer
was inconclusive at 5 epochs; `multi` kept (it is also the upstream default).

### 2b. Training recipe (640 x 368, multi)

Batch 16, AdamW lr 1e-3 (linear scaling from batch 2 / lr 1e-4 is about 8e-4), weight decay
1e-4, 50 epochs, lr x0.1 after epoch 35, cross-entropy. 313 steps/epoch, about 69 min.

| Checkpoint | mIoU | road | pole | sign | light | other |
|---|---|---|---|---|---|---|
| Final model (epoch 50) | **0.5647** | 0.9435 | 0.2293 | 0.3547 | 0.3317 | 0.9643 |
| Best val IoU (epoch 19) | 0.5733 | 0.938 | 0.266 | 0.371 | 0.330 | 0.962 |

**Rule adopted.** Report the final model, not the best validation epoch (the best epoch is a
single spike selected on the validation set, so it is optimistic).

**Diagnosis.** Thin classes were heavily under-predicted (pole predicted at 0.24x its true
pixel count; precision 0.55 / recall 0.34).

## 3. Loss functions for class imbalance (10 epochs, 640 x 368, multi, simple head)

**What.** (a) Cross-entropy; (b) OHEM: cross-entropy on hard pixels only (ground-truth
probability below 0.7, at least 10% of valid pixels kept), following MMSegmentation's
`OHEMPixelSampler`; (c) Dice loss, using Meta DINOv3's `binary_dice_loss`
(`dinov3/eval/segmentation/loss.py`) per class with a valid-pixel mask.
Code: `src/img_seg/losses.py`.

| Loss | mIoU | road | pole | sign | light | other |
|---|---|---|---|---|---|---|
| Cross-entropy | **0.5397** | 0.940 | 0.179 | 0.329 | 0.288 | 0.963 |
| OHEM | 0.5189 | 0.939 | 0.121 | 0.302 | 0.271 | 0.962 |
| Dice | about 0.421 (training-log validation, epoch 10; unstable) | | | | | |

**Finding.** Cross-entropy wins. OHEM raised precision but lowered recall (87% of pole pixels
still went to "other"). Conclusion: the bottleneck is not the loss weighting but the head's
1/16 output grid, which cannot represent objects narrower than a patch.

**Published practice.** Meta's DINOv3 segmentation config and MMSegmentation's standard
configs use plain cross-entropy; OHEM is common in real-time Cityscapes models; Dice + BCE in
mask-classification heads. (Only Meta's config was checked directly; the rest is from memory.)

## 4. Detail decoder at 1/4 resolution (frozen backbone)

**What.** A head that predicts at 1/4 resolution instead of 1/16 (`DetailDecoder` in
`src/img_seg/model.py`, 4.04M parameters):
- semantic path: 3x3 conv (1,536 -> 256) at 1/16, upsample to 1/8, conv (-> 128),
  upsample to 1/4, conv (-> 64);
- detail path from the RGB image: two stride-2 convs (3 -> 32 -> 64) and one conv, giving
  1/4-resolution edge features the ViT patch grid lacks;
- fuse (concatenate, conv 128 -> 64), 1x1 classifier.
All convs use GroupNorm (no BatchNorm), so heads can later be averaged (merged).

**Source / inspiration.** Combining coarse semantic features with high-resolution low-level
features follows DeepLabv3+ (Chen et al., ECCV 2018) and the detail branch of BiSeNet
(Yu et al., ECCV 2018). The exact head is our own design.

**Configuration.** 1024 x 576 (native BDD size), multi, cross-entropy, batch 16, lr 1e-3,
50 epochs, lr x0.1 after epoch 35. About 5.2 min/epoch, 4.4 h on the L4 (fp32).

| Model (BDD val, native) | mIoU | road | pole | sign | light | other |
|---|---|---|---|---|---|---|
| Frozen 640, simple head (final) | 0.5647 | 0.9435 | 0.2293 | 0.3547 | 0.3317 | 0.9643 |
| **Frozen 1024, detail head (final)** | **0.6747** | 0.9507 | 0.4833 | 0.4810 | 0.4871 | 0.9717 |

The final model was also the best-validation-IoU model (the best came after the lr drop).

**Finding.** +0.11 mIoU; pole IoU doubled (0.23 -> 0.48). Confirms the diagnosis in section 3.

**Caveat.** Two things changed at once (resolution 640 -> 1024 and the head). The 5-epoch pilot
shows resolution alone gives a large gain; an ablation (1024 + simple head) would separate them.

## 5. Published baseline: DINOv3 EoMT fine-tuned on Cityscapes (zero-shot)

**What.** LightlyTrain's `dinov3/vits16-eomt-cityscapes`: the same DINOv3 ViT-S/16 backbone,
fully fine-tuned on Cityscapes with an EoMT head (78.6 mIoU on Cityscapes val, per LightlyTrain).
EoMT ("Encoder-only Mask Transformer", Kerssies et al., CVPR 2025) adds learnable queries to the
last ViT blocks and predicts masks + classes, with no separate decoder.
Cityscapes' 19 classes are mapped to ours by name (road, pole, traffic light, traffic sign;
the other 15 -> other). Inference: short side resized to 1024, 1024 x 1024 tiles.
No training on our data.

**Source.** `lightly-ai/lightly-train` (AGPL-3.0; commercial license available). Checkpoint
downloaded automatically. Evaluated with our metric, one image at a time.

| Dataset (val, native) | mIoU | road | pole | sign | light | other | ms/image |
|---|---|---|---|---|---|---|---|
| BDD100K (998) | **0.7009** | 0.944 | 0.554 | 0.492 | 0.543 | 0.971 | 219 |
| Mapillary (2,000) | **0.6764** | 0.737 | 0.543 | 0.598 | 0.603 | 0.902 | 223 |

(ms/image includes reading the image from disk; L4 GPU.) The optimisation study (latency_study.py, report section 9) ran on a local RTX 2060 SUPER with images decoded in advance; at batch size 1 the gain is 349 -> 115 ms (3.0x).

**Findings.** Without seeing BDD, it beats our best frozen model on BDD (0.701 vs 0.675).
Mapillary road was low (precision 0.75, recall 0.98). Section 6 confirms the cause: our
Mapillary preparation put lane markings and crosswalks in "other". The Mapillary numbers in
this table use that old mapping; with the corrected mapping the zero-shot model scores 0.713
on the Mapillary test set (section 8).

## 6. Label audit (2026-12-16): the Mapillary road mapping and corrupted BDD masks

Before scoring on the test sets, the class mappings and masks of both datasets were audited.
Scripts: `dinov3_stack/tools/audit/`.

**Mapillary road mapping (fixed).** Our first preparation mapped Mapillary's lane-marking and
crosswalk classes to "other", while BDD100K and Cityscapes label them road. A model trained
on BDD or Cityscapes was therefore penalized on Mapillary for predicting road where the
markings are. Mapping v2, decided on Mapillary **validation** only:
- road: `construction--flat--road`, all evaluated lane-marking classes, plain crosswalk,
  manhole, catch basin, pothole, bike lane, service lane, road shoulder, parking aisle;
- ignore (255): parking, driveway, pedestrian area (labelled inconsistently between datasets).

The 5k training sets and test sets were rebuilt, and the Mapillary specialist was retrained.
All cross-dataset results from before this fix are invalid; they are archived in
`outputs/roadv1/`. Every Mapillary number below uses mapping v2.

**Corrupted BDD100K masks (reported, not fixed).** About 1.8% of BDD100K's official train
split has masks where whole regions carry the wrong class ID (for example, sky labelled as
traffic light). 92 such masks are in our 5k training set and **36 of the 1,913 test
masks**. They explain about 60% of the gap between BDD validation and test scores. The flag
rule uses the mask only (never a model's prediction), so it does not favour any model.
BDD test results are reported twice: all 1,913 images, and "clean" (1,877). The 92 training
masks were kept, so every model saw the same BDD data.

**Also found, not changed:** sign gantries (the overhead structure) are labelled "traffic
sign" in one dataset's convention and structure in the other's; this is a second, smaller
definition mismatch visible in the error analysis (section 10).

## 7. Full fine-tuning of the published model

**What.** Fine-tune `dinov3/vits16-eomt-cityscapes` with our 5 classes. The class head is
re-initialized (19 -> 5 classes); backbone, queries and mask head keep their weights.
LightlyTrain's default EoMT recipe: 1024 x 1024 crops, scale jitter 0.5-2.0, horizontal flip,
colour jitter; AdamW lr 1e-4 scaled by sqrt(batch / 16), layer-wise lr decay 0.8, weight
decay 0.05, two-phase warm-up (head only for 500 steps, then backbone warm-up to step
1000), polynomial decay; masked-attention annealing; bf16 mixed precision.
Code: `src/img_seg/lightly_finetune.py`. The **last** checkpoint is reported, never the best
validation step.

| Model | Training data | Steps x images | Notebook |
|---|---|---|---|
| BDD-only specialist | BDD 5k | 3,000 x 8 | `finetune_bdd.ipynb` |
| Mapillary-only specialist | Mapillary 5k (mapping v2) | 3,000 x 8 | `finetune_mapillary.ipynb` |
| Joint | both 5k sets pooled (10k images) | 6,000 x 8 | `finetune_joint.ipynb` |

8 images per step = 4 per chunk x 2 accumulation (8 per chunk ran out of memory on the L4).
The joint model gets the two specialists' budget combined, so it sees each dataset about as
often as each specialist saw its own. Compared with a single specialist it used twice the
compute; compared with "train two specialists, then merge" it used the same.

**Validation, our metric (full validation sets):**

| Model | BDD val (998) | Mapillary val (2,000) |
|---|---|---|
| BDD-only | 0.748 | |
| Mapillary-only | | 0.796 |
| Joint | 0.764 | 0.795 |

## 8. LoRA on the frozen-backbone pipeline (result: dropped)

Implemented and verified as described in the 2026-12-15 version of this file
(`METHODS_2026-12-15_backup.md`, section 7): r = 32 on the fused qkv layers, numerically
identical to Microsoft `loralib`. Trained on BDD with the 1/4-resolution detail head,
20 epochs, bf16.

| Model (BDD val) | mIoU | road | pole | sign | light | other |
|---|---|---|---|---|---|---|
| Frozen backbone + detail head, 50 epochs fp32 | 0.675 | 0.951 | 0.483 | 0.481 | 0.487 | 0.972 |
| LoRA r = 32 + detail head, 20 epochs bf16 (final) | 0.651 | 0.955 | 0.437 | 0.464 | 0.426 | 0.973 |
| Zero-shot EoMT (Cityscapes), no training | 0.701 | | | | | |
| EoMT fully fine-tuned on BDD | 0.748 | | | | | |

**Decision.** LoRA did not beat the frozen model in its 20-epoch budget, and the published
EoMT model beat both without training. All later work uses full fine-tuning of EoMT.
(Not a fair test of LoRA: fewer epochs and bf16. It was not pursued because EoMT was 0.07 ahead.)

## 9. Combining the specialists without retraining, against joint training

Notebook `ensemble_merge.ipynb`, code `src/img_seg/ensemble.py`. Both specialists start from
the same checkpoint, which is what makes weight merging possible.

| Method | What it does | Cost | Source |
|---|---|---|---|
| Linear merge | weights = alpha x BDD + (1 - alpha) x Mapillary | 1 pass | Model soups (Wortsman et al., ICML 2022) |
| TIES merge | keep the largest 20% of each fine-tune's change, resolve sign conflicts, add lambda x the result to the shared start | 1 pass | Yadav et al., NeurIPS 2023 |
| Output ensemble | average the two models' class probabilities (equal, or one weight per class) | 2 passes | |

**Selection on validation** (300 images per dataset, evenly spaced; mean of the two mIoUs):
linear merge alpha = 0.3 (0.768; the curve is flat from 0.2 to 0.5); TIES lambda = 1.0 (0.761);
per-class ensemble weights for BDD: road 0.25, pole 0, sign 1, light 0.5, other 0
(0.771 vs 0.766 for equal weights). Only these settings were scored on test, once.

### Final test results

Five-class mIoU; in brackets, the four-class mean without "other". Per-image confusion
matrices are saved (`outputs/test_results.json`), so every comparison has a paired bootstrap
95% interval over test images (2,000 resamples; `tools/audit/final_test.py`;
full output `outputs/final_results_with_ci.txt`). Time = end-to-end wall time per image
(reading, resizing, tiling, prediction) on an L4, one image at a time.

| Model | Mapillary (2,000) | BDD all (1,913) | BDD clean (1,877) | ms / image |
|---|---|---|---|---|
| Zero-shot (Cityscapes) | 0.713 (0.654) | 0.613 (0.527) | 0.663 (0.589) | 224-228 |
| BDD-only | 0.731 (0.675) | 0.660 (0.584) | 0.717 (0.655) | 218-223 |
| Mapillary-only | **0.791** (0.745) | 0.648 (0.571) | 0.702 (0.638) | 219-223 |
| **Joint** | **0.791** (0.745) | **0.669** (0.596) | **0.727** (0.667) | 219-222 |
| Linear merge, alpha = 0.3 | 0.785 (0.738) | 0.656 (0.580) | 0.712 (0.649) | 217-222 |
| TIES, lambda = 1.0 | 0.769 (0.718) | 0.650 (0.573) | 0.706 (0.642) | 218-222 |
| Ensemble, equal weights | 0.778 (0.729) | 0.661 (0.587) | 0.719 (0.658) | 425-430 |
| Ensemble, per-class weights | 0.786 (0.739) | 0.659 (0.584) | 0.714 (0.653) | 426-430 |

**Differences from the joint model (five-class mIoU, 95% interval):**

| Model - Joint | Mapillary | BDD all | BDD clean |
|---|---|---|---|
| Linear merge | -0.006 [-0.010, -0.002] | -0.013 [-0.018, -0.009] | -0.015 [-0.020, -0.010] |
| TIES | -0.023 [-0.027, -0.017] | -0.019 [-0.026, -0.013] | -0.020 [-0.029, -0.013] |
| Ensemble, equal | -0.013 [-0.017, -0.009] | -0.008 [-0.011, -0.004] | -0.007 [-0.011, -0.004] |
| Ensemble, per-class | -0.005 [-0.008, -0.001] | -0.011 [-0.015, -0.006] | -0.012 [-0.017, -0.008] |

Joint against the specialists: on BDD, joint - BDD-only = +0.009 [+0.007, +0.012];
on Mapillary, joint and Mapillary-only are tied.

**Findings.**
1. **Joint training is best everywhere,** significantly, and costs one forward pass. Adding
   Mapillary data helped on BDD rather than hurting it.
2. **If the data cannot be pooled** (for example, licences or a model received from another
   team), the linear merge is the choice: one model, the speed of one model, 0.6-1.5 points
   behind joint. It beats the BDD specialist on Mapillary by 5.4 points and loses 0.4-0.5 on
   BDD (not significant on all BDD images).
3. **The ensembles cost twice the time and are not better than the linear merge.** On
   Mapillary the per-class ensemble ties the merge; on BDD the equal ensemble is 0.5 points
   ahead of it. Neither reaches joint.
4. **TIES is worse than the plain average here.** Its trimming is designed for merging
   many tasks; with two closely related tasks, discarding 80% of each update loses information.
5. Every fine-tuned model beats zero-shot, by 2-8 points; domain data matters more than how
   the models are combined.

## 10. Error analysis (joint model and specialists, test sets)

Scripts: `tools/audit/error_analysis.py`, `error_report.py`, `error_figures.py`.
Output: `outputs/error_analysis/` (`report.txt`, `objects_by_size.png`, example sheets).
An object = an 8-connected component of one class in the ground truth; "found" = at least
50% of its pixels predicted as the right class.

- **Small objects are the failure.** Objects larger than 32 x 32 px are found 76-97% of the
  time by the fine-tuned models; below 8 x 8 px, 3-45%. On Mapillary, 54% of pole objects
  are below 8 x 8 px.
- **Misses become "other", not another class.** Confusion between pole, sign and light is
  1-3% of their pixels; 13-33% of their pixels go to "other" (joint model).
- **The specialists fail differently.** The BDD-only model is cautious on poles (36% of BDD
  poles found vs 50% for Mapillary-only, but the fewest false alarms: 54 vs 115 per 100
  images). On Mapillary it raises twice as many false sign alarms (129 per 100 images, vs
  about 60), mostly advertisement boards and the backs of traffic signs.
- **Night is hard for every model:** 61 night images of BDD clean score 16-21 points below
  day. The models do not differ significantly at night (for example, joint - BDD-only
  +0.001 [-0.012, +0.016]); 61 images is too few to separate them.
- **The worst-scoring BDD images are mostly label errors,** which is how the corrupted
  masks in section 6 were found.

## 11. Mapping prototype: from a phone video to map objects

Goal: show how the segmentation feeds a map. Input: my own 78-second iPhone video of a drive
through downtown Chicago (the Loop), recorded on 9 July 2025 (Plymouth Ct north, Jackson Blvd east, State St south). No GPS log.
Scripts: `dinov3_stack/tools/loop_map/`. Outputs: `outputs/loop_map/`. Run locally
(RTX 2060 SUPER, 8 GB).

**Pipeline.**
1. Frames: top 57% of each frame (removes the dashboard), 1024 px wide.
2. Segmentation: the joint model on every frame (30 fps for the video, 3 fps for mapping).
3. 3D: VGGT-1B (Wang et al., CVPR 2025; non-commercial licence) estimates each frame's
   camera pose and per-pixel depth from 18 frames at a time (fp16 trunk, fp32 heads; 6.8 GB).
4. Georeferencing: the camera path of each stretch is placed on the map with a 2-point
   similarity transform, using two frames where the car is at a known intersection
   (OpenStreetMap nodes). The ground plane is fitted to road pixels.
5. Objects: pole / sign / light pixels with confident depth within 40 m are lifted to 3D,
   projected onto the ground plane, and grouped into objects (0.5 m grid, connected cells;
   at least 20 points seen in at least 2 frames).
6. Comparison with OpenStreetMap (Overpass API): traffic signals and signal-controlled
   crossings for lights, stop and bus-stop signs for signs, street lamps for poles. OSM
   features never inside the camera's view (50 m, +-25 degrees of the heading) are reported
   separately so they do not count as misses.

**Results.**

| | Plymouth Ct | State St |
|---|---|---|
| Reconstructed path (OSM distance) | 130 m (142 m) | 174 m |
| Path distance to the OSM street centreline, median (max) | 0.4 m (0.9 m) | 1.9 m (3.6 m) |
| Objects: poles / signs / lights | 10 / 6 / 0 | 13 / 7 / 5 |

Against OpenStreetMap: **4 agree** (stop sign at Plymouth & Jackson 1.8 m off; bus-stop sign
9.8 m; 2 traffic lights at State & Van Buren 2.1 and 3.5 m), **6 in OSM and in view but not
detected** (mostly signal-controlled crosswalks at State & Van Buren: OSM places the crossing,
not the signal head, and our lights sit 10-20 m south of them), **6 in OSM but never in view**,
**37 detected only** (mostly poles: OSM maps almost no street lamps here, so these are where
detections would add to the map, after review).

Outputs: `map_osm.png` (on OSM tiles), `map_interactive.html`, `objects.geojson`,
`detections.mp4` (whole drive, 30 fps), `combined.mp4` (detections next to the 3D view).

**Limitations (stated in the presentation).**
- Only two of four stretches could be reconstructed. The phone was hand-held: it pointed out
  of the side window in the turn onto Jackson, at the mirror, and at the sky at the end.
  VGGT's depth confidence collapses on those frames, and chaining the stretches failed.
- Placement uses two hand-matched intersections per stretch, not GPS. The path fit to the
  street centreline is an independent check; the placement itself is not measured.
- Depth on thin objects is smeared about 5 m along the viewing direction (median footprint
  4.9 m), so some poles are split in two (median spacing 9.5 m; real lamps are further apart).
- 5-16 reference features cannot give an accuracy figure. This is a working pipeline, not a
  measured result.
- What production would add: fixed, calibrated cameras, GPS/IMU poses, several drives of the
  same street, and tracking objects across frames instead of grouping points.

## 12. Deployment on AWS, latency optimization and drift monitoring (2026-12-16 evening)

Code: `dinov3_stack/deploy/` (overview: `deploy/DEPLOY.md`), `tools/latency_study.py`, `tools/drift_signal.py`.

**Service.** One Docker image, two entry points:
- **Real-time API:** FastAPI, with `/predict` (image in; class shares, confidence and timing out), `/metrics`
  (latency p50/p95, throughput, rolling confidence), and a web page with photo upload and **live mode**
  (camera, video file, or a 30 s demo clip of my own drive).
- **Dashcam batch job:** a video in S3 goes in; per-frame records, a summary and an overlay video come back to S3;
  job metrics go to CloudWatch.

**AWS** (us-east-2):
- S3 holds the model (versioned keys act as a simple registry), the code, the videos and the results.
- The EC2 instance has an IAM role with least privilege: no stored keys, SSM for remote commands.
- A security group restricts the API port.
- CloudWatch has the job metrics, a dashboard, and a **drift alarm** (the retraining trigger).

GPU instances were not available: the new account's GPU quota is 0, and the increase request
is under review by AWS support. The CPU runs are the measured cloud numbers.

**Latency optimization** (local RTX 2060 SUPER, 150 BDD + 150 Mapillary validation images, images decoded):

| Variant | ms/image | images/s | mIoU BDD | mIoU Mapillary | GPU memory |
|---|---|---|---|---|---|
| A fp32, LightlyTrain predict() (reference) | 349 | 2.9 | 0.764 | 0.800 | 3.6 GB |
| B fp16 | 138 | 7.3 | 0.764 | 0.800 | 4.4 GB |
| C fp16 + low-res fusion | 115 | 8.7 | 0.761 | 0.798 | 0.8 GB |
| D C, batch 4 | 108 | 9.3 | 0.761 | 0.798 | 2.7 GB |
| E C, input short side 768 | 57 | 17.5 | 0.750 | 0.777 | 0.5 GB |
| F C, input short side 512 | 27 | 36.0 | 0.712 | 0.733 | 0.3 GB |

*Low-res fusion:* EoMT predicts 200 query masks per 1024 x 1024 crop, and the reference path upsamples all
200 to full resolution before combining them with the class scores. Combining them first at the mask
resolution and upsampling only the class maps gives the same output on 99.6-100.0% of pixels per image (mean 99.9%; tools/fusion_agreement.py), and cuts
time by 17% and GPU memory by 82%. fp16 has no measurable accuracy cost here (same mIoU to three decimals). Resolution is the real trade-off:
the thin classes lose most at lower resolution.

**Measured deployments (same container, one image at a time, 1440 x 1458 px frames):**

| Where | Hardware | Round trip p50 | Model p50 | Throughput |
|---|---|---|---|---|
| Local, Docker | RTX 2060 SUPER, fp16 | 143 ms | 93 ms | 7.3 img/s |
| AWS m7i-flex.large | 2 vCPU | 14.4 s | 12.2 s | 0.07 img/s |
| AWS c7i.2xlarge | 8 vCPU, fast fusion | 3.9 s | 3.2 s | 0.26 img/s |
| AWS batch job, c7i.2xlarge | 8 vCPU, 1 frame/s of video | | 4.1 s | 0.21 frames/s, **$1.70 per video hour** |

Network and upload add 0.24-0.28 s from Illinois to us-east-2. The GPU is about 30x faster than 8 CPU
cores; a dashcam fleet needs GPUs, or a smaller or lower-resolution model at the edge.

**Drift signal** (1,298 labelled validation images and 234 frames of my video; `outputs/drift_signal.json`):
- Mean confidence drops when conditions shift:
  - BDD day 0.912 vs **night 0.863** (foreground IoU 0.58 vs 0.32);
  - my video's good stretches 0.902 vs **the phone-tilted end 0.814**.
- Per image it is a weak quality estimate: Spearman 0.15 with foreground IoU. The 10% least confident
  images score 0.47 vs 0.60.
- **Use:** an aggregate alarm per video, region or camera (CloudWatch alarm at 0.87, between day and
  night), which triggers labelling of low-confidence frames and fine-tuning. Not a per-image quality score.

## 13. CPU int8 quantization (2026-12-16, late evening; result: rejected)

**What.** PyTorch dynamic post-training quantization (`torch.ao.quantization.quantize_dynamic`, qint8)
of all 52 `nn.Linear` layers of the joint model; CPU, 8 threads (matching the c7i.2xlarge), fast-fusion
path. 20 BDD + 20 Mapillary validation images. Script `tools/quantization_study.py`, output
`outputs/quantization_study.json`.

| Variant | ms/image p50 | mIoU BDD | mIoU Mapillary | pole IoU BDD | pixels = fp32 | size |
|---|---|---|---|---|---|---|
| fp32 @ 1024 | 3,737 | 0.748 | 0.746 | 0.578 | | 93.4 MB |
| int8 @ 1024 | 3,595 | 0.481 | 0.616 | 0.161 | 94.1% | 44.3 MB |
| fp32 @ 768 | 1,669 | 0.720 | 0.724 | 0.561 | | 93.4 MB |
| int8 @ 768 | 1,548 | 0.535 | 0.618 | 0.224 | 95.8% | 44.3 MB |

**Findings.**
- Only 4% faster: most CPU time is outside the linear layers (attention matmuls, mask upsampling,
  tiling), and dynamic quantization re-quantizes activations on every call.
- Large accuracy loss, concentrated in thin classes; 94% pixel agreement hides it.
- Likely cause: ViT activation outliers under per-tensor 8-bit quantization (PTQ4ViT, FQ-ViT).
- On CPU, resolution is the effective lever (768 px: 2.2x faster, -2.8 / -2.2 points).

**Next, if needed:** keep the heads and query blocks in fp32; static per-channel quantization with
calibration; ONNX Runtime / OpenVINO int8; quantization-aware fine-tuning. Judge by pole IoU.

## Caveats to state in the report

- Results are on 5k-image training subsets, not the full datasets.
- Validation was used for every decision (mappings, merge alpha / lambda, ensemble weights);
  test sets were scored once per final model.
- Test results come from one training run per model (no seeds repeated); the bootstrap
  intervals cover test-image variation, not training variation.
- The joint model used twice the steps of one specialist (the same as both together).
- BDD test scores are lowered by 36 corrupted masks; both versions are reported.
- Pixel IoU is harsh on thin objects; the object-level detection rates in section 10
  complement it.
- Timing is end-to-end wall time on one L4, one image at a time, not an optimized server.
- VGGT-1B is licensed for non-commercial use only.

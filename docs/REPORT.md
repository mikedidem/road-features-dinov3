# Road features from street imagery: full report

**Fine-tuning DINOv3 to find poles, traffic signs and traffic lights, testing it honestly on two
datasets, and turning its detections into map objects.**

<p align="center"><img src="images/loop_detections.gif" width="560" alt="The fine-tuned model running on my own drive through downtown Chicago: road in purple, poles in green, signs in yellow, lights in red"></p>
<p align="center"><sub>The final model on my own phone video, recorded in downtown Chicago on 9 July 2025. It never saw this video in training.</sub></p>

## Summary

**Status: completed research project (December 2026).** The experiments, results and conclusions
below are final. Section 11 sets out the scope decisions behind them and the work that would extend
them.

High-definition and navigation maps underpin automated driving and advanced driver-assistance
systems, which depend on accurate and current knowledge of road furniture: traffic signs, traffic
signals and poles. Such maps degrade as the road environment changes. Signs are installed,
relocated and removed, and each unrecorded change propagates as an error to every downstream
consumer of the map. Manual survey cannot match this rate of change at city scale, which motivates
automated pipelines that detect and localise road features in commodity camera imagery and update
the map continuously.

The perception stage of such a pipeline faces a specific difficulty: the target objects are small
and thin. In BDD100K at 1024 px width, the median pole is 7 px wide and the median traffic light
11 px, below the 16 × 16 px patch size of a ViT-S/16 encoder. Aggregate segmentation metrics
obscure this regime, because they are dominated by large, well-segmented regions such as road and
building.

This project asks to what extent a general-purpose self-supervised vision foundation model,
fine-tuned on public driving data, can segment these thin structures well enough to support map
construction, and what its failure modes are. The principal findings are summarised below.

| Area | What I did and found |
|---|---|
| **Model** | [DINOv3](#references) ViT-S/16 (21.6 M parameters) with an Encoder-only Mask Transformer ([EoMT](#references)) head, fine-tuned on **BDD100K** and **Mapillary Vistas v2.0** for five classes: road, pole, traffic sign, traffic light, other. |
| **Best model** | Joint fine-tuning on both datasets: **0.791 mIoU on the Mapillary test set and 0.727 on BDD100K** (clean test set). It outperforms every tested way of combining two single-dataset models (weight averaging, TIES merging, output ensembles), with paired bootstrap 95% intervals that exclude zero. It ties the Mapillary-only model on Mapillary and exceeds the BDD-only model on BDD by 0.9 points [0.7, 1.2]. |
| **Data quality** | A label audit before testing found two problems. Lane markings were mislabelled in my own data preparation (fixed). **36 BDD100K test masks are corrupted** at the source (reported separately). |
| **Where it fails** | On *small* objects. For the joint model, poles, signs and lights larger than 32×32 px are found 80–97% of the time; those below 8×8 px only 7–41%. Missed objects are almost always called background, not confused with each other. |
| **Mapping** | I ran the model on my own video, recovered camera motion and depth with [VGGT](#references), placed the detections on the map and checked them against OpenStreetMap. Result on one drive: 4 matches, 6 in-view OSM features unmatched, 37 candidate additions. |
| **Deployment** | A Docker service with a real-time API and a batch video job, deployed on AWS (S3, EC2, IAM, API Gateway, CloudWatch). |
| **Speed** | **3.0× faster on GPU** at batch size 1 (349 → 115 ms per image on an RTX 2060 SUPER) for a 0.3-point accuracy cost. On CPU, naive int8 quantization was tested and rejected: 4% faster, −27 points on BDD ([section 9](#9-inference-optimization-precision-quantization-resolution)). |
| **Monitoring** | A label-free **drift monitor** whose alarm is the retraining trigger. |

Every number here was measured, and the full experiment log, with configurations and caveats, is in
[`docs/METHODS.md`](METHODS.md).

## Contents

1. [The problem](#1-the-problem)
2. [Data](#2-data)
3. [Evaluation protocol](#3-evaluation-protocol)
4. [From a tutorial baseline to a fine-tuned EoMT](#4-from-a-tutorial-baseline-to-a-fine-tuned-eomt)
5. [Two datasets, one model: joint training vs merging vs ensembles](#5-two-datasets-one-model-joint-training-vs-merging-vs-ensembles)
6. [Error analysis](#6-error-analysis)
7. [From pixels to a map](#7-from-pixels-to-a-map)
8. [Deployment on AWS](#8-deployment-on-aws)
9. [Inference optimization: precision, quantization, resolution](#9-inference-optimization-precision-quantization-resolution)
10. [Drift monitoring](#10-drift-monitoring)
11. [Scope and future work](#11-scope-and-future-work)
12. [Repository layout and how to reproduce](#12-repository-layout-and-how-to-reproduce)
13. [Acknowledgements and licences](#13-acknowledgements-and-licences)
14. [References](#references)

---

## 1. The problem

Semantic segmentation gives every pixel a class. For mapping, four classes matter here: **road**,
**pole**, **traffic sign** and **traffic light**. Everything else is **other**, and label 255 means
ignore.

The difficulty is scale. In BDD100K at 1024 px width:

| Class | Share of pixels | Median object width |
|---|---|---|
| Road | 25% | |
| Pole | 1.1% | 7 px |
| Traffic sign | 0.3% | 15 px |
| Traffic light | 0.16% | 11 px |

A ViT-S/16 sees the image as 16×16-pixel patches. At 640 px width, **82% of poles, 74% of signs
and 87% of lights are narrower than one patch**. Most of this project is, one way or another, about
that fact.

*Sources:* pixel shares from the BDD100K validation split, excluding ignore pixels
([`data/splits/bdd100k_5k_manifest.json`](../data/splits/bdd100k_5k_manifest.json)); object widths
from the 5,000 BDD100K training masks, measured as connected-component bounding-box widths
([`tools/audit/object_widths.py`](../tools/audit/object_widths.py)).

## 2. Data

| Dataset | Train | Validation | Test (held out) | Images |
|---|---|---|---|---|
| BDD100K [[10]](#references) | 5,000 | 998 (official val) | 1,913 (1,877 clean) | US dashcam video frames, 16:9 |
| Mapillary Vistas v2.0 [[11]](#references) | 5,000 | 2,000 (official val) | 2,000 | Worldwide street-level photos from many phones and cameras, mostly 4:3 |

- **Sampling:** 5,000 images were drawn at random from each official training split (seed 42), with
  the long side capped at 1024 px. The test sets were drawn from the official training splits,
  without overlap with my training subsets. Their labels were never used for any decision.
- **Why two datasets:** they differ in camera, region and image style. Generalising across them
  is the real-world version of the problem: imagery arrives from many cameras and many cities.
- **Class mapping:** I mapped each dataset's own label set to the five classes. Both mappings are in
  [`src/img_seg/street_scene.py`](../src/img_seg/street_scene.py) and the dataset notebook.

### The label audit

Before scoring anything on the test sets, I audited both datasets' labels
([`tools/audit/`](../tools/audit)). It found two problems.

1. **Lane markings were "other" in my Mapillary mapping.** Mapillary labels markings and
   crosswalks as separate classes, and my first preparation put them in *other*. BDD100K and
   Cityscapes label them *road*. A model trained on BDD was therefore penalised on Mapillary for
   being right.
   - I fixed the mapping, deciding it on validation data only.
   - I rebuilt the training and test sets and retrained the affected model.
   - I declared every earlier cross-dataset result invalid.
2. **Some BDD100K masks are corrupted at the source.** In about 1.8% of BDD100K's official
   masks, whole regions carry the wrong class. Examples: an entire road labelled as pole, trees
   labelled as pole, the sky labelled as traffic light.
   - The flagging rule looks only at the mask, never at a model's prediction, so it cannot favour any model.
   - It flags **36 of the 1,913 test masks**, which explain about 60% of the gap between BDD
     validation and test scores.
   - I report BDD test results twice: on all images, and on the 1,877 clean ones.

<p align="center"><img src="images/bdd_corrupted_masks.jpg" width="760" alt="Three BDD100K test images next to their official masks: the road labelled as pole, trees labelled as pole, the sky labelled as traffic light"></p>
<p align="center"><sub>Three of the 36 corrupted BDD100K test masks. Left: the image. Right: the official label. Made by <code>tools/audit/corrupt_examples.py</code>.</sub></p>

## 3. Evaluation protocol

- **Metric.** I accumulate one confusion matrix over the whole dataset. Per-class IoU is
  TP / (TP + FP + FN), and mIoU is the mean over the five classes. Scores are computed at native mask
  resolution, with ignore pixels excluded.
  - The starting code computed IoU per batch, counted classes absent from a batch as 0, and had
    an off-by-one error (the code was adapted from ESPNet's evaluator [[17]](#references)).
  - I rewrote it ([`src/img_seg/metrics.py`](../src/img_seg/metrics.py)), with a self-check.
  - On the same model, the reported mIoU went from 0.418 to the true **0.478**.
- **Last checkpoint, not best.** I report the final model of every run. Picking the best
  validation epoch selects a spike on validation data, which makes the result optimistic.
- **Validation decides, test reports.** Class mappings, merge weights and ensemble weights were all
  chosen on validation data, and each final model was scored on the test sets once.
  - *History of test use.* Early exploratory test scores were inspected before the label audit
    (section 2) corrected the Mapillary mapping. Those scores are superseded and not reported; the
    correction itself was decided on Mapillary validation data. All reported test numbers come from
    the final models on the corrected test sets.
  - Train, validation and test image ids are disjoint for both datasets; the id lists are in
    [`data/splits/`](../data/README.md).
- **Uncertainty.** I saved per-image confusion matrices, so the model comparisons in section 5 have
  **paired bootstrap 95% intervals** [[26]](#references): 2,000 resamples of test images, with both
  models scored on the same resample ([`tools/audit/final_test.py`](../tools/audit/final_test.py)).
- **Timing.** Times reported with the test evaluation were measured end to end per image (reading,
  resizing, tiling and prediction) on one NVIDIA L4, one image at a time. The optimisation study in
  section 9 used a local RTX 2060 SUPER with images decoded in advance.

## 4. From a tutorial baseline to a fine-tuned EoMT

<p align="center"><img src="images/progression.png" width="760" alt="BDD100K validation mIoU at each stage, from 0.418 to 0.764"></p>

The project moved through a sequence of hypotheses. Each stage below says what I tried, why, and
what I concluded.

**4.1 Frozen backbone and a simple head.** DINOv3 [[1]](#references) stayed frozen, and a small
convolutional head predicted classes at 1/16 resolution. This was the starting code's approach, and
DINOv3's linear evaluation also uses frozen features [[1]](#references).
- In a 5-epoch pilot, **input resolution was the largest single factor**: 320 px gave 0.429 and
  640 px gave 0.509.
- A 50-epoch recipe at 640 px (AdamW [[19]](#references), learning-rate step) reached **0.565**.
- Thin classes were badly under-predicted: poles at 0.24× their true pixel count.

**4.2 Is it the loss?** I compared cross-entropy, OHEM [[15]](#references) (training only on
hard pixels) and Dice loss [[16]](#references). Cross-entropy won (0.540 vs 0.519 for OHEM; Dice
was unstable). OHEM raised precision but lowered recall: 87% of pole pixels still went to *other*.
**Conclusion: the loss is not the bottleneck.** The working hypothesis was the head's 1/16
output grid, which cannot represent an object narrower than a patch.

**4.3 My own high-resolution head.** I designed a head that predicts at 1/4 resolution
([`DetailDecoder`](../src/img_seg/model.py), 4.0 M parameters).
- **Semantic path:** upsamples ViT features from four depths, 1/16 → 1/8 → 1/4.
- **Detail path:** a small convolutional stem on the RGB image provides the edges a patch grid
  lacks. Combining coarse semantics with fine detail follows DeepLabv3+ [[13]](#references) and
  BiSeNet [[14]](#references).
- All normalisation is GroupNorm, so heads can later be weight-averaged.
- **Result:** at 1024 px, mIoU rose **0.565 → 0.675**, and **pole IoU doubled (0.23 → 0.48)**,
  consistent with the hypothesis.
- **Caveat:** input resolution and head changed together, so this supports the combined recipe;
  it does not isolate the output stride as the cause. A 1024 px simple-head run would separate the
  two effects.

**4.4 LoRA.** LoRA [[18]](#references) trains a low-rank update of rank 32 on the attention
layers, so the backbone can adapt without full fine-tuning. My implementation is numerically
identical to Microsoft's `loralib`. It reached **0.651**, below the frozen model, in a 20-epoch
bf16 budget. That was not a full test of LoRA, but the next experiment made it moot.

**4.5 A published model, zero-shot.** LightlyTrain publishes the same DINOv3 ViT-S/16 fully
fine-tuned on Cityscapes [[12]](#references) with an EoMT head [[7]](#references).
- **How EoMT works:** learnable queries join the last ViT blocks. Each query predicts a mask and a
  class (mask classification, as in MaskFormer and Mask2Former [[8, 9]](#references)), and there is
  no separate decoder.
- **Mapping:** Cityscapes' 19 classes map to my five by name.
- **Result:** with **no training on my data** it scored **0.701** on BDD validation, beating
  everything I had trained. The lesson was that full fine-tuning at high resolution beats a clever
  head on a frozen backbone. From here on I fine-tuned this model.

**4.6 Full fine-tuning.** I re-initialised the class head (19 → 5 classes) and kept the rest.
The recipe was LightlyTrain's EoMT recipe:

| Setting | Value |
|---|---|
| Crops | 1024 × 1024 |
| Augmentation | scale jitter 0.5–2.0, horizontal flip, colour jitter |
| Optimizer | AdamW, learning rate 1e-4 scaled by √(batch/16) |
| Layer-wise learning-rate decay | 0.8 (as in BEiT [[20]](#references)) |
| Weight decay | 0.05 |
| Warm-up | 500 steps head only, then the backbone warms up |
| Schedule | polynomial decay |
| Precision | bf16 mixed precision [[21]](#references) |
| Batch | 8 images per step (4 per chunk × 2 accumulation) |
| Hardware | one NVIDIA L4 |
| Code | [`src/img_seg/lightly_finetune.py`](../src/img_seg/lightly_finetune.py) |

| Model | Training data | Steps | BDD val | Mapillary val |
|---|---|---|---|---|
| BDD-only | BDD 5k | 3,000 | 0.748 | |
| Mapillary-only | Mapillary 5k | 3,000 | | 0.796 |
| **Joint** | both (10k) | 6,000 | **0.764** | 0.795 |

The joint model got the two single-dataset budgets combined, so it saw each dataset about as often
as each single-dataset model saw its own.

<p align="center"><img src="images/training_curves.png" width="820" alt="Training loss and validation mIoU against step for the three fine-tuning runs"></p>
<p align="center"><sub>Training loss, and LightlyTrain's own validation metric during training. The reported numbers use my metric (section 3).</sub></p>

## 5. Two datasets, one model: joint training vs merging vs ensembles

Joint training is not always possible: the data may belong to someone else, or the license may not
allow pooling. In that situation you receive *models*, not data. I therefore compared joint training
with three ways of combining the two single-dataset models without retraining
([`src/img_seg/ensemble.py`](../src/img_seg/ensemble.py)). Both models start from the same checkpoint,
which is what makes weight averaging meaningful [[25]](#references).

| Method | What it does | Cost | Source |
|---|---|---|---|
| Linear merge | weights = α·BDD + (1 − α)·Mapillary | 1 pass | Model soups [[22]](#references) |
| TIES merge | trim each fine-tune's change to its largest 20%, resolve sign conflicts, add λ × result | 1 pass | [[23, 24]](#references) |
| Output ensemble | average class probabilities (equal, or one weight per class) | 2 passes | |

<p align="center"><img src="images/merge_sweep.png" width="620" alt="Validation mIoU of the linear merge as alpha varies"></p>

I chose α = 0.3, TIES λ = 1.0 and the per-class ensemble weights on validation data. Only those
settings were tested.

### Test results

<p align="center"><img src="images/test_results.png" width="720" alt="Test mIoU of every model on Mapillary and BDD100K clean"></p>

Scores are five-class mIoU on the test sets. Brackets give the four-class mean without *other*.

| Model | Mapillary (2,000) | BDD all (1,913) | BDD clean (1,877) | ms/image |
|---|---|---|---|---|
| Zero-shot (Cityscapes) | 0.713 (0.654) | 0.613 (0.527) | 0.663 (0.589) | ~225 |
| BDD-only | 0.731 (0.675) | 0.660 (0.584) | 0.717 (0.655) | ~220 |
| Mapillary-only | **0.791** (0.745) | 0.648 (0.571) | 0.702 (0.638) | ~220 |
| **Joint** | **0.791** (0.745) | **0.669** (0.596) | **0.727** (0.667) | ~220 |
| Linear merge (α = 0.3) | 0.785 (0.738) | 0.656 (0.580) | 0.712 (0.649) | ~220 |
| TIES (λ = 1.0) | 0.769 (0.718) | 0.650 (0.573) | 0.706 (0.642) | ~220 |
| Ensemble, equal | 0.778 (0.729) | 0.661 (0.587) | 0.719 (0.658) | ~430 |
| Ensemble, per-class | 0.786 (0.739) | 0.659 (0.584) | 0.714 (0.653) | ~430 |

**Each method minus Joint** (paired bootstrap 95% interval):

| Model − Joint | Mapillary | BDD all | BDD clean |
|---|---|---|---|
| Linear merge | −0.006 [−0.010, −0.002] | −0.013 [−0.018, −0.009] | −0.015 [−0.020, −0.010] |
| TIES | −0.023 [−0.027, −0.017] | −0.019 [−0.026, −0.013] | −0.020 [−0.029, −0.013] |
| Ensemble, equal | −0.013 [−0.017, −0.009] | −0.008 [−0.011, −0.004] | −0.007 [−0.011, −0.004] |
| Ensemble, per-class | −0.005 [−0.008, −0.001] | −0.011 [−0.015, −0.006] | −0.012 [−0.017, −0.008] |

**Findings:**

1. **Joint training outperforms every tested merge and ensemble,** with intervals that exclude
   zero, at the cost of one forward pass. Against the single-dataset models, it ties the
   Mapillary-only model on Mapillary (0.791 each) and exceeds the BDD-only model on BDD:
   +0.009 [+0.007, +0.012] on all images and +0.010 [+0.007, +0.012] on the clean subset. These
   intervals cover variation across test images for one trained checkpoint per recipe.
2. **If the data can't be pooled, use the linear merge.** It is one model with the speed of one model:
   - 0.6–1.5 points behind Joint;
   - 5.4 points better than the BDD model on Mapillary;
   - a tie with the BDD model on BDD (−0.004 [−0.010, +0.001], not significant).
3. **Ensembles cost twice the time for no gain** over the merge. The two models make correlated
   errors (same start, same architecture), so averaging their outputs adds little.
4. **TIES is worse than plain averaging here.** Its trimming was designed for merging many
   different tasks; with two closely related tasks, discarding 80% of each update loses
   information.
5. **Every fine-tuned model beats zero-shot by 2–8 points.** Domain data matters more than the
   way models are combined.

## 6. Error analysis

An *object* here is a connected region of one class in the ground truth. It counts as *found* if at
least half its pixels get the right class. Scripts: [`tools/audit/error_analysis.py`](../tools/audit/error_analysis.py)
and [`error_report.py`](../tools/audit/error_report.py).

<p align="center"><img src="images/objects_by_size.png" width="760" alt="Share of objects found by object size for each model and class"></p>

- **Small objects are the failure.** For the joint model, objects larger than 32×32 px are found
  80–97% of the time and objects below 8×8 px 7–41%, across the three thin classes and both test
  sets (sizes are connected-component areas: below 64 px and above 1,024 px). On Mapillary, 54% of pole objects are below 8×8 px.
- **Misses become "other", not another class.** For the joint model on BDD:

  | Class | Confused with another thin class | Called "other" |
  |---|---|---|
  | Pole | 2.5% | 33% |
  | Sign | 3.7% | 22% |
  | Light | 4.8% | 21% |

  The model knows *what* things are; it fails to *see* the small ones.
- **The two single-dataset models fail differently.**
  - The BDD-only model is cautious on poles: it finds 36% of BDD poles (vs 50% for Mapillary-only)
    but raises the fewest false alarms (54 per 100 images vs 115).
  - On Mapillary, the BDD-only model raises twice as many false sign alarms (129 per 100 images),
    mostly on advertisement boards and the backs of signs.
- **Night is hard for every model:** night images score 16–21 points below day. With 61 night images, the
  models are not distinguishable at night (Joint − BDD-only: +0.001 [−0.012, +0.016]).
- **The worst-scoring BDD images are mostly label errors.** That is how I found the corrupted
  masks in section 2.

<p align="center"><img src="images/examples_joint_vs_zeroshot_bdd.jpg" width="760" alt="BDD test examples where fine-tuning helped most: image, ground truth, zero-shot, joint"></p>
<p align="center"><sub>BDD test images where joint fine-tuning helped most over the zero-shot model. More example sheets (worst cases, night, each model's wins) are in <code>outputs/error_analysis/</code> when the scripts are run.</sub></p>

## 7. From pixels to a map

Segmentation gives pixels, but a map needs objects with coordinates. To test the whole chain, I
recorded a **78-second phone video while driving through downtown Chicago on 9 July 2025**: north on
Plymouth Court, east on Jackson Boulevard, south on State Street. There was no GPS log, only video.

```mermaid
flowchart LR
  V[Phone video<br/>9 Jul 2025] --> S[Segment every frame<br/>joint model]
  V --> G[Camera poses + depth<br/>VGGT-1B]
  S --> L[Lift pole/sign/light pixels<br/>to 3D, project to ground]
  G --> L
  L --> R[Place on the map<br/>2 known intersections]
  R --> C[Group points into objects<br/>≥20 points, ≥2 frames]
  C --> O[Compare with<br/>OpenStreetMap]
```

1. **Segment.** The joint model runs on the top 57% of each frame (below that is the dashboard).
2. **Reconstruct.** VGGT-1B [[27]](#references), a feed-forward 3D model, estimates each frame's
   camera pose and per-pixel depth from 18 frames at a time. It ran on an 8 GB laptop GPU (fp16
   trunk, fp32 heads).
3. **Lift.** Pole, sign and light pixels with confident depth within 40 m become 3D points. A
   ground plane fitted to road pixels gives the vertical direction.
4. **Georeference.** Each stretch's camera path is placed on the map with a two-point similarity
   transform [[28]](#references). The two points are frames where the car is at a known intersection
   (OpenStreetMap nodes).
5. **Group.** Points are binned on a 0.5 m grid, and connected cells become objects if they hold at
   least 20 points seen in at least 2 frames.
6. **Compare** with OpenStreetMap (Overpass API):
   - traffic signals and signalled crossings for lights;
   - stop and bus-stop signs for signs;
   - street lamps for poles.

   OSM features never inside the camera's view are reported separately, so they are not counted as unmatched.

<p align="center"><img src="images/web_map.jpg" width="820" alt="Interactive map: the vehicle path dotted in the driving lane, detections coloured by agreement with OpenStreetMap"></p>
<p align="center"><sub>The interactive map served by the web app (<code>deploy/app/static/map.html</code>). Filled markers are detections and hollow markers are OpenStreetMap features; shape gives the class. The vehicle path is drawn in the driving lane with direction arrows.</sub></p>

**Results.**

| | Plymouth Ct | State St |
|---|---|---|
| Reconstructed path length (true length from OSM) | 130 m (142 m) | 174 m |
| Distance from path to street centreline, median (max) | **0.4 m** (0.9 m) | 1.9 m (3.6 m) |
| Objects found: poles / signs / lights | 10 / 6 / 0 | 13 / 7 / 5 |

| Comparison with OpenStreetMap | Count | Notes |
|---|---|---|
| **Agree** | 4 | stop sign 1.8 m off; bus-stop sign 9.8 m; 2 traffic lights 2.1 and 3.5 m |
| **In OSM, in view, unmatched** | 6 | mostly signalled crossings: OSM places the crossing, not the signal head |
| **In OSM, never in view** | 6 | |
| **Detected only** | 37 | mostly poles: OSM maps almost no street lamps here. These are candidate additions; they were reviewed in the video but not verified on the ground. |

**What this does and doesn't show.**
- It is a working pipeline, not a measured accuracy: 5–16 reference objects are too few.
- Only two of four stretches could be reconstructed. The phone was hand-held and pointed out of the
  side window, at the mirror and at the sky.
- Placement comes from two hand-matched intersections per stretch. The 0.4 m path-to-centreline
  fit is an independent check of the reconstruction, not of the placement.
- Depth on thin objects smears about 5 m along the viewing direction, so some poles split in two.
- Production imagery would remove most of this: fixed, calibrated cameras, GPS/IMU poses, many drives
  of the same street, and tracking objects across frames instead of grouping points.

## 8. Deployment on AWS

One Docker image, two entry points ([`deploy/`](../deploy), architecture and code in
[`deploy/DEPLOY.md`](../deploy/DEPLOY.md)):

- **Real-time API** (FastAPI). `POST /predict` takes an image and returns class shares,
  confidence, timings and an optional overlay. `GET /metrics` reports latency percentiles, throughput
  and rolling drift signals. There is also a web page: photo upload, live camera, live video file, a
  replay of my drive, and the interactive map.
- **Batch video job** ([`deploy/app/batch_video.py`](../deploy/app/batch_video.py)). Video in from S3;
  out come per-frame records, a summary (throughput, latency, cost per video hour, drift summary) and
  an overlay video, back to S3. Job metrics go to CloudWatch.

```mermaid
flowchart LR
  U[Browser / phone] -->|HTTPS| AG[API Gateway<br/>throttled, adds origin secret]
  AG --> EC2[EC2: Docker<br/>FastAPI + model]
  EC2 <--> S3[(S3: model versions,<br/>videos, results)]
  EC2 -->|metrics| CW[CloudWatch<br/>dashboard + drift alarm]
  B[Batch job] --> S3
  B --> CW
```

- **IAM:** the instance has an IAM role with least privilege, so no keys are stored on the machine.
  Remote commands go through SSM, with no SSH.
- **Model registry:** the model is a versioned key in S3, which serves as a simple registry.
- **Public access** went through API Gateway, which adds a secret header. The server rejects
  requests without that header, so the instance can't be reached directly. On top of that:
  - an access code;
  - per-IP rate limits;
  - one request at a time on the model;
  - an upload size cap.
- **GPU:** the new account's GPU quota was 0, so the measured cloud numbers are on CPU.

<p align="center"><img src="images/web_detect.jpg" width="820" alt="The web app running live on the demo drive, with class shares, confidence and timing"></p>

| Where | Hardware | Round trip p50 | Model p50 | Throughput |
|---|---|---|---|---|
| Local Docker | RTX 2060 SUPER, fp16 | 143 ms | 93 ms | 7.3 img/s |
| AWS m7i-flex.large | 2 vCPU | 14.4 s | 12.2 s | 0.07 img/s |
| AWS c7i.2xlarge | 8 vCPU | 3.9 s | 3.2 s | 0.26 img/s |
| AWS batch job, c7i.2xlarge | 8 vCPU, 1 frame/s of video | | 4.1 s | **$1.70 per video hour** |

The GPU is about 30× faster than 8 CPU cores. Processing a lot of video needs GPUs, or a smaller,
lower-resolution or quantized model.

## 9. Inference optimization: precision, quantization, resolution

### GPU: precision and a smarter post-processing step

All variants use the same joint model, scored on 150 BDD + 150 Mapillary validation images
([`tools/latency_study.py`](../tools/latency_study.py)), on a local NVIDIA RTX 2060 SUPER with
images decoded in advance. The like-for-like gain at batch size 1 is A → C, 349 → 115 ms (3.0×);
batching (D) adds a further 6%.

| Variant | ms/image | images/s | mIoU BDD | mIoU Mapillary | GPU memory |
|---|---|---|---|---|---|
| A fp32, reference | 349 | 2.9 | 0.764 | 0.800 | 3.6 GB |
| B fp16 autocast | 138 | 7.3 | 0.764 | 0.800 | 4.4 GB |
| C fp16 + low-res fusion | 115 | 8.7 | 0.761 | 0.798 | **0.8 GB** |
| D C, batch 4 | **108** | 9.3 | 0.761 | 0.798 | 2.7 GB |
| E C, input short side 768 | 57 | 17.5 | 0.750 | 0.777 | 0.5 GB |
| F C, input short side 512 | 27 | 36.0 | 0.712 | 0.733 | 0.3 GB |

<p align="center"><img src="images/latency_tradeoff.png" width="640" alt="Accuracy against milliseconds per image for each variant"></p>

- **fp16 has no measurable accuracy cost here:** 2.5× faster, with the same mIoU to three decimals
  on this validation subset [[21]](#references).
- **Low-resolution fusion** is my change to EoMT's post-processing.
  - The reference path upsamples all 200 query masks to full resolution, then combines them with the
    class scores.
  - Combining first at mask resolution, then upsampling only the 5 class maps, gives the same output
    on 99.6–100.0% of pixels per image (mean 99.9%; 50 + 50 validation images,
    [`tools/fusion_agreement.py`](../tools/fusion_agreement.py)).
  - It is 17% faster and uses **82% less GPU memory**.
- **Resolution is the real trade-off.** The thin classes lose most when the input shrinks,
  which is consistent with everything in sections 1 and 4.

### CPU: int8 quantization

The cloud server runs on CPU, so I also measured post-training **dynamic int8 quantization**
[[32]](#references) of every linear layer: weights stored as int8, activations quantized on the
fly. In a ViT almost all the compute is in linear layers (attention qkv and projection, and the MLP),
so this covers most of the model without a calibration set
([`tools/quantization_study.py`](../tools/quantization_study.py)). The run used 8 CPU threads, the
same as the c7i.2xlarge.

| Variant (CPU, 8 threads) | ms/image p50 | mIoU BDD | mIoU Mapillary | Pole IoU (BDD) | Pixels identical to fp32 | Model size |
|---|---|---|---|---|---|---|
| fp32, short side 1024 | 3,737 | 0.748 | 0.746 | 0.578 | | 93.4 MB |
| int8 dynamic, 1024 | 3,595 (−4%) | **0.481** | 0.616 | **0.161** | 94.1% | 44.3 MB |
| fp32, short side 768 | **1,669** (−55%) | 0.720 | 0.724 | 0.561 | | 93.4 MB |
| int8 dynamic, 768 | 1,548 | 0.535 | 0.618 | 0.224 | 95.8% | 44.3 MB |

Measured on 20 BDD + 20 Mapillary validation images. That sample is small, but the int8 drop is far larger than
its noise. All 52 linear layers were quantized; PyTorch 2.5, Intel desktop CPU.

**Finding: naive post-training int8 is the wrong tool here, and I did not adopt it.**
- **Barely faster (−4%).** Much of this model's CPU time is outside the linear layers: the attention
  matrix products themselves, the convolutional mask upsampling, tiling and resizing. Dynamic
  quantization also re-quantizes activations on every call.
- **Large accuracy loss** (−27 points on BDD), concentrated in the thin classes: pole IoU 0.58 → 0.16.
  94% of pixels are unchanged, but the 6% that change are exactly the small objects. A single
  "agreement" number would have hidden this. Vision transformers are known to have outlier
  activations that per-tensor 8-bit quantization handles badly; ViT-specific methods exist for this
  (PTQ4ViT [[33]](#references), FQ-ViT [[34]](#references)).
- **Half the size** (93 → 44 MB). That matters for edge devices, not for this server.
- **What works on CPU is resolution:** 768 px is 2.2× faster for −2.8 / −2.2 points.

**What I would try next, in order:**
1. Keep the mask and class heads and the last (query) blocks in fp32, and quantize only the backbone MLPs.
2. Static quantization with a calibration set and per-channel weights, or a ViT-specific method [[33, 34]](#references).
3. Export to ONNX Runtime or OpenVINO, whose int8 kernels fuse attention.
4. Quantization-aware fine-tuning [[32]](#references).

Each would be judged by pole IoU, not overall pixel agreement.

## 10. Drift monitoring

A deployed model meets images it was never trained on: a new city, a new camera, night, snow, a
camera knocked out of position. Labels don't arrive with the images, so the question is whether
a shift can be noticed **without labels**, and how to act on it.

### What is measured

Each image gets three values, computed from the model's own class scores
([`deploy/app/segmenter.py`](../deploy/app/segmenter.py)):

| Signal | Definition |
|---|---|
| `mean_confidence` | mean over pixels of the top class probability |
| `low_confidence_share` | share of pixels whose top probability is below 0.5 |
| `foreground_confidence` | mean top probability over the pole, sign and light pixels only |

**How the confidence is computed.** EoMT's per-pixel class scores are a sum of mask
probabilities times class probabilities over 200 queries. They are positive but not normalised, and
not logits. So I normalise by their sum over the five classes; applying a softmax would be wrong.
- *Bug found:* my first version used a softmax, giving a mean confidence of 0.38 with 100% of
  pixels "uncertain".

### Where it is computed

- **Real-time API:** every `/predict` response includes the three values, and `GET /metrics`
  reports the rolling mean of each over the last 500 requests (foreground confidence over the
  frames that contain a pole, sign or light). Before the first prediction, every value is `null`.
- **Batch job:** `summary.json` holds the video's mean confidence, the number of frames below 0.85
  and the mean class shares. With `--cloudwatch RoadFeatures`, the job publishes to CloudWatch:
  - `MeanConfidence` and `LowConfidenceFrameShare` (drift);
  - `FramesPerSecond`, `ModelLatencyP50`, `ModelLatencyP95`, `RealTimeFactor` and `FramesProcessed`
    (performance).

  Each metric has `Source` and `Device` dimensions, plus an aggregate copy of the drift metrics for
  the alarm.

### Does confidence actually track accuracy?

I tested this on labelled data before relying on it ([`tools/drift_signal.py`](../tools/drift_signal.py)):
1,298 validation images, plus 234 frames of my own video.

<p align="center"><img src="images/drift_signal.png" width="860" alt="Left: confidence distributions for BDD day, BDD night and Mapillary. Right: confidence over time on my own video, dropping when the phone points away from the street"></p>

| Test | Result |
|---|---|
| In-distribution (BDD day) | mean confidence **0.912**; 5th percentile 0.846, 1st percentile 0.806 |
| **Real shift: BDD night** | confidence **0.863**, and foreground IoU drops 0.58 → **0.32** |
| Mapillary validation | 0.947 |
| **Real shift: my video** | 0.902 on the good street views, **0.814** when the hand-held phone tilts to the mirror and sky |
| **Per image** | Spearman ρ = **0.15** between confidence and foreground IoU (1,235 images). The 10% least-confident images score 0.47 vs 0.60 for the rest. |

**Conclusion.** Confidence is a useful signal **in aggregate**: averaged over a video, a
region or a camera, it drops when conditions shift. Per image it is too weak to stand in for
accuracy. Neural networks are known to be miscalibrated [[31]](#references), and maximum class
probability is a baseline signal for this kind of problem, not a solution [[29]](#references). So I
use it as an **aggregate alarm**, not a per-image quality score. This matches the general advice to
detect dataset shift with tests on aggregates of model outputs [[30]](#references).

### Alarm and response

- **CloudWatch alarm** `road-features-confidence-drift`
  ([`deploy/aws/monitoring.sh`](../deploy/aws/monitoring.sh)): it fires if the average
  `MeanConfidence` over 5 minutes falls below **0.87**. The threshold sits between day (0.91) and
  night (0.86), so a night-like shift fires it and normal day traffic doesn't. Missing data does not
  fire it.
- **Dashboard** `road-features`: throughput, latency p50/p95, mean confidence with the threshold
  line, and the alarm state.
- **Run on AWS:** a batch job on my video (1 frame/s, 78 frames) published a mean confidence of
  0.881, with 26 of 78 frames below 0.85, together with the performance metrics.

**The response loop.** This part is designed but not built: the alarm's action is an SNS topic.
1. Collect the frames with the lowest confidence from the alarmed videos.
2. Send them for labelling.
3. Fine-tune from the current model on old and new data, the way the joint model was trained.
4. Promote the new model only if it beats the current one on a fixed, versioned test set, with a
   paired bootstrap interval as in section 5.
5. Register it as a new S3 key, and roll back by pointing the service at the previous key.

**Limits.**
- One scalar can miss a shift that leaves the model confident but wrong, for example a
  new sign design that looks like an old one.
- Production monitoring should also track:
  - class-share drift (for example, the pole share per km dropping);
  - feature-distribution distance, such as a two-sample test on DINOv3 embeddings [[30]](#references);
  - a small, continuously labelled audit sample, which is the only direct measure of accuracy.

## 11. Scope and future work

This was a time-boxed research project with a fixed compute budget: one cloud GPU for training,
and a CPU server for the public demo. The choices below were made deliberately to answer the
research question within that budget. Each one is stated with its effect on the conclusions, and
each can be extended without changing the design.

### 11.1 Scope decisions

| Decision | Why | Effect on the conclusions | How it extends |
|---|---|---|---|
| **5,000-image training subset per dataset** | Allowed every method (heads, losses, LoRA, merging, ensembles, joint) to be compared on the same data within the budget | The *comparisons* are like-for-like; absolute scores would likely rise with more data | Train the final recipe on the full BDD100K and Mapillary training sets |
| **One training run (seed) per final model** | Budget went to more methods rather than repeats | Intervals cover test-set variation, not run-to-run variation. Joint beats every merge and ensemble with intervals that exclude zero, but the margins are small (0.5–2.3 points), so run-to-run variation is worth measuring | Three seeds for the final comparison |
| **Four map classes** (road, pole, sign, light) | These are the objects a map positions as points; lane markings were folded into road so that the two datasets' labels agree | No effect on the reported classes | Add lane markings and road boundaries as their own classes, scored with a boundary metric |
| **Per-frame segmentation** | Isolates what the model itself can see, which is the research question | Object recall per frame is a lower bound for a video system | Track objects across frames: a pole is seen in many frames, not one |
| **Mapping as a single-drive demonstration** | Shows the full path from pixels to map objects end to end, with a phone and no survey equipment | The OpenStreetMap comparison shows the pipeline works; it is not a positional accuracy measurement | GPS/IMU poses, several drives per street, comparison with surveyed positions |
| **VGGT for camera motion and depth** | Best available feed-forward reconstruction from plain video | Research use only (VGGT-1B is non-commercial) | A commercial path would use a licensed reconstruction (for example COLMAP) or vehicle GPS/IMU poses |
| **CPU server for the public demo** | The cloud account's GPU quota was 0 at the time; CPU keeps the demo cheap and always on | Demo latency is seconds per image; the GPU timings in sections 8–9 come from GPU machines, not the demo server | A GPU instance is a configuration change in `deploy/aws/up.sh` |
| **Naive int8 quantization only** | The standard first test | Showed that naive int8 is not viable for this model (section 9) | ViT-specific post-training quantization or quantization-aware fine-tuning |
| **Retraining loop designed, not built** | The monitoring signal and alarm are the parts that can be validated without a labelling service | The alarm works end to end; the response is a documented design (section 10) | Validate the alarm against labelled performance drops, then wire it to the labelling and promotion steps in section 10 |
| **Data preparation documented by id lists and manifests** | The archives were built interactively in notebooks during the project | Every reported number refers to a fixed, listed set of images ([`data/`](../data/README.md)); rebuilding the archives from the original downloads takes several manual steps | One script that builds all four archives from the original downloads and the id lists |

### 11.2 Future work, in priority order

The order follows the evidence: the clearest measured failure (small-object recall) and the
largest open question (how accurately the pipeline places objects on the map) come first. Each
item is framed as a question the next experiment can answer.

1. **Improve small-object recall.** Compare higher input resolution and targeted tiling at
   comparable inference budgets. Report recall by object size and class alongside mIoU.
2. **Measure map accuracy.** Use GPS/IMU camera poses and independently surveyed object locations
   to measure position error, missed objects and duplicate detections.
3. **Track objects across frames.** Measure whether combining observations improves object recall
   and localisation, and reduces duplicates, on the same surveyed routes.
4. **Test whether the model ranking holds.** Repeat the joint-versus-merge comparison across
   training seeds, then measure the effect of using the full training splits.
5. **Extend the label set.** Add lane markings and road boundaries, with consistent definitions
   across datasets and metrics suited to lines and boundaries.
6. **Validate the drift alarm before automating retraining.** Measure how often it catches real
   performance drops, and how often it raises false alarms, across cameras and conditions.

## 12. Repository layout and how to reproduce

```
src/img_seg/            model code: metric, heads, losses, LoRA, merging/ensembles, LightlyTrain fine-tuning
notebooks/              Colab notebooks: dataset preparation, fine-tuning, merging, test evaluation
tools/audit/            label audit, test scoring with bootstrap intervals, error analysis
tools/loop_map/         video → segmentation → VGGT → 3D → map → OpenStreetMap comparison
tools/latency_study.py  GPU latency/accuracy variants (section 9)
tools/quantization_study.py   CPU int8 study (section 9)
tools/drift_signal.py   is confidence a drift signal? (section 10)
tools/report_figures.py the figures in this report and the README
deploy/                 Docker service, batch job, AWS scripts and deployment overview
docs/METHODS.md         complete experiment log with every configuration and caveat
```

**Set-up.** Python 3.10+, PyTorch 2.x, and `pip install -r requirements.txt`. For the EoMT
experiments, also `pip install lightly-train==0.18.2`. The frozen-backbone experiments need Meta's
DINOv3 code and weights ([facebookresearch/dinov3](https://github.com/facebookresearch/dinov3));
point a `.env` file at them (`DINOv3_REPO`, `DINOv3_WEIGHTS`).

**Training and testing** ran in Google Colab on one L4. The notebooks expect this Drive layout:

```
MyDrive/road-features/
  dinov3_stack/          this repository
  street_scene_5k/       bdd100k_5k.zip, mapillary_vistas_v2_5k.zip    (prepare_street_scene_dataset.ipynb)
  street_scene_test/     bdd100k_test.zip, mapillary_vistas_v2_test.zip
```

Run them in this order:
1. `finetune_bdd.ipynb`, `finetune_mapillary.ipynb` and `finetune_joint.ipynb`;
2. `ensemble_merge.ipynb`;
3. `test_eval.ipynb`;
4. `python tools/audit/final_test.py` for the bootstrap intervals.

The datasets are not redistributed with this repository; BDD100K and Mapillary Vistas can be
obtained from their official websites under their respective licences. The exact image ids of
every split, the preparation settings and the expected file names are documented in
[`data/README.md`](../data/README.md). The audit tools read the prepared archives from `DATA_ROOT`
and the original downloads from `RAW_DATA_ROOT`.

**Service:**
```bash
docker build -t road-features -f deploy/Dockerfile deploy
docker run --gpus all -p 8080:8080 -v /path/to/models:/models -e MODEL_URI=/models/joint.pt road-features
```
AWS deployment (architecture, code, protections): [`deploy/DEPLOY.md`](../deploy/DEPLOY.md).

## 13. Acknowledgements and licences

- **Starting code.** This repository began from Sovit Ranjan Rath's
  [`dinov3_stack`](https://github.com/sovit-123/dinov3_stack) (classification, segmentation and
  detection on DINOv3), released under MIT and the DINOv3 License. The licence is in `License`.
  - The metric rewrite, the detail head, losses, LoRA, merging/ensembles, the EoMT fine-tuning
    wrapper, the audit, error analysis, mapping, deployment, optimization and monitoring code are mine.
  - The upstream classification and detection scripts are kept unchanged.
- **DINOv3** weights and code: Meta, under the DINOv3 License.
- **LightlyTrain** (EoMT training and the Cityscapes checkpoint): Lightly, under AGPL-3.0.
- **VGGT**: Meta / Oxford VGG, for non-commercial use.
- **Datasets:** BDD100K and Mapillary Vistas, under their own terms. **Map data:**
  © OpenStreetMap contributors (ODbL).
- The Chicago video and every figure in this repository are my own.

## References

1. O. Siméoni et al. **DINOv3.** arXiv:2508.10104, 2025; *TMLR*, 2026.
2. M. Oquab et al. **DINOv2: Learning Robust Visual Features without Supervision.** *TMLR*, 2024. arXiv:2304.07193.
3. M. Caron et al. **Emerging Properties in Self-Supervised Vision Transformers** (DINO). *ICCV*, 2021. arXiv:2104.14294.
4. A. Dosovitskiy et al. **An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.** *ICLR*, 2021. arXiv:2010.11929.
5. T. Darcet, M. Oquab, J. Mairal, P. Bojanowski. **Vision Transformers Need Registers.** *ICLR*, 2024. arXiv:2309.16588.
6. J. Su et al. **RoFormer: Enhanced Transformer with Rotary Position Embedding.** *Neurocomputing* 568, 2024. arXiv:2104.09864.
7. T. Kerssies, N. Cavagnero, A. Hermans, N. Norouzi, G. Averta, B. Leibe, G. Dubbelman, D. de Geus. **Your ViT is Secretly an Image Segmentation Model** (EoMT). *CVPR*, 2025. arXiv:2503.19108.
8. B. Cheng, I. Misra, A. Schwing, A. Kirillov, R. Girdhar. **Masked-attention Mask Transformer for Universal Image Segmentation** (Mask2Former). *CVPR*, 2022. arXiv:2112.01527.
9. B. Cheng, A. Schwing, A. Kirillov. **Per-Pixel Classification is Not All You Need for Semantic Segmentation** (MaskFormer). *NeurIPS*, 2021. arXiv:2107.06278.
10. F. Yu et al. **BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning.** *CVPR*, 2020. arXiv:1805.04687.
11. G. Neuhold, T. Ollmann, S. Rota Bulò, P. Kontschieder. **The Mapillary Vistas Dataset for Semantic Understanding of Street Scenes.** *ICCV*, 2017.
12. M. Cordts et al. **The Cityscapes Dataset for Semantic Urban Scene Understanding.** *CVPR*, 2016. arXiv:1604.01685.
13. L.-C. Chen, Y. Zhu, G. Papandreou, F. Schroff, H. Adam. **Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation** (DeepLabv3+). *ECCV*, 2018. arXiv:1802.02611.
14. C. Yu et al. **BiSeNet: Bilateral Segmentation Network for Real-time Semantic Segmentation.** *ECCV*, 2018. arXiv:1808.00897.
15. A. Shrivastava, A. Gupta, R. Girshick. **Training Region-based Object Detectors with Online Hard Example Mining.** *CVPR*, 2016. arXiv:1604.03540.
16. F. Milletari, N. Navab, S.-A. Ahmadi. **V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation** (Dice loss). *3DV*, 2016. arXiv:1606.04797.
17. S. Mehta et al. **ESPNet: Efficient Spatial Pyramid of Dilated Convolutions for Semantic Segmentation.** *ECCV*, 2018. arXiv:1803.06815.
18. E. Hu et al. **LoRA: Low-Rank Adaptation of Large Language Models.** *ICLR*, 2022. arXiv:2106.09685.
19. I. Loshchilov, F. Hutter. **Decoupled Weight Decay Regularization** (AdamW). *ICLR*, 2019. arXiv:1711.05101.
20. H. Bao, L. Dong, S. Piao, F. Wei. **BEiT: BERT Pre-Training of Image Transformers.** *ICLR*, 2022. arXiv:2106.08254.
21. P. Micikevicius et al. **Mixed Precision Training.** *ICLR*, 2018. arXiv:1710.03740.
22. M. Wortsman et al. **Model Soups: Averaging Weights of Multiple Fine-tuned Models Improves Accuracy without Increasing Inference Time.** *ICML*, 2022. arXiv:2203.05482.
23. G. Ilharco et al. **Editing Models with Task Arithmetic.** *ICLR*, 2023. arXiv:2212.04089.
24. P. Yadav, D. Tam, L. Choshen, C. Raffel, M. Bansal. **TIES-Merging: Resolving Interference When Merging Models.** *NeurIPS*, 2023. arXiv:2306.01708.
25. J. Frankle, G. K. Dziugaite, D. Roy, M. Carbin. **Linear Mode Connectivity and the Lottery Ticket Hypothesis.** *ICML*, 2020. arXiv:1912.05671.
26. B. Efron, R. Tibshirani. **An Introduction to the Bootstrap.** Chapman & Hall, 1993.
27. J. Wang, M. Chen, N. Karaev, A. Vedaldi, C. Rupprecht, D. Novotny. **VGGT: Visual Geometry Grounded Transformer.** *CVPR*, 2025. arXiv:2503.11651.
28. S. Umeyama. **Least-Squares Estimation of Transformation Parameters Between Two Point Patterns.** *IEEE TPAMI* 13(4), 1991.
29. D. Hendrycks, K. Gimpel. **A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks.** *ICLR*, 2017. arXiv:1610.02136.
30. S. Rabanser, S. Günnemann, Z. Lipton. **Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift.** *NeurIPS*, 2019. arXiv:1810.11953.
31. C. Guo, G. Pleiss, Y. Sun, K. Weinberger. **On Calibration of Modern Neural Networks.** *ICML*, 2017. arXiv:1706.04599.
32. B. Jacob et al. **Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference.** *CVPR*, 2018. arXiv:1712.05877.
33. Z. Yuan et al. **PTQ4ViT: Post-Training Quantization for Vision Transformers with Twin Uniform Quantization.** *ECCV*, 2022. arXiv:2111.12293.
34. Y. Lin et al. **FQ-ViT: Post-Training Quantization for Fully Quantized Vision Transformer.** *IJCAI*, 2022. arXiv:2111.13824.

**Software:** PyTorch, LightlyTrain 0.18.2, FastAPI, OpenCV, Leaflet, OpenStreetMap / Overpass API, AWS.

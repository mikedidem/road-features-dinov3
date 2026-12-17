# Road features from street imagery

[![CI](https://github.com/mikedidem/road-features-dinov3/actions/workflows/ci.yml/badge.svg)](https://github.com/mikedidem/road-features-dinov3/actions/workflows/ci.yml)

**Fine-tuning DINOv3 to find poles, traffic signs and traffic lights, testing it honestly on two
datasets, and turning its detections into map objects.**

> **Status: completed research project (December 2026).** Results and conclusions are final; the
> deliberate scope decisions and the planned extensions are listed under
> [Scope and future work](#scope-and-future-work).

<p align="center">
  <a href="https://mikedidem.github.io/road-features-dinov3/"><b>🗺️ Live map</b></a> &nbsp;·&nbsp;
  <a href="https://70mn3y6av8.execute-api.us-east-2.amazonaws.com/"><b>🔍 Try the model</b></a> <sub>(access code on request)</sub> &nbsp;·&nbsp;
  <a href="docs/REPORT.md"><b>📄 Full report</b></a>
</p>

<p align="center"><img src="docs/images/loop_detections.gif" width="560" alt="The fine-tuned model running on my own drive through downtown Chicago: road in purple, poles in green, signs in yellow, lights in red"></p>
<p align="center"><sub>The final model on my own phone video, recorded in downtown Chicago on 9 July 2025. It never saw this video in training.</sub></p>

## Live demo

| | |
|---|---|
| 🗺️ **[Map](https://mikedidem.github.io/road-features-dinov3/)** | The poles, signs and lights detected in the Chicago drive, placed on the map and compared with OpenStreetMap. Open to everyone, always online. |
| 🔍 **[Test the model](https://70mn3y6av8.execute-api.us-east-2.amazonaws.com/)** | Run the model on the demo drive, your own photo or video, or your phone camera. **Running the model needs an access code: please request it from me.** |

The map is hosted on GitHub Pages and is always available. The model runs on a small CPU server
on AWS (a few seconds per image), which is online for limited periods.

> 📄 **Full report:** [`docs/REPORT.md`](docs/REPORT.md) covers methods, every result with confidence
> intervals, error analysis, mapping, deployment, optimization, drift monitoring and 34 references.
> The complete experiment log is [`docs/METHODS.md`](docs/METHODS.md).

## Motivation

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

This project therefore asks: **to what extent can a general-purpose self-supervised vision
foundation model (DINOv3), fine-tuned on public driving data, segment these thin structures well
enough to support map construction, and what are its failure modes?**

**Contributions.**
1. A controlled comparison of adaptation strategies under a fixed compute budget: frozen-backbone
   heads, LoRA, and full fine-tuning with an EoMT mask-transformer head.
2. Evidence that joint multi-dataset training outperforms weight-space merging (linear, TIES) and
   output ensembles, with paired bootstrap intervals on held-out test sets.
3. A label audit that identified a class-mapping error in my own preprocessing and 36 corrupted
   BDD100K test masks, with their effect on the reported scores quantified.
4. A size-stratified error analysis showing that recall collapses below 8 × 8 px and that missed
   objects are absorbed into background rather than confused with one another.
5. An end-to-end prototype from monocular video to georeferenced map objects, compared against
   OpenStreetMap.
6. A deployed inference service with label-free drift monitoring, and an evaluation of latency,
   precision and quantization trade-offs.

## Pipeline

```mermaid
flowchart LR
  subgraph A["1 · Model development"]
    direction TB
    D[BDD100K + Mapillary Vistas<br/>5k images each] --> AU[Label audit<br/>mapping fix, corrupt masks]
    AU --> FT[Fine-tune DINOv3 ViT-S/16<br/>+ EoMT head, joint training]
    FT --> EV[Held-out test sets<br/>paired bootstrap 95% CIs]
  end
  subgraph B["2 · Video to map"]
    direction TB
    V[Dashcam / phone video] --> SG[Per-frame segmentation<br/>road, pole, sign, light]
    V --> VG[Camera poses + depth<br/>VGGT-1B]
    SG --> LF[Lift detections to 3D<br/>georeference on intersections]
    VG --> LF
    LF --> OB[Map objects with lat/lon<br/>compared with OpenStreetMap]
  end
  subgraph C["3 · Production"]
    direction TB
    API[Docker + FastAPI service<br/>and batch video job] --> AWS[AWS: API Gateway, EC2, S3]
    AWS --> MON[CloudWatch: latency,<br/>throughput, confidence]
    MON --> DR[Drift alarm<br/>retraining trigger]
  end
  EV --> SG
  EV --> API
  DR -.-> FT
```

Stage 1 produces and validates the model ([report §2–6](docs/REPORT.md#2-data)), stage 2 turns its
detections into map objects ([§7](docs/REPORT.md#7-from-pixels-to-a-map)), and stage 3 serves and
monitors it ([§8–10](docs/REPORT.md#8-deployment-on-aws)). The dashed arrow is the retraining
loop: the drift alarm runs live, and the labelling and retraining steps it triggers are a
documented design ([§10](docs/REPORT.md#10-drift-monitoring)).

## Highlights

| | |
|---|---|
| **Model** | DINOv3 ViT-S/16 (21.6 M parameters) with an EoMT mask-transformer head, fine-tuned for road, pole, traffic sign, traffic light and other |
| **Best result** | Joint training on BDD100K + Mapillary Vistas: **0.791 mIoU on the Mapillary test set and 0.727 on BDD100K (clean)** |
| **Rigour** | Paired bootstrap 95% intervals for the key model comparisons. Final settings were chosen on validation, and each final model was scored once on the held-out test sets. |
| **Data quality** | The label audit found a lane-marking mapping error in my own data preparation (fixed), and **36 corrupted BDD100K test masks** (reported separately) |
| **Key finding** | Joint training outperforms weight merging (model soups, TIES) and output ensembles. Where data cannot be pooled, a linear merge is the strongest fallback. |
| **Where it fails** | Small objects. For the joint model, poles, signs and lights larger than 32×32 px are found 80–97% of the time; those under 8×8 px, 7–41%. |
| **Mapping** | Phone video → segmentation → VGGT poses and depth → objects with lat/lon → compared with OpenStreetMap |
| **Production** | Docker API and batch video job on AWS (S3, EC2, IAM, API Gateway, CloudWatch) |
| **Speed** | 3.0× faster on GPU at batch size 1 (349 → 115 ms per image, RTX 2060 SUPER) for −0.3 mIoU. Naive CPU int8 quantization was tested and rejected: 4% faster, −27 points on BDD, poles hit hardest. |
| **Monitoring** | A label-free drift monitor whose CloudWatch alarm is the retraining trigger |

<p align="center"><img src="docs/images/test_results.png" width="680" alt="Test mIoU of every model on Mapillary and BDD100K"></p>

<p align="center"><img src="docs/images/progression.png" width="680" alt="BDD100K validation mIoU at each stage of the project"></p>

<table><tr>
<td width="50%"><img src="docs/images/web_map.jpg" alt="Detections from my video on the map, compared with OpenStreetMap"><br><sub>Detections placed on the map and compared with OpenStreetMap: 4 agree, 6 in-view OpenStreetMap features unmatched, 37 candidate additions.</sub></td>
<td width="50%"><img src="docs/images/drift_signal.png" alt="Model confidence as a drift signal"><br><sub>Drift signal: confidence drops at night and when the camera points away from the street.</sub></td>
</tr></table>

## Experimental progression

| # | Step | Result |
|---|---|---|
| 1 | Corrected the IoU metric inherited from the starting code | the same model: 0.418 before, **0.478** after |
| 2–3 | Frozen backbone with a linear head; resolution pilot; 50-epoch schedule | input resolution is the dominant factor; 0.565 |
| 4 | Cross-entropy vs OHEM vs Dice | the loss is not the bottleneck; hypothesis: the 1/16 output stride |
| 5 | A 1/4-resolution detail head (own design), at 1024 px input | 0.675; pole IoU doubled (head and resolution changed together) |
| 6 | LoRA, rank 32 | 0.651; not pursued further |
| 7 | Published DINOv3 EoMT, zero-shot | 0.701 without task training; adopted as the base model |
| 8 | **Label audit** | mapping error corrected; corrupted BDD masks identified and reported |
| 9 | Full fine-tuning: BDD-only, Mapillary-only, joint | validation mIoU: BDD-only 0.748 (BDD); Mapillary-only 0.796 (Mapillary); joint 0.764 (BDD), 0.795 (Mapillary) |
| 10–11 | Merging and ensembles vs joint training, on held-out test sets with bootstrap intervals | **joint training matches or exceeds every alternative on both test sets** |
| 12 | Size-stratified error analysis | failures concentrate on small objects, absorbed into background |
| 13 | Mapping prototype on a Chicago drive | end-to-end pipeline, compared against OpenStreetMap |
| 14 | Docker service on AWS | $1.70 per video hour on CPU |
| 15 | Latency optimization and quantization | 3.0× on GPU at batch 1; int8 on CPU rejected (accuracy) |
| 16 | Drift monitoring | aggregate confidence as a label-free retraining trigger |

## Scope and future work

This was a time-boxed project with a fixed compute budget, and its scope was chosen to answer the
research question within it. Each choice is documented, with its effect on the conclusions, in
[report §11](docs/REPORT.md#11-scope-and-future-work).

- **Scope decisions:** 5,000-image training subsets (so every method was compared on the same
  data); one training run per final model; four map classes; per-frame segmentation; mapping shown
  on one drive; a CPU server for the public demo.
- **Future work, in priority order**, each framed as a question for the next experiment:
  1. **Small-object recall:** compare higher input resolution and targeted tiling at comparable
     inference budgets, reporting recall by object size and class alongside mIoU.
  2. **Map accuracy:** use GPS/IMU camera poses and independently surveyed object locations to
     measure position error, missed objects and duplicate detections.
  3. **Tracking across frames:** test whether combining observations improves object recall and
     localisation and reduces duplicates on the same surveyed routes.
  4. **Robustness of the model ranking:** repeat the joint-versus-merge comparison across training
     seeds, then measure the effect of the full training splits.
  5. **Extended label set:** lane markings and road boundaries, with consistent definitions across
     datasets and metrics suited to lines and boundaries.
  6. **Drift alarm validation** before automating retraining: how often it catches real
     performance drops, and how often it raises false alarms across cameras and conditions.

## Repository layout

```
docs/REPORT.md          the full write-up
docs/METHODS.md         complete experiment log (configurations, caveats, sources)
src/img_seg/            model code: metric, heads, losses, LoRA, merging/ensembles, LightlyTrain fine-tuning
notebooks/              Colab notebooks: dataset preparation, fine-tuning, merging, test evaluation
tools/audit/            label audit, test scoring with bootstrap intervals, error analysis
tools/loop_map/         video → segmentation → VGGT → 3D → map → OpenStreetMap comparison
tools/latency_study.py, fusion_agreement.py, quantization_study.py, drift_signal.py, report_figures.py
deploy/                 Docker service, batch video job, AWS scripts, deployment overview
data/                   split id lists and preparation manifests (datasets themselves not included)
tests/                  unit tests (merging, ensembles, evaluation caches, notebooks) and a notebook dry run, all in CI
train_segmentation.py   frozen-backbone and LoRA training (early stages); evaluate_/infer_seg_* alongside
```

## Quick start

```bash
pip install -r requirements.txt lightly-train==0.18.2

# serve a trained model locally (web page, live mode, API)
docker build -t road-features -f deploy/Dockerfile deploy
docker run --gpus all -p 8080:8080 -v /path/to/models:/models -e MODEL_URI=/models/joint.pt road-features
# open http://localhost:8080
```

Step-by-step instructions for training and evaluation are given in
[`docs/REPORT.md` §12](docs/REPORT.md#12-repository-layout-and-how-to-reproduce); the AWS
deployment is described in [`deploy/DEPLOY.md`](deploy/DEPLOY.md).

The datasets are not redistributed with this repository. BDD100K and Mapillary Vistas can be
obtained from their official websites under their respective licences. The exact image ids of
every split, and the preparation settings, are provided in [`data/`](data/README.md).

## Acknowledgements

- **Starting code:** the repository began from Sovit Ranjan Rath's
  [`dinov3_stack`](https://github.com/sovit-123/dinov3_stack) (MIT and the DINOv3 License). The
  segmentation research, audit, mapping, deployment, optimization and monitoring work described here
  is my own.
- **Models and libraries:** DINOv3 (Meta), LightlyTrain and EoMT (AGPL-3.0), VGGT (non-commercial).
- **Data:** BDD100K, Mapillary Vistas, © OpenStreetMap contributors.

Full credits and references are in [the report](docs/REPORT.md#13-acknowledgements-and-licences).

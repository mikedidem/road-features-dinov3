# Road features from street imagery

[![CI](https://github.com/mikedidem/road-features-dinov3/actions/workflows/ci.yml/badge.svg)](https://github.com/mikedidem/road-features-dinov3/actions/workflows/ci.yml)

**Fine-tuning DINOv3 to find poles, traffic signs and traffic lights, testing it honestly on two
datasets, and turning its detections into map objects.**

> **Status: completed research project (December 2026).** Results and conclusions are final; the
> deliberate scope decisions and the planned extensions are listed under
> [Scope and future work](#scope-and-future-work).

<p align="center">
  <a href="https://70mn3y6av8.execute-api.us-east-2.amazonaws.com/map"><b>🗺️ Live map</b></a> &nbsp;·&nbsp;
  <a href="https://70mn3y6av8.execute-api.us-east-2.amazonaws.com/"><b>🔍 Try the model</b></a> <sub>(access code on request)</sub> &nbsp;·&nbsp;
  <a href="docs/REPORT.md"><b>📄 Full report</b></a>
</p>

<p align="center"><img src="docs/images/loop_detections.gif" width="560" alt="The fine-tuned model running on my own drive through downtown Chicago: road in purple, poles in green, signs in yellow, lights in red"></p>
<p align="center"><sub>The final model on my own phone video, recorded in downtown Chicago on 9 July 2025. It never saw this video in training.</sub></p>

## Live demo

| | |
|---|---|
| 🗺️ **[Map](https://70mn3y6av8.execute-api.us-east-2.amazonaws.com/map)** | The poles, signs and lights detected in the Chicago drive, placed on the map and compared with OpenStreetMap. Open to everyone. |
| 🔍 **[Test the model](https://70mn3y6av8.execute-api.us-east-2.amazonaws.com/)** | Run the model on the demo drive, your own photo or video, or your phone camera. **Running the model needs an access code: please request it from me.** |

The demo runs on a small CPU server on AWS (a few seconds per image) and is online for a limited time.

> 📄 **Full report:** [`docs/REPORT.md`](docs/REPORT.md) covers methods, every result with confidence
> intervals, error analysis, mapping, deployment, optimization, drift monitoring and 34 references.
> The complete experiment log is [`docs/METHODS.md`](docs/METHODS.md).

## Why

Automated vehicles and driver-assistance systems depend on maps that know where every traffic
sign, traffic light and pole is, and what each sign says. Detecting and locating these road
features automatically is what keeps such maps useful. But streets change constantly: signs are
added, moved and removed, and a map that falls behind leads to unreliable navigation for every
system that depends on it. Surveying by hand cannot keep pace at city scale. What is needed is a
pipeline that detects and locates road features automatically in ordinary camera footage and
keeps the map up to date at scale.

The first step of such a pipeline is a model that finds these objects reliably, and that is hard
for a specific, measurable reason: they are tiny. In BDD100K at 1024 px
width, the median pole is 7 px wide and the median traffic light 10 px. A ViT-S/16 reads the image
in 16×16-pixel patches, so most of these objects are smaller than the unit the model sees. A
single benchmark score hides this, because it is dominated by large regions like road and
buildings.

So the question was practical: **can a general-purpose vision foundation model (DINOv3),
fine-tuned on public driving data, find these thin objects well enough to put them on a map, and
where exactly does it break?**

## Highlights

| | |
|---|---|
| **Model** | DINOv3 ViT-S/16 (21.6 M parameters) with an EoMT mask-transformer head, fine-tuned for road, pole, traffic sign, traffic light and other |
| **Best result** | Joint training on BDD100K + Mapillary Vistas: **0.791 mIoU on the Mapillary test set and 0.727 on BDD100K (clean)** |
| **Rigour** | Paired bootstrap 95% intervals for every comparison. Decisions were made on validation, and the test sets were scored once per model. |
| **Data quality** | The label audit found a lane-marking mapping error in my own data preparation (fixed), and **36 corrupted BDD100K test masks** (reported separately) |
| **Key finding** | Joint training beats weight merging (model soups, TIES) and output ensembles. If data can't be pooled, a linear merge is the best fallback. |
| **Where it fails** | Small objects: more than 32×32 px, found 76–97% of the time; under 8×8 px, only 3–45% |
| **Mapping** | Phone video → segmentation → VGGT poses and depth → objects with lat/lon → compared with OpenStreetMap |
| **Production** | Docker API and batch video job on AWS (S3, EC2, IAM, API Gateway, CloudWatch) |
| **Speed** | 3.2× faster on GPU (349 → 108 ms per image) for −0.3 mIoU. Naive CPU int8 quantization was tested and rejected: 4% faster, −27 points on BDD, poles hit hardest. |
| **Monitoring** | A label-free drift monitor whose CloudWatch alarm is the retraining trigger |

<p align="center"><img src="docs/images/test_results.png" width="680" alt="Test mIoU of every model on Mapillary and BDD100K"></p>

<p align="center"><img src="docs/images/progression.png" width="680" alt="BDD100K validation mIoU at each stage of the project"></p>

<table><tr>
<td width="50%"><img src="docs/images/web_map.jpg" alt="Detections from my video on the map, compared with OpenStreetMap"><br><sub>Detections placed on the map and compared with OpenStreetMap: 4 agree, 6 missed, 37 candidate additions.</sub></td>
<td width="50%"><img src="docs/images/drift_signal.png" alt="Model confidence as a drift signal"><br><sub>Drift signal: confidence drops at night and when the camera points away from the street.</sub></td>
</tr></table>

## The project in sixteen steps

| # | Step | Result |
|---|---|---|
| 1 | Fixed the starting code's IoU metric | the same model scored 0.418 before the fix and **0.478** after |
| 2–3 | Frozen backbone with a simple head; resolution pilot; 50-epoch recipe | resolution is the biggest lever; 0.565 |
| 4 | Cross-entropy vs OHEM vs Dice | the loss isn't the bottleneck; the 1/16 output grid is |
| 5 | My own 1/4-resolution detail head | 0.675; pole IoU doubled |
| 6 | LoRA, rank 32 | 0.651; dropped |
| 7 | Published DINOv3 EoMT, zero-shot | 0.701 without training, so I switched to it |
| 8 | **Label audit** | mapping fixed; corrupted BDD masks found and reported |
| 9 | Full fine-tuning: BDD-only, Mapillary-only, joint | |
| 10–11 | Merges and ensembles vs joint, on the test sets with bootstrap intervals | **joint wins** |
| 12 | Error analysis | small objects; misses become background |
| 13 | Mapping prototype from my own Chicago video | working pipeline, checked against OpenStreetMap |
| 14 | Docker service on AWS | $1.70 per video hour on CPU |
| 15 | Latency optimization and quantization | 3.2× on GPU; int8 on CPU rejected (accuracy) |
| 16 | Drift monitoring | aggregate confidence alarm as the retraining trigger |

## Scope and future work

This was a time-boxed project with a fixed compute budget, and its scope was chosen to answer the
research question within it. Each choice is documented, with its effect on the conclusions, in
[report §11](docs/REPORT.md#11-scope-and-future-work).

- **Scope decisions:** 5,000-image training subsets (so every method was compared on the same
  data); one training run per final model; four map classes; per-frame segmentation; mapping shown
  on one drive; a CPU server for the public demo.
- **Future work, in priority order:**
  1. tracking objects across video frames;
  2. lane markings and road boundaries as new classes;
  3. full-data training with multiple seeds;
  4. measuring mapping accuracy with GPS/IMU and surveyed positions;
  5. small-object methods;
  6. closing the retraining loop behind the drift alarm.

## Repository layout

```
docs/REPORT.md          the full write-up
docs/METHODS.md         complete experiment log (configurations, caveats, sources)
src/img_seg/            model code: metric, heads, losses, LoRA, merging/ensembles, LightlyTrain fine-tuning
notebooks/              Colab notebooks: dataset preparation, fine-tuning, merging, test evaluation
tools/audit/            label audit, test scoring with bootstrap intervals, error analysis
tools/loop_map/         video → segmentation → VGGT → 3D → map → OpenStreetMap comparison
tools/latency_study.py, quantization_study.py, drift_signal.py, report_figures.py
deploy/                 Docker service, batch video job, AWS scripts, step-by-step DEPLOY.md
tests/                  unit tests for merging and ensembles (run in CI)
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

Training, evaluation and the AWS deployment are described step by step in
[`docs/REPORT.md` §12](docs/REPORT.md#12-repository-layout-and-how-to-reproduce) and
[`deploy/DEPLOY.md`](deploy/DEPLOY.md). The datasets aren't included; get them from their official
sites.

## Acknowledgements

- **Starting code:** the repository began from Sovit Ranjan Rath's
  [`dinov3_stack`](https://github.com/sovit-123/dinov3_stack) (MIT and the DINOv3 License). The
  segmentation research, audit, mapping, deployment, optimization and monitoring work described here
  is my own.
- **Models and libraries:** DINOv3 (Meta), LightlyTrain and EoMT (AGPL-3.0), VGGT (non-commercial).
- **Data:** BDD100K, Mapillary Vistas, © OpenStreetMap contributors.

Full credits and references are in [the report](docs/REPORT.md#13-acknowledgements-and-licences).

# Deployment

The fine-tuned model is packaged as one Docker image with two entry points:

- a **real-time API**: one image in; class map, class shares, confidence and a timing breakdown out;
- a **batch job for dashcam video**: a video in S3; per-frame detections, a summary and an overlay
  video back to S3.

Measurements and the design reasoning are in [`docs/REPORT.md` §8–10](../docs/REPORT.md#8-deployment-on-aws).
This page describes the architecture and how the code is organised.

## Architecture

```
              HTTPS                       secret header
Client ─────────────► API Gateway ───────────────────────► EC2 instance ── Docker container
                     (rate limits)                         (IAM role)      ├─ FastAPI on :8080
                                                                           │    /health /predict /metrics
                                                                           └─ python -m app.batch_video
                                                                                  │
                     S3 bucket (private) ◄────────── read / write ────────────────┘
                     ├─ models/joint_vN.pt   model versions: one key each, rollback = previous key
                     ├─ code/deploy.tgz      build context for the image
                     ├─ videos/              dashcam input
                     └─ results/             detections, summary, overlay video

CloudWatch: per-video metrics from the batch job, drift alarm, dashboard
```

- **No stored credentials.** The instance gets its permissions from an IAM role limited to its own
  bucket, CloudWatch metrics and Systems Manager. Remote commands go through Systems Manager, so
  there is no SSH.
- **Model versioning.** Each model is a separate S3 key. The server loads whichever key `MODEL_URI`
  names, so rolling back means pointing it at the previous key.

## Code

| Path | Role |
|---|---|
| `app/segmenter.py` | Loads the model (local path or `s3://`); batched prediction; normalised per-pixel class distribution; three label-free drift signals; optional low-resolution fusion (`FAST=1`) |
| `app/server.py` | FastAPI: `GET /health`, `POST /predict`, `GET /metrics` (latency p50/p95, throughput, rolling drift signals over the last 500 requests) and the demo pages |
| `app/batch_video.py` | Video in; `frames.jsonl`, `summary.json` and optionally `overlay.mp4` out; reports throughput, real-time factor and cost per video hour; publishes metrics to CloudWatch |
| `app/overlay.py` | Draws the classes on a frame |
| `Dockerfile`, `Dockerfile.cpu` | GPU image (PyTorch 2.5.1, CUDA 12.1) and CPU image |
| `bench_client.py` | Client-side latency and throughput measurement |
| `aws/up.sh` / `aws/down.sh` | Create / remove the bucket, IAM role, security group and instance (`--all` removes everything) |
| `aws/redeploy.sh` | Ship a code update: upload, cached rebuild, restart |
| `aws/apigw.sh` | Public HTTPS address through API Gateway |
| `aws/cloudfront.sh` | Alternative public address through CloudFront (needs an account verified for CloudFront) |
| `aws/monitoring.sh` | CloudWatch drift alarm and dashboard |
| `aws/resume.sh` | Restart a stopped instance and re-point API Gateway at its new address |

The scripts read the AWS CLI's configured account and region, and keep the ids of what they create
in `aws/state.env`, which is not committed.

## Running it locally

```bash
docker build -t road-features -f deploy/Dockerfile deploy        # or Dockerfile.cpu
docker run --gpus all -p 8080:8080 -v /path/to/models:/models \
  -e MODEL_URI=/models/joint.pt -e HALF=1 road-features
curl localhost:8080/health
curl -F "file=@frame.jpg" localhost:8080/predict
```

Settings, all optional:

| Variable | Effect |
|---|---|
| `MODEL_URI` | Model checkpoint, a local path or `s3://` key |
| `HALF=1` | fp16 on GPU |
| `FAST=0` | Turns off low-resolution fusion (on by default) |
| `RATE_PER_MIN` | Per-client request limit (default 40) |
| `DEMO_CODE` | If set, `/predict` requires header `X-Demo-Code` |
| `ORIGIN_SECRET` | If set, only requests carrying this header (added by API Gateway) are served |

## Measured performance

| Where | Model time per image | Round trip |
|---|---|---|
| Local Docker, RTX 2060 SUPER, fp16 | 93 ms | 143 ms (7.3 images/s) |
| AWS m7i-flex.large (2 vCPU) | 12.2 s | 14.4 s |
| AWS c7i.2xlarge (8 vCPU) | 3.2 s | 3.9 s |

The batch job on the c7i.2xlarge, at 1 frame per second of video, costs about **$1.70 per video
hour**. A GPU is about 30 times faster than the 8-core CPU, so processing video at fleet scale
needs GPU workers, or a lower input resolution (REPORT §9).

## Protections on the public demo

| Layer | Effect |
|---|---|
| Origin secret | API Gateway adds a secret header; the server rejects requests without it, so the instance's own address is useless on its own |
| Access code | Running the model requires a code, which is kept outside the repository |
| Rate limits | API Gateway: 5 requests/s (burst 10). Application: 40 requests/min per client |
| Concurrency | One image at a time; others wait up to 20 s, then receive 503 |
| Upload cap | 12 MB per image |
| Cost | The instance has a fixed hourly price, so traffic cannot raise the bill much; a budget limit covers the rest |

## Monitoring

`aws/monitoring.sh` creates a CloudWatch alarm that fires when the 5-minute mean confidence falls
below 0.87, between the values measured on day (0.91) and night (0.86) validation images, and a
dashboard showing throughput, latency, confidence against the threshold, and alarm state. How the
signal was validated, and its limits, are in REPORT §10.

## Production design (not built)

1. **Ingest:** dashcam uploads to S3 raise events (EventBridge or SQS).
2. **Process:** autoscaling GPU workers (AWS Batch or ECS) run `batch_video`.
3. **Locate:** detections plus GPS/IMU poses become map objects in a spatial database.
4. **Monitor:** latency, throughput, errors and cost per video hour; drift signals by region,
   camera and time of day.
5. **Retrain:** an alarm sends the least-confident frames for labelling and starts fine-tuning. The
   new model becomes a new S3 key and goes live only if it beats the current model on a fixed,
   versioned test set.

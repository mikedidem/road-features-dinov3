# Deploying the road-feature model on AWS: step-by-step tutorial

This guide deploys the fine-tuned DINOv3 EoMT segmentation model (road, pole, traffic sign,
traffic light) as:
- a **real-time API**: send one image, get class shares, confidence and timing back;
- a **batch job for dashcam video**: video in S3, per-frame detections and an overlay video back to S3.

Every step is shown twice: **(Web)** by clicking in the AWS console, and **(CLI)** with commands
on your own computer. `deploy/aws/up.sh` does all the CLI steps in one go; `deploy/aws/down.sh` undoes them.

```
Laptop ──upload──► S3 bucket ─┬─ models/joint_v1.pt      (model "registry": one key per version)
                              ├─ code/deploy.tgz         (Dockerfile + app/)
                              ├─ videos/*.mov            (dashcam input)
                              └─ results/...             (detections, summary, overlay video)
                                     ▲ read / write (IAM role, no keys on the machine)
EC2 machine (CPU or GPU) ── Docker container ─┬─ API on port 8080  (/health, /predict, /metrics)
                                              └─ python -m app.batch_video  (batch job)
```

## 0. What is in `deploy/`

| File | What it does |
|---|---|
| `app/segmenter.py` | Loads the model (local path or `s3://`), predicts batches, returns the class map, class shares, **confidence** (label-free drift signal) and a timing breakdown |
| `app/server.py` | FastAPI app: `GET /health`, `POST /predict`, `GET /metrics` (latency p50/p95, throughput, rolling confidence) |
| `app/batch_video.py` | Video in, `frames.jsonl` + `summary.json` (+ `overlay.mp4`) out; reports frames/s, real-time factor, cost per video hour |
| `app/overlay.py` | Draws the classes on a frame |
| `Dockerfile` | GPU image (PyTorch 2.5.1, CUDA 12.1), ~8 GB |
| `Dockerfile.cpu` | CPU-only image, ~2 GB |
| `requirements.txt` | Python packages for the images |
| `bench_client.py` | Measures the API from the client side (latency and throughput) |
| `aws/up.sh`, `aws/down.sh` | All AWS steps below, automated |
| `aws/resume.sh` | Restart a stopped demo and re-point API Gateway at its new address |

## 1. Test locally first

```bash
# Build the image (from dinov3_stack/deploy)
docker build -t road-features:local .
# Run it on the local GPU, with the model folder mounted read-only
docker run -d --name rf-test --gpus all -p 8080:8080 \
  -v "<path to exported_models>:/models:ro" -e MODEL_URI=/models/exported_last.pt road-features:local
curl localhost:8080/health
curl -F "file=@some_frame.jpg" localhost:8080/predict
```
On Windows Git Bash, run `export MSYS_NO_PATHCONV=1` first, or Git Bash rewrites `/models/...`
into a Windows path.

Why: if it works in the container locally, it will work the same way on AWS.

## 2. Account setup (once)

1. **Plan.** New accounts start on the *Free plan*, which only allows small instance types
   (t3, m7i-flex.large ...). For GPU machines: Billing and Cost Management -> **Upgrade plan**.
   Credits still apply first.
2. **Budget alert.** Billing -> **Budgets** -> Create budget -> Monthly cost budget -> $20 -> your email.
3. **GPU quota.** New accounts have 0 GPU vCPUs.
   - (Web) **Service Quotas** -> Amazon EC2 -> "Running On-Demand G and VT instances" -> Request increase -> **4**.
   - (CLI) `aws service-quotas request-service-quota-increase --service-code ec2 --quota-code L-DB2E81BA --desired-value 4`
   - It may open a support case: a person reviews it (hours to a day).
4. **CLI sign-in** on your computer:
   - Install the AWS CLI v2.
   - `aws login` (browser sign-in, no keys), or `aws configure` with an access key from IAM -> Users ->
     Security credentials.
   - Region: your account's home region (here `us-east-2`).
   - Check: `aws sts get-caller-identity`.

## 3. S3 bucket and files

The bucket is private storage for the model, code, input videos and results.

- **(Web)** S3 -> Create bucket -> name `road-features-<account>-<region>` -> keep "Block all public
  access" on -> Create. Then upload into folders: `models/joint_v1.pt`, `code/deploy.tgz`, `videos/...`.
- **(CLI)**
  ```bash
  aws s3api create-bucket --bucket $BUCKET --create-bucket-configuration LocationConstraint=us-east-2
  aws s3 cp exported_last.pt s3://$BUCKET/models/joint_v1.pt
  tar -czf deploy.tgz -C deploy Dockerfile Dockerfile.cpu requirements.txt app
  aws s3 cp deploy.tgz s3://$BUCKET/code/deploy.tgz
  aws s3 cp IMG_2438.MOV s3://$BUCKET/videos/IMG_2438.MOV
  ```

**Model versioning:** a new model is uploaded as `models/joint_v2.pt`, and the server is started
with `MODEL_URI=s3://.../joint_v2.pt`. Rolling back = pointing back to v1.

## 4. IAM role for the machine (permissions without keys)

The machine gets a role instead of stored keys. It can only read and write this bucket, send
metrics, and be reached by Systems Manager (SSM) for remote commands without SSH.

- **(Web)** IAM -> Roles -> Create role:
  1. Trusted entity: AWS service, **EC2**.
  2. Attach the managed policy **AmazonSSMManagedInstanceCore**.
  3. After creating it, add an inline policy allowing `s3:GetObject`, `s3:PutObject` and
     `s3:ListBucket` on your bucket, plus `cloudwatch:PutMetricData`.
  4. Name it `road-features-ec2`.
- **(CLI)** see section 2 of `aws/up.sh` (`create-role`, `attach-role-policy`, `put-role-policy`,
  `create-instance-profile`).

## 5. Security group (firewall)

Opens port 8080 to **your IP only**.

- **(Web)** EC2 -> Security Groups -> Create:
  1. Name it `road-features-sg`.
  2. Add an inbound rule: Custom TCP, port **8080**, source **My IP**.
- **(CLI)** `aws ec2 create-security-group ...` and `aws ec2 authorize-security-group-ingress --port 8080 --cidr <your-ip>/32`.

## 6. Launch the machine

| | CPU option | GPU option |
|---|---|---|
| Instance type | `m7i-flex.large` (free plan) or `c7i.2xlarge` | `g4dn.xlarge` (NVIDIA T4 16 GB) |
| Image (AMI) | Ubuntu 22.04 | **Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)**: driver, Docker and NVIDIA container toolkit included |
| Disk | 30 GB gp3 | 60 GB gp3 |
| Docker file | `Dockerfile.cpu` | `Dockerfile` |
| Approx. price (us-east-2) | $0.10-0.36 / h | ~$0.53 / h |

- **(Web)** EC2 -> Launch instance:
  1. Choose the name, AMI and instance type.
  2. Key pair: *proceed without* (we use SSM).
  3. Network: select `road-features-sg`.
  4. Storage: set the disk size.
  5. Advanced details -> IAM instance profile: `road-features-ec2`.
  6. Advanced details -> **User data**: paste the boot script below.
- **(CLI)** `aws ec2 run-instances --image-id ... --instance-type ... --iam-instance-profile Name=road-features-ec2 --security-group-ids ... --user-data file://userdata.sh`

**User data** (runs once at first boot; GPU version):
```bash
#!/bin/bash
set -ex
mkdir -p /srv/build && cd /srv/build
aws s3 cp s3://BUCKET/code/deploy.tgz . && tar -xzf deploy.tgz
docker build -t road-features:latest . > /var/log/road-features-build.log 2>&1
docker run -d --name api --restart unless-stopped --gpus all -p 8080:8080 -e HALF=1 \
  -e MODEL_URI=s3://BUCKET/models/joint_v1.pt -e AWS_DEFAULT_REGION=us-east-2 road-features:latest
```
For CPU: first install Docker and the AWS CLI (`apt-get install -y docker.io unzip` plus the CLI
installer), use `-f Dockerfile.cpu`, drop `--gpus all`, and set `HALF=0`.

The first boot builds the image: about 10 minutes.

## 7. Check it and run commands remotely

- Health: open `http://<public-ip>:8080/health` in a browser (from your IP).
- Remote shell without SSH:
  - (Web) EC2 -> select the instance -> **Connect** -> Session Manager -> Connect.
  - (CLI) `aws ssm send-command --instance-ids <id> --document-name AWS-RunShellScript --parameters 'commands=["docker ps"]'`
- Logs: `/var/log/road-features-build.log`, `docker logs api`.

## 8. Use it

**Real-time API** (one image):
```bash
curl -F "file=@frame.jpg" http://<ip>:8080/predict
curl http://<ip>:8080/metrics
python deploy/bench_client.py --url http://<ip>:8080 --images <folder of jpg> --n 30 --concurrency 4 --label "T4 GPU"
```

**Batch job on a dashcam video** (on the machine, via Session Manager):
```bash
docker run --rm --gpus all -e AWS_DEFAULT_REGION=us-east-2 road-features:latest \
  python -m app.batch_video --input s3://BUCKET/videos/IMG_2438.MOV \
  --output s3://BUCKET/results/IMG_2438/ --model s3://BUCKET/models/joint_v1.pt \
  --fps 3 --batch 2 --crop-top 0.57 --half --overlay --price-per-hour 0.526
aws s3 cp s3://BUCKET/results/IMG_2438/summary.json -
```

## 8b. Public HTTPS address (for showing it to someone)

**CloudFront** was the first choice, but new accounts must be verified by AWS Support before they can
create distributions. So: **API Gateway (HTTP API)** in front of the instance. `aws/apigw.sh`:
- (Web) API Gateway -> Create API -> HTTP API:
  - integration HTTP, URL `http://<instance-public-dns>:8080/{proxy}`, route `ANY /{proxy+}`, plus `GET /`
    to `http://<dns>:8080/`;
  - stage `$default` with auto-deploy;
  - under Integration -> Parameter mapping, *overwrite header* `x-origin-secret` = a long random value.
- Result: `https://<id>.execute-api.us-east-2.amazonaws.com/`. HTTPS also lets phones use the camera page.

**How the public demo is limited:**
| Layer | What it does |
|---|---|
| Secret header | The gateway adds `x-origin-secret`; the server rejects any request without it, so the raw IP gives 403 |
| Access code | `/predict` needs header `X-Demo-Code`; the page asks for it once. The code is kept outside the repo, in `Documents\road_features_demo_code.txt`, and passed as `DEMO_CODE` by `redeploy.sh` |
| Rate limits | API Gateway: 5 requests/s (burst 10). App: 40 requests/min per client IP |
| One at a time | The model serves one image at a time; others wait up to 20 s, then get 503 |
| Upload cap | 12 MB per image (the gateway's own limit is 10 MB) |
| Cost | The instance is a fixed hourly price, so traffic cannot raise the bill much; the budget alert watches the rest |
| Time | Shut down after the demo (section 9) |

Code updates: `bash deploy/aws/redeploy.sh` (upload, cached rebuild, restart; keeps the code and secret).

## 9. Shut down (stop paying)

- **(Web)** EC2 -> select the instance -> Instance state -> **Terminate**. To remove everything: empty
  and delete the bucket, delete the security group, delete the IAM role.
- **(CLI)** `bash deploy/aws/down.sh` (instance only) or `bash deploy/aws/down.sh --all` (everything).
  Also delete the API Gateway (`aws apigatewayv2 delete-api --api-id <id>`) and the CloudWatch alarm
  and dashboard if no longer needed.

A stopped instance still bills for its disk; a terminated one bills nothing. S3 costs cents per GB per month.

**Pause and resume.** To pause the demo without deleting anything, stop the instance (console:
Instance state -> **Stop**; an AWS Budgets action can do this automatically when spending reaches a
threshold). To bring it back, run `bash deploy/aws/resume.sh`. Starting a stopped instance gives
it a new public address, so the script also re-points API Gateway at it, ships the current code and
waits for the public health check. Pressing **Start** in the console alone leaves the public URL
pointing at the old address.

## 10. Production design (a plan; not built)

1. **Ingest.** Dashcams upload to S3. Each upload sends an event (S3 -> EventBridge/SQS).
2. **Process.** Autoscaling GPU workers (AWS Batch or ECS on g4dn/g5) run `batch_video`.
   Batch frames for throughput.
3. **Locate.** Detections + GPS/IMU poses -> map objects (lat/lon) -> PostGIS (RDS) or the map pipeline.
4. **Monitor.**
   - CloudWatch: latency p50/p95, frames/s, errors, cost per video hour.
   - Drift signals per region, camera and time of day: mean confidence, low-confidence share,
     class shares.
5. **Retrain trigger.** When confidence drops below the reference from validation (new city, night,
   new camera), an alarm:
   - sends the low-confidence frames for labelling;
   - starts a fine-tuning job (SageMaker training);
   - stores the new model as `models/joint_vN.pt`, which goes live only if it beats the old model
     on a fixed test set.

## Troubleshooting seen while building this

| Problem | Cause | Fix |
|---|---|---|
| `ParameterNotFound` for `/aws/service/...` | Git Bash rewrote the `/aws/...` argument into a Windows path | `export MSYS_NO_PATHCONV=1` |
| `not eligible for Free Tier` | Account on the Free plan | Upgrade plan, or use `m7i-flex.large` |
| GPU launch refused | GPU quota is 0 | Request quota (section 2) |
| `charmap codec can't encode` from the CLI | Windows console encoding | `export PYTHONUTF8=1` |
| CloudFront `AccessDenied: Your account must be verified` | New-account restriction | Support case, or use API Gateway (8b) |
| Docker can't mount `G:\\` (Google Drive) | Virtual drive | Copy the model to a normal folder first |
| Container exits: `Unknown model name or checkpoint path: 'C:/Program Files/Git/models/...'` | Git Bash rewrote `-e MODEL_URI=/models/...` | `MSYS_NO_PATHCONV=1` |

#!/usr/bin/env bash
# Ship a code update to the running instance: upload code, rebuild (cached), restart the API container.
#   bash deploy/aws/redeploy.sh
set -euo pipefail
export MSYS_NO_PATHCONV=1 PYTHONUTF8=1
AWS=${AWS:-aws}
source deploy/aws/state.env
[ -z "${ORIGIN_SECRET:-}" ] && [ -f "$USERPROFILE/Documents/road_features_origin_secret.txt" ] && ORIGIN_SECRET=$(cat "$USERPROFILE/Documents/road_features_origin_secret.txt")
# Optional access code for the public demo (kept outside the repo)
[ -z "${DEMO_CODE:-}" ] && [ -f "$USERPROFILE/Documents/road_features_demo_code.txt" ] && DEMO_CODE=$(cat "$USERPROFILE/Documents/road_features_demo_code.txt")
tar -czf deploy/aws/deploy.tgz -C deploy Dockerfile Dockerfile.cpu requirements.txt app
$AWS s3 cp deploy/aws/deploy.tgz "s3://$BUCKET/code/deploy.tgz" --only-show-errors
DOCKERFILE=$([ "${HALF:-0}" = 1 ] && echo Dockerfile || echo Dockerfile.cpu)
GPU_FLAG=$([ "${HALF:-0}" = 1 ] && echo "--gpus all" || echo "")
CMD="cd /srv/build && aws s3 cp s3://$BUCKET/code/deploy.tgz . && tar -xzf deploy.tgz && docker build -q -f $DOCKERFILE -t road-features:latest . && (docker rm -f api || true) && docker run -d --name api --restart unless-stopped $GPU_FLAG -p 8080:8080 -e HALF=${HALF:-0} -e DEMO_CODE=${DEMO_CODE:-} -e ORIGIN_SECRET=${ORIGIN_SECRET:-} -e MODEL_URI=s3://$BUCKET/models/joint_v1.pt -e AWS_DEFAULT_REGION=$REGION road-features:latest"
ID=$($AWS ssm send-command --instance-ids "$INSTANCE" --document-name AWS-RunShellScript \
     --parameters "commands=[\"$CMD\"]" --query Command.CommandId --output text)
for i in $(seq 1 60); do
  sleep 5
  STATUS=$($AWS ssm get-command-invocation --command-id "$ID" --instance-id "$INSTANCE" --query Status --output text 2>/dev/null || echo Pending)
  case $STATUS in Success|Failed|Cancelled|TimedOut) break;; esac
done
echo "redeploy: $STATUS"
$AWS ssm get-command-invocation --command-id "$ID" --instance-id "$INSTANCE" --query StandardErrorContent --output text | tail -5

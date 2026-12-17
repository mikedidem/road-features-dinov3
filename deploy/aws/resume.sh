#!/usr/bin/env bash
# Bring the demo back after the instance was stopped (by hand or by a budget action).
#   bash deploy/aws/resume.sh
# A stopped instance gets a new public address when it starts, so API Gateway is re-pointed at it,
# then the current code is shipped and the public health check is waited for.
set -euo pipefail
export MSYS_NO_PATHCONV=1 PYTHONUTF8=1
AWS=${AWS:-aws}
source deploy/aws/state.env

echo "starting $INSTANCE ..."
$AWS ec2 start-instances --instance-ids "$INSTANCE" --region "$REGION" >/dev/null
$AWS ec2 wait instance-running --instance-ids "$INSTANCE" --region "$REGION"

echo "waiting for Systems Manager ..."
for _ in $(seq 1 60); do
  STATUS=$($AWS ssm describe-instance-information --region "$REGION" \
    --filters "Key=InstanceIds,Values=$INSTANCE" --query 'InstanceInformationList[0].PingStatus' --output text 2>/dev/null || true)
  [ "$STATUS" = Online ] && break
  sleep 10
done
[ "$STATUS" = Online ] || { echo "resume: instance not reachable by SSM"; exit 1; }

bash deploy/aws/apigw.sh      # re-point API Gateway at the new address
bash deploy/aws/redeploy.sh   # ship the current code and restart the container

echo "waiting for the public site ..."
for _ in $(seq 1 40); do
  CODE=$(curl -s -o /dev/null -w '%{http_code}' "$PUBLIC_URL/health" || true)
  [ "$CODE" = 200 ] && break
  sleep 10
done
echo "resume: health $CODE at $PUBLIC_URL"

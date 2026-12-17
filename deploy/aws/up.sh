#!/usr/bin/env bash
# Stand up the road-feature service on one AWS GPU instance.
#   bash deploy/aws/up.sh            (run from dinov3_stack/)
# Creates (idempotent where possible) and records ids in deploy/aws/state.env:
#   S3 bucket   road-features-<account>-<region>  models/, code/, videos/, results/
#   IAM role    road-features-ec2  (S3 on that bucket, SSM, CloudWatch metrics)
#   Sec. group  road-features-sg   (port 8080 from this machine's public IP only)
#   EC2         g4dn.xlarge (T4 16 GB), AWS Deep Learning Base GPU AMI (Ubuntu 22.04), 60 GB disk
# The instance builds the Docker image from code/deploy.tgz and starts the API on :8080.
set -euo pipefail
export MSYS_NO_PATHCONV=1  # Git Bash on Windows: keep /aws/... arguments as they are
AWS=${AWS:-aws}
REGION=${REGION:-$($AWS configure get region)}
INSTANCE_TYPE=${INSTANCE_TYPE:-g4dn.xlarge}   # CPU alternative: c7i.2xlarge
MODEL_LOCAL=${MODEL_LOCAL:-outputs/lightly_eomt_vits16_cityscapes_ft_joint_6000steps_bs8/exported_models/exported_last.pt}
VIDEO_LOCAL=${VIDEO_LOCAL:-}
AWS_DIR=deploy/aws
STATE=$AWS_DIR/state.env
touch "$STATE"; source "$STATE"
save() { grep -v "^$1=" "$STATE" > "$STATE.tmp" || true; echo "$1=$2" >> "$STATE.tmp"; mv "$STATE.tmp" "$STATE"; }

ACCOUNT=$($AWS sts get-caller-identity --query Account --output text)
BUCKET=road-features-$ACCOUNT-$REGION
save REGION "$REGION"; save BUCKET "$BUCKET"
echo "account $ACCOUNT, region $REGION, bucket $BUCKET"

# 1. Bucket + artifacts (the model file in S3 acts as a simple model registry: one key per version).
if ! $AWS s3api head-bucket --bucket "$BUCKET" >/dev/null 2>&1; then
  if [ "$REGION" = us-east-1 ]; then $AWS s3api create-bucket --bucket "$BUCKET" >/dev/null
  else $AWS s3api create-bucket --bucket "$BUCKET" --create-bucket-configuration LocationConstraint="$REGION" >/dev/null; fi
  $AWS s3api put-public-access-block --bucket "$BUCKET" --public-access-block-configuration \
    BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
fi
$AWS s3 cp "$MODEL_LOCAL" "s3://$BUCKET/models/joint_v1.pt" --only-show-errors
tar -czf deploy/aws/deploy.tgz -C deploy Dockerfile Dockerfile.cpu requirements.txt app
$AWS s3 cp deploy/aws/deploy.tgz "s3://$BUCKET/code/deploy.tgz" --only-show-errors
[ -n "$VIDEO_LOCAL" ] && $AWS s3 cp "$VIDEO_LOCAL" "s3://$BUCKET/videos/$(basename "$VIDEO_LOCAL")" --only-show-errors
echo "artifacts uploaded"

# 2. IAM role + instance profile.
ROLE=road-features-ec2
if ! $AWS iam get-role --role-name $ROLE >/dev/null 2>&1; then
  $AWS iam create-role --role-name $ROLE --assume-role-policy-document \
    '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}' >/dev/null
  $AWS iam attach-role-policy --role-name $ROLE --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
  $AWS iam create-instance-profile --instance-profile-name $ROLE >/dev/null
  $AWS iam add-role-to-instance-profile --instance-profile-name $ROLE --role-name $ROLE
fi
$AWS iam put-role-policy --role-name $ROLE --policy-name s3-and-metrics --policy-document "{
  \"Version\":\"2012-10-17\",\"Statement\":[
   {\"Effect\":\"Allow\",\"Action\":[\"s3:GetObject\",\"s3:PutObject\",\"s3:ListBucket\"],
    \"Resource\":[\"arn:aws:s3:::$BUCKET\",\"arn:aws:s3:::$BUCKET/*\"]},
   {\"Effect\":\"Allow\",\"Action\":[\"cloudwatch:PutMetricData\"],\"Resource\":\"*\"}]}"
echo "IAM role ready"

# 3. Security group: the API port, from this machine only.
MYIP=$(curl -s https://checkip.amazonaws.com | tr -d '\n')
VPC=$($AWS ec2 describe-vpcs --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId' --output text)
SG=$($AWS ec2 describe-security-groups --filters Name=group-name,Values=road-features-sg Name=vpc-id,Values=$VPC \
     --query 'SecurityGroups[0].GroupId' --output text)
if [ "$SG" = None ]; then
  SG=$($AWS ec2 create-security-group --group-name road-features-sg --description "road-features API" \
       --vpc-id $VPC --query GroupId --output text)
fi
$AWS ec2 authorize-security-group-ingress --group-id $SG --protocol tcp --port 8080 --cidr "$MYIP/32" 2>/dev/null || true
save SG "$SG"
echo "security group $SG (port 8080 from $MYIP)"

# 4. GPU instance.
case "$INSTANCE_TYPE" in
  g*|p*) GPU_FLAG="--gpus all"; HALF=1; DOCKERFILE=Dockerfile; DISK=60
         AMI_PARAM=/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id
         SETUP="" ;;
  *)     GPU_FLAG=""; HALF=0; DOCKERFILE=Dockerfile.cpu; DISK=30   # CPU instance: plain Ubuntu, Docker and the AWS CLI installed at boot
         AMI_PARAM=/aws/service/canonical/ubuntu/server/22.04/stable/current/amd64/hvm/ebs-gp2/ami-id
         SETUP="apt-get update && apt-get install -y docker.io unzip curl && curl -s https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip -o /tmp/a.zip && unzip -q /tmp/a.zip -d /tmp && /tmp/aws/install" ;;
esac
AMI=$($AWS ssm get-parameter --name $AMI_PARAM --query Parameter.Value --output text)
cat > deploy/aws/userdata.sh <<EOF
#!/bin/bash
set -ex
$SETUP
mkdir -p /srv/build && cd /srv/build
aws s3 cp s3://$BUCKET/code/deploy.tgz . && tar -xzf deploy.tgz
docker build -f $DOCKERFILE -t road-features:latest . > /var/log/road-features-build.log 2>&1
docker run -d --name api --restart unless-stopped $GPU_FLAG -p 8080:8080 -e HALF=$HALF \
  -e MODEL_URI=s3://$BUCKET/models/joint_v1.pt -e AWS_DEFAULT_REGION=$REGION road-features:latest
EOF
sleep 10  # a new instance profile takes a few seconds to become usable
INSTANCE=$($AWS ec2 run-instances --image-id "$AMI" --instance-type "$INSTANCE_TYPE" \
  --iam-instance-profile Name=$ROLE --security-group-ids "$SG" \
  --block-device-mappings "DeviceName=/dev/sda1,Ebs={VolumeSize=$DISK,VolumeType=gp3,DeleteOnTermination=true}" \
  --user-data file://deploy/aws/userdata.sh \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=road-features},{Key=project,Value=road-features}]' \
  --query 'Instances[0].InstanceId' --output text)
save INSTANCE "$INSTANCE"
$AWS ec2 wait instance-running --instance-ids "$INSTANCE"
IP=$($AWS ec2 describe-instances --instance-ids "$INSTANCE" --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
save IP "$IP"
echo "instance $INSTANCE running at $IP; the image builds on first boot (~10 min), then http://$IP:8080/health"

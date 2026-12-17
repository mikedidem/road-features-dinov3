#!/usr/bin/env bash
# Stop paying: terminate the instance. Add --all to also delete the bucket, security group and IAM role.
#   bash deploy/aws/down.sh [--all]
set -uo pipefail
export MSYS_NO_PATHCONV=1
AWS=${AWS:-aws}
source deploy/aws/state.env
if [ -n "${INSTANCE:-}" ]; then
  $AWS ec2 terminate-instances --instance-ids "$INSTANCE" >/dev/null && echo "terminating $INSTANCE"
  $AWS ec2 wait instance-terminated --instance-ids "$INSTANCE"
fi
if [ "${1:-}" = --all ]; then
  $AWS s3 rb "s3://$BUCKET" --force
  $AWS ec2 delete-security-group --group-id "$SG"
  ROLE=road-features-ec2
  $AWS iam remove-role-from-instance-profile --instance-profile-name $ROLE --role-name $ROLE
  $AWS iam delete-instance-profile --instance-profile-name $ROLE
  $AWS iam delete-role-policy --role-name $ROLE --policy-name s3-and-metrics
  $AWS iam detach-role-policy --role-name $ROLE --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
  $AWS iam delete-role --role-name $ROLE
  echo "all resources deleted"
fi

#!/usr/bin/env bash
# Public HTTPS address for the demo: CloudFront in front of the EC2 API (port 8080, HTTP to the origin).
#   bash deploy/aws/cloudfront.sh
# - No caching (every request reaches the model); all methods; query strings and headers forwarded.
# - The security group then accepts port 8080 only from CloudFront's origin-facing IP ranges
#   (AWS-managed prefix list) and from this machine's IP.
# Update the origin after replacing the instance: rerun this script (it updates the existing distribution).
set -euo pipefail
export MSYS_NO_PATHCONV=1 PYTHONUTF8=1
AWS=${AWS:-aws}
STATE=deploy/aws/state.env
source "$STATE"
save() { grep -v "^$1=" "$STATE" > "$STATE.tmp" || true; echo "$1=$2" >> "$STATE.tmp"; mv "$STATE.tmp" "$STATE"; }

ORIGIN=$($AWS ec2 describe-instances --instance-ids "$INSTANCE" --query 'Reservations[0].Instances[0].PublicDnsName' --output text)
CACHING_DISABLED=4135ea2d-6df8-44a3-9df3-4b5a84be39ad          # managed cache policy
ALL_VIEWER_EXCEPT_HOST=b689b0a8-53d0-40ab-baf2-68738e2966ac    # managed origin request policy
cat > deploy/aws/cf_origin.json <<EOF
{"Quantity":1,"Items":[{"Id":"road-features-ec2","DomainName":"$ORIGIN","OriginPath":"",
 "CustomHeaders":{"Quantity":0},
 "CustomOriginConfig":{"HTTPPort":8080,"HTTPSPort":443,"OriginProtocolPolicy":"http-only",
   "OriginSslProtocols":{"Quantity":1,"Items":["TLSv1.2"]},"OriginReadTimeout":60,"OriginKeepaliveTimeout":5},
 "ConnectionAttempts":3,"ConnectionTimeout":10}]}
EOF

if [ -z "${DISTRIBUTION:-}" ]; then
  cat > deploy/aws/cf_config.json <<EOF
{"CallerReference":"road-features-$(date +%s)","Comment":"road-features demo API","Enabled":true,
 "Origins":$(cat deploy/aws/cf_origin.json),
 "DefaultCacheBehavior":{"TargetOriginId":"road-features-ec2","ViewerProtocolPolicy":"redirect-to-https",
   "AllowedMethods":{"Quantity":7,"Items":["GET","HEAD","OPTIONS","PUT","POST","PATCH","DELETE"],
     "CachedMethods":{"Quantity":2,"Items":["GET","HEAD"]}},
   "CachePolicyId":"$CACHING_DISABLED","OriginRequestPolicyId":"$ALL_VIEWER_EXCEPT_HOST","Compress":true},
 "PriceClass":"PriceClass_100","HttpVersion":"http2"}
EOF
  OUT=$($AWS cloudfront create-distribution --distribution-config file://deploy/aws/cf_config.json \
        --query 'Distribution.[Id,DomainName]' --output text)
  save DISTRIBUTION "$(echo "$OUT" | cut -f1)"; save CF_DOMAIN "$(echo "$OUT" | cut -f2)"
else
  $AWS cloudfront get-distribution-config --id "$DISTRIBUTION" > deploy/aws/cf_current.json
  ETAG=$(python -c "import json;print(json.load(open('deploy/aws/cf_current.json'))['ETag'])")
  python - <<PY
import json
d=json.load(open('deploy/aws/cf_current.json'))['DistributionConfig']
d['Origins']=json.load(open('deploy/aws/cf_origin.json'))
json.dump(d,open('deploy/aws/cf_config.json','w'))
PY
  $AWS cloudfront update-distribution --id "$DISTRIBUTION" --if-match "$ETAG" \
    --distribution-config file://deploy/aws/cf_config.json >/dev/null
fi
source "$STATE"

# Firewall: CloudFront origin-facing ranges + this machine only.
PL=$($AWS ec2 describe-managed-prefix-lists --filters Name=prefix-list-name,Values=com.amazonaws.global.cloudfront.origin-facing \
     --query 'PrefixLists[0].PrefixListId' --output text)
$AWS ec2 authorize-security-group-ingress --group-id "$SG" \
  --ip-permissions "IpProtocol=tcp,FromPort=8080,ToPort=8080,PrefixListIds=[{PrefixListId=$PL,Description=CloudFront}]" \
  >/dev/null 2>&1 || true
echo "distribution $DISTRIBUTION: https://$CF_DOMAIN/  (takes ~5-10 min to deploy worldwide)"

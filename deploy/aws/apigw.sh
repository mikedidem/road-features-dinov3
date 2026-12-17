#!/usr/bin/env bash
# Public HTTPS address via API Gateway (HTTP API) in front of the EC2 API on port 8080.
#   bash deploy/aws/apigw.sh
# API Gateway adds a secret header (x-origin-secret) to every request it forwards; the server rejects
# requests without it, so the raw instance address is useless on its own. Limits: 10 MB payload, 30 s timeout.
set -euo pipefail
export MSYS_NO_PATHCONV=1 PYTHONUTF8=1
AWS=${AWS:-aws}
STATE=deploy/aws/state.env
source "$STATE"
save() { grep -v "^$1=" "$STATE" > "$STATE.tmp" || true; echo "$1=$2" >> "$STATE.tmp"; mv "$STATE.tmp" "$STATE"; }
SECRET=$(cat "$USERPROFILE/Documents/road_features_origin_secret.txt")
ORIGIN=$($AWS ec2 describe-instances --instance-ids "$INSTANCE" --query 'Reservations[0].Instances[0].PublicDnsName' --output text)

if [ -z "${API_ID:-}" ]; then
  API_ID=$($AWS apigatewayv2 create-api --name road-features --protocol-type HTTP --query ApiId --output text)
  save API_ID "$API_ID"
  $AWS apigatewayv2 create-stage --api-id "$API_ID" --stage-name '$default' --auto-deploy \
    --default-route-settings ThrottlingBurstLimit=10,ThrottlingRateLimit=5 >/dev/null
fi
# (Re)create the two integrations and routes: / and everything below it.
for R in $($AWS apigatewayv2 get-routes --api-id "$API_ID" --query 'Items[].RouteId' --output text); do
  $AWS apigatewayv2 delete-route --api-id "$API_ID" --route-id "$R"; done
for I in $($AWS apigatewayv2 get-integrations --api-id "$API_ID" --query 'Items[].IntegrationId' --output text); do
  $AWS apigatewayv2 delete-integration --api-id "$API_ID" --integration-id "$I"; done
mk() {  # $1 = backend URL
  $AWS apigatewayv2 create-integration --api-id "$API_ID" --integration-type HTTP_PROXY --integration-method ANY \
    --integration-uri "$1" --payload-format-version 1.0 --timeout-in-millis 30000 \
    --request-parameters "{\"overwrite:header.x-origin-secret\":\"$SECRET\"}" --query IntegrationId --output text; }
ROOT=$(mk "http://$ORIGIN:8080/")
PROXY=$(mk "http://$ORIGIN:8080/{proxy}")
$AWS apigatewayv2 create-route --api-id "$API_ID" --route-key 'GET /' --target "integrations/$ROOT" >/dev/null
$AWS apigatewayv2 create-route --api-id "$API_ID" --route-key 'ANY /{proxy+}' --target "integrations/$PROXY" >/dev/null

# The instance port is now open to the internet, but only gateway requests carry the secret.
$AWS ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port 8080 --cidr 0.0.0.0/0 >/dev/null 2>&1 || true
URL=$($AWS apigatewayv2 get-api --api-id "$API_ID" --query ApiEndpoint --output text)
save PUBLIC_URL "$URL"
echo "public address: $URL/"

#!/usr/bin/env bash
# CloudWatch dashboard + drift alarm for the road-feature jobs (namespace RoadFeatures).
#   THRESHOLD=0.86 bash deploy/aws/monitoring.sh
# The batch job (app/batch_video.py --cloudwatch RoadFeatures) publishes per video:
#   FramesPerSecond, ModelLatencyP50/P95, RealTimeFactor, FramesProcessed   (performance)
#   MeanConfidence, LowConfidenceFrameShare                                  (label-free drift signals)
# Alarm "road-features-confidence-drift": MeanConfidence below THRESHOLD (set from validation data:
# the 5th percentile of per-image confidence on in-distribution images). In production its action
# would be an SNS topic -> Lambda that (1) queues the low-confidence frames for labelling and
# (2) starts a fine-tuning pipeline; the new model is promoted only if it beats the current one on a
# fixed test set.
set -euo pipefail
export MSYS_NO_PATHCONV=1
AWS=${AWS:-aws}
source deploy/aws/state.env
THRESHOLD=${THRESHOLD:-0.85}

$AWS cloudwatch put-metric-alarm --alarm-name road-features-confidence-drift \
  --alarm-description "Mean model confidence on incoming dashcam video fell below the validation reference: possible domain shift (new city, camera, weather, night). Action in production: queue frames for labelling, trigger fine-tuning." \
  --namespace RoadFeatures --metric-name MeanConfidence --statistic Average --period 300 \
  --evaluation-periods 1 --threshold "$THRESHOLD" --comparison-operator LessThanThreshold \
  --treat-missing-data notBreaching
echo "alarm road-features-confidence-drift: MeanConfidence < $THRESHOLD"

cat > deploy/aws/dashboard.json <<EOF
{"widgets":[
 {"type":"metric","x":0,"y":0,"width":8,"height":6,"properties":{"title":"Throughput (frames/s)","region":"$REGION","stat":"Average","period":300,
   "metrics":[[{"expression":"SEARCH('{RoadFeatures,Device,Source} MetricName=\"FramesPerSecond\"', 'Average', 300)","id":"e1"}]]}},
 {"type":"metric","x":8,"y":0,"width":8,"height":6,"properties":{"title":"Model latency p50 / p95 (ms)","region":"$REGION","stat":"Average","period":300,
   "metrics":[[{"expression":"SEARCH('{RoadFeatures,Device,Source} MetricName=\"ModelLatencyP50\" OR MetricName=\"ModelLatencyP95\"', 'Average', 300)","id":"e2"}]]}},
 {"type":"metric","x":16,"y":0,"width":8,"height":6,"properties":{"title":"Drift signal: mean confidence","region":"$REGION","stat":"Average","period":300,
   "metrics":[["RoadFeatures","MeanConfidence"]],
   "annotations":{"horizontal":[{"label":"alarm threshold","value":$THRESHOLD}]},"yAxis":{"left":{"min":0.5,"max":1}}}},
 {"type":"alarm","x":0,"y":6,"width":8,"height":3,"properties":{"title":"Retraining trigger","alarms":["arn:aws:cloudwatch:$REGION:$($AWS sts get-caller-identity --query Account --output text):alarm:road-features-confidence-drift"]}}
]}
EOF
$AWS cloudwatch put-dashboard --dashboard-name road-features --dashboard-body file://deploy/aws/dashboard.json >/dev/null
echo "dashboard: https://$REGION.console.aws.amazon.com/cloudwatch/home?region=$REGION#dashboards/dashboard/road-features"

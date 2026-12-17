"""Batch job: a dashcam video in, per-frame road features out (the offline path).

    python -m app.batch_video --input s3://bucket/videos/drive.mov --output s3://bucket/results/drive/ \
        --fps 5 --batch 4 [--crop-top 0.57] [--overlay]

Input and output may be local paths or s3:// URIs. Writes:
  frames.jsonl   one line per processed frame: time, class shares, confidence signals, timing
  summary.json   throughput, latency percentiles, real-time factor, cost per video hour, drift summary
  overlay.mp4    (with --overlay) the processed frames with the classes drawn on them
"""
import argparse
import json
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from app.overlay import overlay
from app.segmenter import Segmenter, fetch


def frames(path, fps, crop_top, max_width, q):
    """Decode in a thread: puts (time_s, RGB array) at ``fps`` frames per second, then None."""
    cap = cv2.VideoCapture(path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step, next_t, k = 1.0 / fps, 0.0, 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        t = k / src_fps
        k += 1
        if t + 1e-6 < next_t:
            continue
        next_t += step
        if crop_top < 1:
            bgr = bgr[: int(bgr.shape[0] * crop_top)]
        if bgr.shape[1] > max_width:
            bgr = cv2.resize(bgr, (max_width, round(bgr.shape[0] * max_width / bgr.shape[1]) // 2 * 2),
                             interpolation=cv2.INTER_AREA)
        q.put((t, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    cap.release()
    q.put(None)


def upload_dir(local: Path, uri: str):
    if not uri.startswith('s3://'):
        shutil.copytree(local, uri, dirs_exist_ok=True)
        return
    import boto3
    bucket, prefix = uri[5:].split('/', 1)
    s3 = boto3.client('s3')
    for f in local.iterdir():
        s3.upload_file(str(f), bucket, prefix.rstrip('/') + '/' + f.name)


def publish(namespace, source, summary, conf):
    """Job metrics to CloudWatch: performance (latency, throughput) and label-free drift signals.
    An alarm on MeanConfidence is the retraining trigger (see aws/monitoring.sh)."""
    import boto3
    dims = [{'Name': 'Source', 'Value': source}, {'Name': 'Device', 'Value': summary['gpu'] or 'cpu'}]
    data = [('FramesPerSecond', summary['throughput_frames_per_s'], 'Count/Second'),
            ('ModelLatencyP50', summary['per_frame_ms']['model_p50'], 'Milliseconds'),
            ('ModelLatencyP95', summary['per_frame_ms']['model_p95'], 'Milliseconds'),
            ('RealTimeFactor', summary['real_time_factor'], 'None'),
            ('MeanConfidence', summary['drift_summary']['mean_confidence'], 'None'),
            ('LowConfidenceFrameShare', float((conf < 0.85).mean()), 'None'),
            ('FramesProcessed', summary['frames'], 'Count')]
    metrics = [{'MetricName': m, 'Dimensions': dims, 'Value': float(v), 'Unit': u} for m, v, u in data]
    # The alarm watches the metric without the Device dimension too, so publish an aggregate copy.
    metrics += [{'MetricName': m, 'Value': float(v), 'Unit': u} for m, v, u in data if m in ('MeanConfidence', 'LowConfidenceFrameShare')]
    boto3.client('cloudwatch').put_metric_data(Namespace=namespace, MetricData=metrics)
    print(f'published {len(metrics)} metrics to CloudWatch namespace {namespace}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--model', default=os.environ.get('MODEL_URI', '/models/model.pt'))
    ap.add_argument('--fps', type=float, default=5.0)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--crop-top', type=float, default=1.0, help='keep this top fraction (drops a dashboard)')
    ap.add_argument('--max-width', type=int, default=1440)
    ap.add_argument('--half', action='store_true')
    ap.add_argument('--overlay', action='store_true')
    ap.add_argument('--cloudwatch', default='', help='CloudWatch namespace to publish job metrics to (e.g. RoadFeatures)')
    ap.add_argument('--price-per-hour', type=float, default=float(os.environ.get('PRICE_PER_HOUR', 'nan')),
                    help='instance price in USD/h, for the cost estimate')
    args = ap.parse_args()

    t_start = time.perf_counter()
    segmenter = Segmenter(args.model, half=args.half)
    t_loaded = time.perf_counter()
    video = fetch(args.input)
    work = Path(tempfile.mkdtemp())
    q = queue.Queue(maxsize=4 * args.batch)
    threading.Thread(target=frames, args=(video, args.fps, args.crop_top, args.max_width, q), daemon=True).start()

    writer = None
    per_frame, batch_ms, done = [], [], False
    log = open(work / 'frames.jsonl', 'w')
    t_first = time.perf_counter()
    while not done:
        items = []
        while len(items) < args.batch:
            item = q.get()
            if item is None:
                done = True
                break
            items.append(item)
        if not items:
            break
        tb = time.perf_counter()
        preds = segmenter.predict([torch.from_numpy(rgb).permute(2, 0, 1) for _, rgb in items])
        batch_ms.append((time.perf_counter() - tb) * 1e3)
        for (t, rgb), p in zip(items, preds):
            row = {'t': round(t, 3), 'shares': p.shares, 'mean_confidence': p.mean_confidence,
                   'low_confidence_share': p.low_confidence_share,
                   'foreground_confidence': None if np.isnan(p.foreground_confidence) else p.foreground_confidence,
                   'timing_ms': p.timing_ms}
            log.write(json.dumps(row) + '\n')
            per_frame.append(row)
            if args.overlay:
                if writer is None:
                    h, w = rgb.shape[:2]
                    writer = subprocess.Popen(
                        ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}',
                         '-r', str(args.fps), '-i', '-', '-c:v', 'libx264', '-crf', '20', '-pix_fmt', 'yuv420p',
                         '-movflags', '+faststart', str(work / 'overlay.mp4')], stdin=subprocess.PIPE)
                writer.stdin.write(overlay(rgb, p.classes).tobytes())
    log.close()
    if writer:
        writer.stdin.close()
        writer.wait()
    t_end = time.perf_counter()

    n = len(per_frame)
    duration = per_frame[-1]['t'] + 1 / args.fps if n else 0
    model_ms = np.array([r['timing_ms']['model'] for r in per_frame])
    wall = t_end - t_first
    conf = np.array([r['mean_confidence'] for r in per_frame])
    summary = {
        'input': args.input, 'model': args.model, 'device': segmenter.device,
        'gpu': torch.cuda.get_device_name(0) if segmenter.device == 'cuda' else None,
        'half_precision': segmenter.half, 'batch': args.batch, 'fps_sampled': args.fps,
        'frame_size_wh': [int(rgb.shape[1]), int(rgb.shape[0])] if n else None,
        'frames': n, 'video_seconds': round(duration, 2),
        'model_load_s': round(t_loaded - t_start, 2), 'processing_wall_s': round(wall, 2),
        'throughput_frames_per_s': round(n / wall, 2) if wall else None,
        'per_frame_ms': {'wall_mean': round(wall / n * 1e3, 1) if n else None,
                         'model_p50': round(float(np.percentile(model_ms, 50)), 1) if n else None,
                         'model_p95': round(float(np.percentile(model_ms, 95)), 1) if n else None},
        'batch_ms_p50': round(float(np.percentile(batch_ms, 50)), 1) if batch_ms else None,
        'real_time_factor': round(duration / wall, 2) if wall else None,
        'drift_summary': {'mean_confidence': round(float(conf.mean()), 4) if n else None,
                          'low_confidence_frames(<0.85)': int((conf < 0.85).sum()),
                          'mean_class_shares': {k: round(float(np.mean([r['shares'][k] for r in per_frame])), 5)
                                                for k in (per_frame[0]['shares'] if n else {})}},
    }
    if args.price_per_hour == args.price_per_hour and summary['real_time_factor']:
        summary['usd_per_video_hour'] = round(args.price_per_hour / summary['real_time_factor'], 3)
    (work / 'summary.json').write_text(json.dumps(summary, indent=1))
    if args.cloudwatch and n:
        publish(args.cloudwatch, Path(args.input).stem, summary, conf)
    upload_dir(work, args.output)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()

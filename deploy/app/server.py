"""Real-time API: one image in, road features out.

    MODEL_URI=s3://bucket/models/joint.pt uvicorn app.server:app --host 0.0.0.0 --port 8080

GET  /         web page: upload a photo, see the detections
GET  /health   model and device
POST /predict  multipart image -> class shares, confidence, timing; ?overlay=true adds a PNG (base64)
GET  /metrics  request count, latency percentiles, throughput, rolling drift signals
"""
import base64
import io
import os
import time
from collections import deque

import numpy as np
import threading

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from PIL import Image

from app.overlay import overlay
from app.segmenter import Segmenter

app = FastAPI(title='Road-feature segmentation')
ORIGIN_SECRET = os.environ.get('ORIGIN_SECRET', '')  # if set, only requests through API Gateway (which adds it) are served


@app.middleware('http')
async def only_through_gateway(request, call_next):
    if ORIGIN_SECRET and request.headers.get('x-origin-secret', '') != ORIGIN_SECRET:
        from fastapi.responses import PlainTextResponse
        return PlainTextResponse('use the public https address', status_code=403)
    return await call_next(request)
segmenter = Segmenter(os.environ.get('MODEL_URI', '/models/model.pt'), half=os.environ.get('HALF', '0') == '1')
WINDOW = 500
latencies, served_at, confidences, low_conf, fg_conf = (deque(maxlen=WINDOW) for _ in range(5))
started = time.time()
total = 0
# Public demo protection: one model call at a time (others get 503 after a short wait), a per-client
# rate limit, and an upload size cap. Behind CloudFront the client IP is in X-Forwarded-For.
RATE_PER_MIN = int(os.environ.get('RATE_PER_MIN', '40'))
MAX_UPLOAD_MB = 12
busy = threading.Semaphore(1)
recent = {}


def client_ip(request: Request) -> str:
    forwarded = request.headers.get('x-forwarded-for', '')
    return forwarded.split(',')[0].strip() or (request.client.host if request.client else '?')


DEMO_CODE = os.environ.get('DEMO_CODE', '')  # if set, /predict requires header X-Demo-Code


def check_code(request: Request):
    if DEMO_CODE and request.headers.get('x-demo-code', '') != DEMO_CODE:
        raise HTTPException(401, 'access code required')


def check_rate(ip: str):
    now = time.time()
    hits = [t for t in recent.get(ip, []) if now - t < 60]
    if len(hits) >= RATE_PER_MIN:
        raise HTTPException(429, f'rate limit: {RATE_PER_MIN} requests per minute')
    hits.append(now)
    recent[ip] = hits
    if len(recent) > 5000:
        recent.clear()


PAGE = open(os.path.join(os.path.dirname(__file__), 'page.html'), encoding='utf-8').read()


@app.get('/', response_class=HTMLResponse)
def page():
    """A small web page to try the model from a browser or phone."""
    return PAGE


@app.get('/map', response_class=HTMLResponse)
def map_page():
    """Interactive map: detections from the phone video placed on the map and compared with OpenStreetMap."""
    return open(os.path.join(os.path.dirname(__file__), 'static', 'map.html'), encoding='utf-8').read()


@app.get('/map_data.json')
def map_data():
    return FileResponse(os.path.join(os.path.dirname(__file__), 'static', 'map_data.json'), media_type='application/json')


@app.get('/map.png')
def map_png():
    return FileResponse(os.path.join(os.path.dirname(__file__), 'static', 'map_osm.png'), media_type='image/png')


@app.get('/demo.mp4')
def demo_video():
    """30 s of the author's own Chicago Loop drive, for the live demo."""
    return FileResponse(os.path.join(os.path.dirname(__file__), 'static', 'demo.mp4'), media_type='video/mp4')


@app.get('/health')
def health():
    import torch
    return {'status': 'ok', 'model': os.path.basename(segmenter.model_uri), 'device': segmenter.device,
            'gpu': torch.cuda.get_device_name(0) if segmenter.device == 'cuda' else None, 'half': segmenter.half,
            'fast_fusion': segmenter.fast}


@app.post('/predict')
def predict(request: Request, file: UploadFile = File(...), overlay_png: bool = False, max_side: int = 1920):
    global total
    check_code(request)
    check_rate(client_ip(request))
    data = file.file.read(MAX_UPLOAD_MB * 2**20 + 1)
    if len(data) > MAX_UPLOAD_MB * 2**20:
        raise HTTPException(413, f'image larger than {MAX_UPLOAD_MB} MB')
    if not busy.acquire(timeout=20):
        raise HTTPException(503, 'busy: another image is being processed, try again')
    try:
        return run_prediction(data, overlay_png, max_side)
    finally:
        busy.release()


def run_prediction(data: bytes, overlay_png: bool, max_side: int):
    global total
    t0 = time.perf_counter()
    try:
        image = Image.open(io.BytesIO(data)).convert('RGB')
    except Exception as error:
        raise HTTPException(400, f'not an image: {error}')
    if max(image.size) > max_side:
        image.thumbnail((max_side, max_side))
    p = segmenter.predict([image])[0]
    body = {'width': image.width, 'height': image.height, 'shares': p.shares,
            'mean_confidence': p.mean_confidence, 'low_confidence_share': p.low_confidence_share,
            'foreground_confidence': None if np.isnan(p.foreground_confidence) else p.foreground_confidence,
            'timing_ms': p.timing_ms}
    if overlay_png:
        buffer = io.BytesIO()
        Image.fromarray(overlay(np.asarray(image), p.classes)).save(buffer, format='JPEG', quality=88)
        body['overlay_jpeg_base64'] = base64.b64encode(buffer.getvalue()).decode()
    body['timing_ms']['server_total'] = round((time.perf_counter() - t0) * 1e3, 2)
    latencies.append(body['timing_ms']['server_total'])
    served_at.append(time.time())
    confidences.append(p.mean_confidence)
    low_conf.append(p.low_confidence_share)
    if not np.isnan(p.foreground_confidence):  # frames with no pole, sign or light have none
        fg_conf.append(p.foreground_confidence)
    total += 1
    return body


@app.get('/metrics')
def metrics():
    def mean(values):
        return round(float(np.mean(values)), 4) if values else None

    def pct(values, q):
        return round(float(np.percentile(values, q)), 1) if values else None

    span = served_at[-1] - served_at[0] if len(served_at) > 1 else 0.0
    # Every value is a finite number or null, so the response is valid strict JSON,
    # including before the first prediction.
    return {'requests_total': total, 'uptime_s': round(time.time() - started),
            'window': len(latencies),
            'latency_ms': {'p50': pct(latencies, 50), 'p95': pct(latencies, 95),
                           'max': round(float(max(latencies)), 1) if latencies else None},
            'throughput_rps_window': round((len(served_at) - 1) / span, 2) if span > 0 else None,
            'drift_signals_window': {'mean_confidence': mean(confidences),
                                     'low_confidence_share': mean(low_conf),
                                     'foreground_confidence': mean(fg_conf),
                                     'foreground_frames': len(fg_conf)}}

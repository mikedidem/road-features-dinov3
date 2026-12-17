"""Benchmark the API from the client side: latency one request at a time, then throughput with concurrency.

    python deploy/bench_client.py --url http://HOST:8080 --images DIR --n 30 --concurrency 4 --label "T4 GPU"

Client latency includes the network and the upload of a JPEG. Results are appended to
deploy/bench_results.jsonl.
"""
import argparse
import concurrent.futures as cf
import json
import time
from pathlib import Path

import numpy as np
import requests


def call(url, path):
    t = time.perf_counter()
    with open(path, 'rb') as f:
        r = requests.post(f'{url}/predict', files={'file': (path.name, f, 'image/jpeg')}, timeout=300)
    r.raise_for_status()
    return (time.perf_counter() - t) * 1e3, r.json()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', required=True)
    ap.add_argument('--images', required=True)
    ap.add_argument('--n', type=int, default=30)
    ap.add_argument('--concurrency', type=int, default=4)
    ap.add_argument('--label', default='')
    args = ap.parse_args()
    url = args.url.rstrip('/')
    images = sorted(Path(args.images).glob('*.jpg'))
    images = images[:: max(1, len(images) // args.n)][: args.n]
    health = requests.get(f'{url}/health', timeout=30).json()
    for p in images[:2]:  # warm-up
        call(url, p)

    seq = [call(url, p) for p in images]
    client = np.array([c for c, _ in seq])
    server = np.array([b['timing_ms']['server_total'] for _, b in seq])
    model = np.array([b['timing_ms']['model'] for _, b in seq])

    t = time.perf_counter()
    with cf.ThreadPoolExecutor(args.concurrency) as pool:
        list(pool.map(lambda p: call(url, p), images))
    wall = time.perf_counter() - t

    w, h = seq[0][1]['width'], seq[0][1]['height']
    result = {'label': args.label, 'url': url, 'device': health.get('device'), 'gpu': health.get('gpu'),
              'half': health.get('half'), 'image': f'{w}x{h}', 'n': len(images),
              'client_ms': {'p50': round(float(np.percentile(client, 50)), 1), 'p95': round(float(np.percentile(client, 95)), 1)},
              'server_ms_p50': round(float(np.percentile(server, 50)), 1),
              'model_ms_p50': round(float(np.percentile(model, 50)), 1),
              'network_and_upload_ms_p50': round(float(np.percentile(client - server, 50)), 1),
              'throughput_images_per_s': {'sequential': round(len(images) / (client.sum() / 1e3), 2),
                                          f'concurrency_{args.concurrency}': round(len(images) / wall, 2)}}
    print(json.dumps(result, indent=1))
    with open(Path(__file__).parent / 'bench_results.jsonl', 'a') as f:
        f.write(json.dumps(result) + '\n')


if __name__ == '__main__':
    main()

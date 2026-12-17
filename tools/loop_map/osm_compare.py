"""Compare detected map objects with OpenStreetMap; draw them on OSM tiles and as an interactive web map.

    python osm_compare.py <loop dir>

Reads objects.geojson (map_final.py) and osm.json. Writes compare.json, map_osm.png (OSM raster tiles,
cached in tiles/) and map_interactive.html (Leaflet; tiles load in the browser).
Categories: agree (detected and in OSM), osm_only (in OSM along the drive, not detected),
detected_only (detected, nothing comparable in OSM: candidate map update for review).
"""
import io
import json
import math
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

LAT0, LON0 = 41.87678, -87.62874
M_LAT, M_LON = 111_132.0, 111_320.0 * math.cos(math.radians(LAT0))
CORRIDOR = 20.0  # m from the reconstructed path
# detected class -> (OSM tag test, label, match tolerance m)
REFERENCE = {
    'traffic light': (lambda t: t.get('highway') == 'traffic_signals' or t.get('crossing') == 'traffic_signals',
                      'traffic signals / signal-controlled crossing', 15.0),
    'traffic sign': (lambda t: t.get('highway') in ('stop', 'give_way', 'bus_stop') or 'traffic_sign' in t,
                     'stop sign / bus-stop sign', 12.0),
    'pole': (lambda t: t.get('highway') == 'street_lamp' or t.get('man_made') in ('street_lamp', 'utility_pole')
             or t.get('power') == 'pole', 'street lamp / utility pole', 8.0),
}
COLOURS = {'agree': '#00b894', 'osm_only': '#ec4647', 'detected_only': '#257de0', 'not_in_view': '#9c9c9c'}
VIEW_RANGE, VIEW_HALF_ANGLE = 50.0, 25.0  # m, degrees (portrait phone crop: horizontal FOV ~35 deg, plus heading noise)
MARKERS = {'traffic light': '^', 'traffic sign': 's', 'pole': 'o'}
UA = 'road-features-mapping/0.1 (personal research prototype)'


def xy(lat, lon):
    return np.array([(lon - LON0) * M_LON, (lat - LAT0) * M_LAT])


def compare(root):
    g = json.loads((root / 'objects.geojson').read_text())
    det = [f for f in g['features'] if f['geometry']['type'] == 'Point']
    paths = [np.array(f['geometry']['coordinates']) for f in g['features'] if f['geometry']['type'] == 'LineString']
    corridor = cKDTree(np.concatenate([np.array([xy(la, lo) for lo, la in p]) for p in paths]))
    osm = [e for e in json.loads((root / 'osm.json').read_text())['elements'] if e['type'] == 'node' and e.get('tags')]
    cams = []
    for p in paths:
        P = np.array([xy(la, lo) for lo, la in p])
        H = np.gradient(P, axis=0)
        cams += [(P[k], H[k] / (np.linalg.norm(H[k]) + 1e-9)) for k in range(len(P))]

    def in_view(x):
        for c, h in cams:
            v = x - c
            d = np.linalg.norm(v)
            if 3 < d < VIEW_RANGE and np.degrees(np.arccos(np.clip(v @ h / d, -1, 1))) < VIEW_HALF_ANGLE:
                return True
        return False
    rows = []
    for cls, (test, label, tol) in REFERENCE.items():
        ref = [e for e in osm if test(e['tags']) and corridor.query(xy(e['lat'], e['lon']))[0] < CORRIDOR]
        D = [f for f in det if f['properties']['class'] == cls]
        R = np.array([xy(e['lat'], e['lon']) for e in ref]).reshape(-1, 2)
        Dx = np.array([xy(f['geometry']['coordinates'][1], f['geometry']['coordinates'][0]) for f in D]).reshape(-1, 2)
        used = set()
        if len(R) and len(Dx):  # greedy one-to-one matching, closest pairs first
            dist = np.linalg.norm(R[:, None] - Dx[None], axis=2)
            for i, j in sorted(np.ndindex(dist.shape), key=lambda ij: dist[ij]):
                if dist[i, j] > tol:
                    break
                if i in {u[0] for u in used} or j in {u[1] for u in used}:
                    continue
                used.add((i, j))
        for i, e in enumerate(ref):
            m = [j for a, j in used if a == i]
            tag = ', '.join(f'{k}={v}' for k, v in e['tags'].items() if k in ('highway', 'crossing', 'name'))
            status = 'agree' if m else ('osm_only' if in_view(R[i]) else 'not_in_view')
            rows.append({'class': cls, 'status': status, 'lat': e['lat'], 'lon': e['lon'], 'osm': tag,
                         'offset_m': round(float(np.linalg.norm(R[i] - Dx[m[0]])), 1) if m else None})
        for j, f in enumerate(D):
            if not any(b == j for _, b in used):
                lo, la = f['geometry']['coordinates']
                rows.append({'class': cls, 'status': 'detected_only', 'lat': la, 'lon': lo, 'osm': '',
                             'frames_seen': f['properties']['frames_seen']})
    return rows, paths, det


def tile_xy(lat, lon, z):
    n = 2 ** z
    x = (lon + 180) / 360 * n
    y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
    return x, y


def basemap(root, lat_min, lat_max, lon_min, lon_max, z=19):
    x0, y1 = tile_xy(lat_min, lon_min, z)
    x1, y0 = tile_xy(lat_max, lon_max, z)
    tiles = root / 'tiles'
    tiles.mkdir(exist_ok=True)
    X, Y = range(int(x0), int(x1) + 1), range(int(y0), int(y1) + 1)
    img = Image.new('RGB', (256 * len(X), 256 * len(Y)))
    for a, tx in enumerate(X):
        for b, ty in enumerate(Y):
            p = tiles / f'{z}_{tx}_{ty}.png'
            if not p.exists():
                req = urllib.request.Request(f'https://tile.openstreetmap.org/{z}/{tx}/{ty}.png', headers={'User-Agent': UA})
                p.write_bytes(urllib.request.urlopen(req, timeout=30).read())
            img.paste(Image.open(p).convert('RGB'), (a * 256, b * 256))
    to_px = lambda lat, lon: ((tile_xy(lat, lon, z)[0] - X[0]) * 256, (tile_xy(lat, lon, z)[1] - Y[0]) * 256)
    return img, to_px


def static_map(root, rows, paths, det):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    lats = [r['lat'] for r in rows] + [c[1] for p in paths for c in p]
    lons = [r['lon'] for r in rows] + [c[0] for p in paths for c in p]
    pad = 0.00025
    img, to_px = basemap(root, min(lats) - pad, max(lats) + pad, min(lons) - pad, max(lons) + pad)
    xa, ya = to_px(max(lats) + pad, min(lons) - pad)
    xb, yb = to_px(min(lats) - pad, max(lons) + pad)
    fig, ax = plt.subplots(figsize=(11, 11 * (yb - ya) / (xb - xa)))
    ax.imshow(img, alpha=0.75)
    for p in paths:
        px = np.array([to_px(la, lo) for lo, la in p])
        ax.plot(px[:, 0], px[:, 1], color='#191919', lw=2.2, zorder=3)
    for r in rows:
        x, y = to_px(r['lat'], r['lon'])
        hollow = r['status'] in ('osm_only', 'not_in_view')
        ax.scatter(x, y, s=120 if not hollow else 170, marker=MARKERS[r['class']], zorder=5,
                   facecolors='white' if hollow else COLOURS[r['status']], edgecolors=COLOURS[r['status']],
                   linewidths=2.2 if hollow else 1.2)
    ax.set_xlim(xa, xb)
    ax.set_ylim(yb, ya)
    ax.axis('off')
    n = {s: sum(r['status'] == s for r in rows) for s in COLOURS}
    handles = [Line2D([], [], color='#191919', lw=2.2, label='camera path (reconstructed)')]
    handles += [Line2D([], [], ls='', marker='o', ms=10, mfc=COLOURS['agree'], mec=COLOURS['agree'],
                       label=f'agree: detected and in OSM ({n["agree"]})'),
                Line2D([], [], ls='', marker='o', ms=10, mfc='white', mec=COLOURS['osm_only'], mew=2,
                       label=f'in OSM only: not detected ({n["osm_only"]})'),
                Line2D([], [], ls='', marker='o', ms=10, mfc=COLOURS['detected_only'], mec=COLOURS['detected_only'],
                       label=f'detected only: candidate map update ({n["detected_only"]})'),
                Line2D([], [], ls='', marker='o', ms=10, mfc='white', mec=COLOURS['not_in_view'], mew=2,
                       label=f'in OSM, never in camera view ({n["not_in_view"]})')]
    handles += [Line2D([], [], ls='', marker=m, ms=9, mfc='#888888', mec='#888888', label=c) for c, m in MARKERS.items()]
    ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.01, 1), frameon=False, fontsize=10)
    ax.set_title('Detections from a phone video vs OpenStreetMap, Chicago Loop', loc='left', fontsize=13)
    ax.text(1.0, -0.01, '© OpenStreetMap contributors', transform=ax.transAxes, ha='right', va='top', fontsize=8, color='#666666')
    fig.savefig(root / 'map_osm.png', dpi=160, bbox_inches='tight', facecolor='white')


def web_map(root, rows, paths):
    data = json.dumps({'rows': rows, 'paths': [[[c[1], c[0]] for c in p] for p in paths]})
    html = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>Loop detections vs OpenStreetMap</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>html,body,#map{height:100%;margin:0;font:14px system-ui,sans-serif}
.legend{background:#fff;padding:8px 10px;border-radius:6px;line-height:1.6}
.dot{display:inline-block;width:12px;height:12px;border-radius:50%;margin-right:6px;vertical-align:-1px}</style></head>
<body><div id="map"></div><script>
const D = DATA, C = COLOURS;
const map = L.map('map');
L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {maxZoom: 20, maxNativeZoom: 19,
  attribution: '&copy; OpenStreetMap contributors'}).addTo(map);
const lines = D.paths.map(p => L.polyline(p, {color: '#191919', weight: 4}).addTo(map));
const label = {agree: 'agree: detected and in OSM', osm_only: 'in OSM only: in view, not detected', detected_only: 'detected only: candidate update', not_in_view: 'in OSM, never in camera view'};
D.rows.forEach(r => {
  const m = L.circleMarker([r.lat, r.lon], {radius: r.class === 'pole' ? 6 : 8, color: C[r.status],
    fillColor: (r.status === 'osm_only' || r.status === 'not_in_view') ? '#fff' : C[r.status], fillOpacity: 1, weight: (r.status === 'osm_only' || r.status === 'not_in_view') ? 3 : 1.5}).addTo(map);
  m.bindPopup(`<b>${r.class}</b><br>${label[r.status]}` + (r.osm ? `<br>OSM: ${r.osm}` : '') +
              (r.offset_m != null ? `<br>offset ${r.offset_m} m` : '') + (r.frames_seen ? `<br>seen in ${r.frames_seen} frames` : ''));
});
map.fitBounds(L.featureGroup(lines).getBounds().pad(0.35));
const lg = L.control({position: 'topright'});
lg.onAdd = () => { const d = L.DomUtil.create('div', 'legend');
  d.innerHTML = Object.keys(C).map(k => `<span class="dot" style="background:${C[k]}"></span>${label[k]} (${D.rows.filter(r => r.status === k).length})`).join('<br>')
    + '<br><small>marker size: pole small, sign / light large; click a marker for details</small>'; return d; };
lg.addTo(map);
</script></body></html>"""
    (root / 'map_interactive.html').write_text(html.replace('DATA', data).replace('COLOURS', json.dumps(COLOURS)), encoding='utf-8')


def main():
    root = Path(sys.argv[1])
    rows, paths, det = compare(root)
    (root / 'compare.json').write_text(json.dumps(rows, indent=1))
    for cls in REFERENCE:
        r = [x for x in rows if x['class'] == cls]
        print(f'{cls:14s} agree {sum(x["status"] == "agree" for x in r)}, OSM only (in view) {sum(x["status"] == "osm_only" for x in r)}, '
              f'OSM never in view {sum(x["status"] == "not_in_view" for x in r)}, '
              f'detected only {sum(x["status"] == "detected_only" for x in r)}; offsets of matches: '
              f'{[x["offset_m"] for x in r if x["status"] == "agree"]}')
    static_map(root, rows, paths, det)
    web_map(root, rows, paths)


if __name__ == '__main__':
    main()

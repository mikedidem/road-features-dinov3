"""Cluster lifted points (lift_save.py) into map objects, compare with OSM, write map + GeoJSON + report.

    python map_final.py <loop dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from map_georef import NAMES, draw, load_osm, to_latlon  # noqa: E402

POLE, SIGN, LIGHT = 1, 2, 3
CELL = 0.5        # m grid on the ground plane
MAX_RANGE = 40.0  # m from the camera that saw the point
MIN_POINTS, MIN_FRAMES = 20, 2
STRETCHES = ('A_plymouth_ct', 'B_state_st')


def cluster(pxy, pz, fid, frames_total):
    """Objects = connected cells (8-neighbour, after 1-cell dilation) of a ground-plane point grid."""
    lo = pxy.min(0) - 2
    ij = np.floor((pxy - lo) / CELL).astype(int)
    grid = np.zeros(ij.max(0) + 3, int)
    np.add.at(grid, (ij[:, 0], ij[:, 1]), 1)
    labels, n = ndimage.label(ndimage.binary_dilation(grid >= 2), np.ones((3, 3)))
    lab = labels[ij[:, 0], ij[:, 1]]
    out = []
    for k in range(1, n + 1):
        sel = lab == k
        seen = np.unique(fid[sel])
        if sel.sum() < MIN_POINTS or len(seen) < MIN_FRAMES:
            continue
        # position: densest cell of the component (robust to depth smear along the view direction)
        cells, counts = np.unique(ij[sel], axis=0, return_counts=True)
        peak = cells[counts.argmax()]
        near = sel & (np.abs(ij - peak).max(1) <= 2)
        extent = np.ptp(pxy[sel], axis=0)
        out.append({'xy': np.median(pxy[near], 0), 'points': int(sel.sum()), 'frames': len(seen),
                    'spread_m': float(np.hypot(*extent)), 'z': [float(np.quantile(pz[sel], 0.05)), float(np.quantile(pz[sel], 0.95))]})
    return out


def main():
    root = Path(sys.argv[1])
    streets, features = load_osm(root / 'osm.json')
    objects, paths, lines = [], [], []
    for name in STRETCHES:
        z = np.load(root / 'segments' / f'{name}_lifted.npz')
        paths.append(z['path'])
        for c in (POLE, SIGN, LIGHT):
            m = (z['cls'] == c) & (z['rng'] < MAX_RANGE)
            found = cluster(z['pxy'][m], z['pz'][m], z['fid'][m], len(z['path']))
            for o in found:
                o.update({'class': c, 'stretch': name})
            objects += found
        k = [o for o in objects if o['stretch'] == name]
        lines.append(f'{name}: path {np.linalg.norm(np.diff(z["path"], axis=0), axis=1).sum():.0f} m, scale {float(z["scale"]):.0f} m/unit; '
                     + ', '.join(f'{sum(o["class"] == c for o in k)} {NAMES[c]}' for c in (POLE, SIGN, LIGHT)))
    sp = np.array([o['spread_m'] for o in objects])
    lines.append(f'Object footprint spread (depth smear along view): median {np.median(sp):.1f} m, 90th pct {np.quantile(sp, 0.9):.1f} m')

    allpath = cKDTree(np.concatenate(paths))
    lines.append('\nOpenStreetMap features within 20 m of the driven stretches:')
    for kind, cl, tol in (('traffic_signals', LIGHT, 20.0), ('stop', SIGN, 15.0), ('street_lamp', POLE, 8.0)):
        R = np.array([xy for k, xy in features if k == kind])
        R = R[allpath.query(R)[0] < 20]
        O = np.array([o['xy'] for o in objects if o['class'] == cl]).reshape(-1, 2)
        if len(R) == 0:
            lines.append(f'  {kind}: none mapped in OSM along these stretches')
            continue
        dist = cKDTree(O).query(R)[0] if len(O) else np.full(len(R), np.inf)
        for r, d in zip(R, dist):
            lat, lon = to_latlon(r)
            lines.append(f'  {kind} at {lat:.5f},{lon:.5f}: nearest detected {NAMES[cl]} {d:.1f} m -> '
                         + ('MATCH' if d < tol else 'missed'))
    poles = np.array([o['xy'] for o in objects if o['class'] == POLE])
    if len(poles) > 2:
        nn = cKDTree(poles).query(poles, k=2)[0][:, 1]
        lines.append(f'\nPole spacing (nearest neighbour): median {np.median(nn):.1f} m '
                     f'(Chicago street lights are typically ~25-35 m apart on each side)')
    report = '\n'.join(lines)
    (root / 'map_report.txt').write_text(report)
    print(report)

    feats = []
    for o in objects:
        lat, lon = to_latlon(o['xy'])
        feats.append({'type': 'Feature', 'geometry': {'type': 'Point', 'coordinates': [round(float(lon), 7), round(float(lat), 7)]},
                      'properties': {'class': NAMES[o['class']], 'stretch': o['stretch'], 'frames_seen': o['frames'],
                                     'points': o['points'], 'height_m': [round(v, 1) for v in o['z']]}})
    for p in paths:
        lat, lon = to_latlon(p)
        feats.append({'type': 'Feature', 'geometry': {'type': 'LineString', 'coordinates': np.c_[lon, lat].round(7).tolist()},
                      'properties': {'class': 'camera path'}})
    (root / 'objects.geojson').write_text(json.dumps({'type': 'FeatureCollection', 'features': feats}))
    draw(root, streets, features, np.vstack([paths[0], [[np.nan, np.nan]], paths[1]]), objects)


if __name__ == '__main__':
    main()

"""Stage B: fit the reconstructed drive to OpenStreetMap streets, cluster objects, compare with OSM.

    python map_georef.py <loop dir> [--cam-height 1.2]

Reads recon.npz (map_build.py) and osm.json (Overpass). Writes objects.geojson, map.png, map_report.txt.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

START = (41.87678, -87.62874)  # Plymouth Ct ~15 m south of Van Buren (OSM intersection 41.87691,-87.62874; user screenshots)
LAT0, LON0 = START
M_LAT, M_LON = 111_132.0, 111_320.0 * np.cos(np.radians(LAT0))
POLE, SIGN, LIGHT = 1, 2, 3
NAMES = {POLE: 'pole', SIGN: 'traffic sign', LIGHT: 'traffic light'}
MAX_RANGE = 30.0  # m; points seen from further away are not used


def to_xy(lat, lon):
    return np.stack([(np.asarray(lon) - LON0) * M_LON, (np.asarray(lat) - LAT0) * M_LAT], -1)


def to_latlon(xy):
    return xy[..., 1] / M_LAT + LAT0, xy[..., 0] / M_LON + LON0


def load_osm(path):
    d = json.load(open(path))
    nodes = {e['id']: (e['lat'], e['lon']) for e in d['elements'] if e['type'] == 'node'}
    streets, features = [], []
    for e in d['elements']:
        t = e.get('tags', {})
        if e['type'] == 'way' and t.get('highway') in ('primary', 'secondary', 'tertiary', 'residential', 'unclassified',
                                                      'service', 'living_street', 'trunk') \
                and t.get('tunnel') != 'yes' and t.get('indoor') != 'yes' and t.get('layer', '0') in ('0', '1'):
            pts = [nodes[n] for n in e['nodes'] if n in nodes]
            if len(pts) > 1:
                streets.append((t.get('name', ''), to_xy(*np.array(pts).T)))
        if e['type'] == 'node':
            kind = t.get('highway') or t.get('man_made')
            if kind in ('street_lamp', 'traffic_signals', 'stop'):
                features.append((kind, to_xy(e['lat'], e['lon'])))
    return streets, features


def segments(streets):
    a = np.concatenate([s[1][:-1] for s in streets])
    b = np.concatenate([s[1][1:] for s in streets])
    names = sum([[s[0]] * (len(s[1]) - 1) for s in streets], [])
    return a, b, names


def point_to_segments(p, a, b):
    ab = b - a
    t = np.clip(((p[:, None] - a[None]) * ab[None]).sum(-1) / ((ab ** 2).sum(-1)[None] + 1e-9), 0, 1)
    proj = a[None] + t[..., None] * ab[None]
    d = np.linalg.norm(p[:, None] - proj, axis=-1)
    return d.min(1), d.argmin(1)


def similarity(params, xy):
    theta, log_s, tx, ty = params
    c, s = np.cos(theta), np.sin(theta)
    return np.exp(log_s) * xy @ np.array([[c, s], [-s, c]]) + [tx, ty]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--cam-height', type=float, default=1.2)
    args = parser.parse_args()
    root = args.root
    r = np.load(root / 'recon.npz')
    xy, heights = r['xy'], r['heights']
    streets, features = load_osm(root / 'osm.json')
    a, b, seg_names = segments(streets)
    lines = []

    # ---------------------------------------------------------------- initial guess: start point, heading north
    scale0 = args.cam_height / np.median(heights)
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    moving = np.r_[False, step * scale0 > 0.3]
    first = np.flatnonzero(moving)[:6]
    heading = xy[first[-1]] - xy[0]
    theta0 = np.arctan2(heading[0], heading[1])  # rotate so the first motion points north (+y)
    start = to_xy(*START)
    x0 = [theta0, np.log(scale0), *(start - similarity([theta0, np.log(scale0), 0, 0], xy[:1])[0])]

    def residuals(p):
        d, _ = point_to_segments(similarity(p, xy[moving]), a, b)
        return np.r_[np.minimum(d, 15.0) / 3.0, (similarity(p, xy[:1])[0] - start) / 10.0]

    best = None
    for dtheta in np.radians([-20, -10, 0, 10, 20]):
        for ds in (0.8, 1.0, 1.25):
            p0 = [x0[0] + dtheta, x0[1] + np.log(ds), x0[2], x0[3]]
            p0[2:] = start - similarity([p0[0], p0[1], 0, 0], xy[:1])[0]
            fit = least_squares(residuals, p0, loss='soft_l1', f_scale=1.0)
            if best is None or fit.cost < best.cost:
                best = fit
    p = best.x
    path = similarity(p, xy)
    d, si = point_to_segments(path[moving], a, b)
    metres_per_unit = np.exp(p[1])
    lines.append(f'Scale from camera height {args.cam_height} m: {scale0:.2f} m/unit; after fitting to streets: '
                 f'{metres_per_unit:.2f} m/unit (camera height then {np.median(heights) * metres_per_unit:.2f} m)')
    lines.append(f'Path length {np.linalg.norm(np.diff(path, axis=0), axis=1).sum():.0f} m; distance from path to '
                 f'nearest street centreline: median {np.median(d):.1f} m, 90th pct {np.quantile(d, 0.9):.1f} m')
    order = []
    for k in si:
        nm = seg_names[k] or '(unnamed)'
        if not order or order[-1] != nm:
            order.append(nm)
    lines.append('Streets driven (nearest centreline along the path): ' + ' -> '.join(order))

    # ---------------------------------------------------------------- objects
    pts, cls, fid = r['pts'], r['cls'], r['fid']
    rel = pts - r['origin']
    pxy = similarity(p, np.stack([rel @ r['e1'], rel @ r['e2']], 1))
    pz = rel @ r['up'] * metres_per_unit
    rng_m = np.linalg.norm(pts - r['centres'][fid], axis=1) * metres_per_unit
    objects = []
    for c in (POLE, SIGN, LIGHT):
        m = (cls == c) & (rng_m < MAX_RANGE)
        P = np.c_[pxy[m], pz[m]] if c != POLE else pxy[m]  # poles: cluster on the ground footprint
        if len(P) == 0:
            continue
        pairs = cKDTree(P).query_pairs(0.7 if c != POLE else 0.8, output_type='ndarray')
        from scipy.sparse import coo_matrix
        g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(P), len(P)))
        _, comp = connected_components(g, directed=False)
        F = fid[m]
        for k in np.unique(comp):
            sel = comp == k
            frames_seen = np.unique(F[sel])
            if sel.sum() < 40 or len(frames_seen) < 3:
                continue
            centre = np.median(pxy[m][sel], 0)
            objects.append({'class': c, 'xy': centre, 'points': int(sel.sum()), 'frames': len(frames_seen),
                            'z_min': float(np.quantile(pz[m][sel], 0.05)), 'z_max': float(np.quantile(pz[m][sel], 0.95))})
    for c in (POLE, SIGN, LIGHT):
        lines.append(f'{NAMES[c]}: {sum(o["class"] == c for o in objects)} map objects '
                     f'(>= 3 frames, >= 40 points, seen within {MAX_RANGE:.0f} m)')

    # ---------------------------------------------------------------- compare with OSM along the drive
    corridor = cKDTree(path[moving])
    ref = {k: np.array([xy_ for kind, xy_ in features if kind == k]) for k in ('street_lamp', 'traffic_signals', 'stop')}
    lines.append('\nComparison with OpenStreetMap, features within 20 m of the driven path:')
    for kind, cl, tol in (('street_lamp', POLE, 5.0), ('traffic_signals', LIGHT, 20.0), ('stop', SIGN, 15.0)):
        R = ref[kind]
        R = R[corridor.query(R)[0] < 20] if len(R) else R
        O = np.array([o['xy'] for o in objects if o['class'] == cl])
        if len(R) == 0 or len(O) == 0:
            lines.append(f'  {kind}: {len(R)} in OSM, {len(O)} detected')
            continue
        dist, nearest = cKDTree(O).query(R)
        found = dist < tol
        lines.append(f'  {kind} ({len(R)} in OSM): {found.sum()} have a detected {NAMES[cl]} within {tol:.0f} m '
                     f'(median offset {np.median(dist[found]) if found.any() else float("nan"):.1f} m)')
    report = '\n'.join(lines)
    (root / 'map_report.txt').write_text(report)
    print(report)

    # ---------------------------------------------------------------- outputs: GeoJSON + map figure
    feats = []
    for o in objects:
        lat, lon = to_latlon(o['xy'])
        feats.append({'type': 'Feature', 'geometry': {'type': 'Point', 'coordinates': [float(lon), float(lat)]},
                      'properties': {'class': NAMES[o['class']], 'frames_seen': o['frames'], 'points': o['points'],
                                     'height_m': [round(o['z_min'], 1), round(o['z_max'], 1)]}})
    lat, lon = to_latlon(path)
    feats.append({'type': 'Feature', 'geometry': {'type': 'LineString', 'coordinates': np.c_[lon, lat].tolist()},
                  'properties': {'class': 'camera path'}})
    (root / 'objects.geojson').write_text(json.dumps({'type': 'FeatureCollection', 'features': feats}))
    np.savez(root / 'georef.npz', params=p, path=path, moving=moving)
    draw(root, streets, features, path, objects)


def draw(root, streets, features, path, objects):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pad = 40
    lo, hi = np.nanmin(path, 0) - pad, np.nanmax(path, 0) + pad
    fig, ax = plt.subplots(figsize=(10, 8))
    for name, s in streets:
        ax.plot(s[:, 0], s[:, 1], color='#d9d9d9', lw=6, solid_capstyle='round', zorder=1)
    for name, s in streets:
        if name and len(s) > 1:
            mid = s[len(s) // 2]
            if lo[0] < mid[0] < hi[0] and lo[1] < mid[1] < hi[1]:
                ax.annotate(name.replace('South ', 'S ').replace('East ', 'E ').replace('West ', 'W '), mid,
                            fontsize=7, color='#666666', ha='center', zorder=2)
    ax.plot(path[:, 0], path[:, 1], color='#191919', lw=1.5, zorder=3, label='camera path (reconstructed stretches)')
    ax.plot(*path[0], marker='o', color='#191919', ms=6, zorder=3)
    style = {POLE: ('#00b894', 'o', 'pole (detected)'), SIGN: ('#f2a600', 's', 'traffic sign (detected)'),
             LIGHT: ('#ec4647', '^', 'traffic light (detected)')}
    for c, (col, mk, lab) in style.items():
        O = np.array([o['xy'] for o in objects if o['class'] == c])
        if len(O):
            ax.scatter(O[:, 0], O[:, 1], c=col, marker=mk, s=46, edgecolors='white', linewidths=1.2, zorder=5, label=lab)
    ref_style = {'street_lamp': ('#00b894', 'o', 'street lamp (OSM)'), 'traffic_signals': ('#ec4647', '^', 'traffic signals (OSM)'),
                 'stop': ('#f2a600', 's', 'stop sign (OSM)')}
    for kind, (col, mk, lab) in ref_style.items():
        R = np.array([xy_ for k, xy_ in features if k == kind])
        if len(R):
            ax.scatter(R[:, 0], R[:, 1], facecolors='none', edgecolors=col, marker=mk, s=90, linewidths=1.4, zorder=4, label=lab)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_aspect('equal')
    ax.set_xlabel('metres east', color='#666666')
    ax.set_ylabel('metres north', color='#666666')
    ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1), frameon=False, fontsize=9)
    ax.set_title('Map objects from a phone video, Chicago Loop', loc='left', fontsize=12)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(root / 'map.png', dpi=140, facecolor='white', bbox_inches='tight')


if __name__ == '__main__':
    main()

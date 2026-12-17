"""Map poles, signs and lights from two well-reconstructed stretches of the Loop video.

    python map_segments.py <vggt repo> <loop dir> [--skip-vggt]

Each stretch is one VGGT run (no chunk joining). Two landmark frames per stretch, placed at
OpenStreetMap intersections, fix scale, heading and position of the reconstruction. Writes
segments/<name>.npz, objects.geojson, map.png, map_report.txt in <loop dir>.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from map_build import CROP_Y, RESIZE_H, SIZE, occluder_mask, world_points  # noqa: E402
from map_georef import NAMES, draw, load_osm, point_to_segments, segments, to_latlon, to_xy  # noqa: E402

POLE, SIGN, LIGHT, ROAD = 1, 2, 3, 0
# landmark positions: OSM intersection nodes (lat, lon); stop line ~12 m before the Jackson centreline
PLYMOUTH_VAN_BUREN = (41.8769116, -87.6287391)
PLYMOUTH_JACKSON_STOP = (41.8781883 - 12 / 111_132, -87.6287692)
STATE_JACKSON = (41.8782108, -87.6276954)
STATE_VAN_BUREN = (41.8769377, -87.6276645)
STRETCHES = {
    'A_plymouth_ct': {'frames': list(range(22, 91, 4)), 'anchors': {22: PLYMOUTH_VAN_BUREN, 90: PLYMOUTH_JACKSON_STOP},
                      'street': 'South Plymouth Court'},
    'B_state_st': {'frames': [108, 112, 116, 120] + list(range(140, 193, 4)),
                   'anchors': {108: STATE_JACKSON, 176: STATE_VAN_BUREN}, 'street': 'South State Street'},
}
MAX_RANGE = 25.0  # m
CONF_QUANTILE = 0.5  # keep the more confident half of each frame's pixels
rng = np.random.default_rng(0)


def run_vggt(repo, root, frames, out):
    import torch
    sys.path.insert(0, repo)
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    model = VGGT.from_pretrained('facebook/VGGT-1B').eval()
    model.aggregator.half()
    fw = model.aggregator.forward
    model.aggregator.forward = lambda *a, **k: (lambda t, i: ([None if x is None else x.float() for x in t], i))(*fw(*a, **k))
    model = model.to('cuda')
    paths = sorted((root / 'frames').glob('*.jpg'))
    images = load_and_preprocess_images([str(paths[f]) for f in frames]).to('cuda')
    with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.float16):
        pred = model(images)
    E, K = pose_encoding_to_extri_intri(pred['pose_enc'], images.shape[-2:])
    np.savez_compressed(out, frames=np.array(frames), extrinsic=E[0].float().cpu().numpy(),
                        intrinsic=K[0].float().cpu().numpy(), depth=pred['depth'][0, ..., 0].cpu().numpy().astype(np.float16),
                        depth_conf=pred['depth_conf'][0].cpu().numpy().astype(np.float16))
    del model, pred
    torch.cuda.empty_cache()


def lift(root, z):
    """Points (N,3), class, frame index, camera centres (F,3), in the stretch's VGGT frame."""
    paths = sorted((root / 'frames').glob('*.jpg'))
    pts, cls, fid, centres = [], [], [], []
    for k, f in enumerate(z['frames']):
        E = z['extrinsic'][k]
        centres.append(-E[:, :3].T @ E[:, 3])
        seg = np.array(Image.open(root / 'seg' / f'{paths[f].stem}.png').resize((SIZE, RESIZE_H), Image.NEAREST))[CROP_Y:CROP_Y + SIZE]
        conf = z['depth_conf'][k].astype(np.float32)
        ok = (conf >= np.quantile(conf, CONF_QUANTILE)) & (conf > 1.05) & ~occluder_mask(paths[f])
        P = world_points(z['depth'][k].astype(np.float32), E, z['intrinsic'][k])
        for label, cap in ((ROAD, 4000), (POLE, None), (SIGN, None), (LIGHT, None)):
            idx = np.flatnonzero((ok & (seg == label)).ravel())
            if cap and len(idx) > cap:
                idx = rng.choice(idx, cap, replace=False)
            pts.append(P.reshape(-1, 3)[idx])
            cls.append(np.full(len(idx), label))
            fid.append(np.full(len(idx), k))
    return np.concatenate(pts), np.concatenate(cls), np.concatenate(fid), np.array(centres)


def ground_frame(road, centres):
    """Up vector from a RANSAC plane through road points; returns origin, up, e1, e2."""
    best, best_n = None, 0
    unit = np.linalg.norm(centres[-1] - centres[0]) / len(centres) + 1e-9
    for _ in range(3000):
        a, b, c = road[rng.choice(len(road), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-12:
            continue
        n /= np.linalg.norm(n)
        inl = np.abs((road - a) @ n) < 0.3 * unit
        if inl.sum() > best_n:
            best, best_n = (n, a), inl.sum()
    n, a = best
    q = road[np.abs((road - a) @ n) < 0.3 * unit]
    n = np.linalg.svd(q - q.mean(0))[2][2]
    if np.median((centres - q.mean(0)) @ n) < 0:
        n = -n
    e1 = np.cross(n, [0, 0, 1.0]) if abs(n[2]) < 0.9 else np.cross(n, [1.0, 0, 0])
    e1 /= np.linalg.norm(e1)
    return q.mean(0), n, e1, np.cross(n, e1), best_n / len(road)


def two_point_similarity(src, dst):
    """2D similarity mapping src[0]->dst[0], src[1]->dst[1] (complex-number form)."""
    s = complex(*src[0]), complex(*src[1])
    d = complex(*dst[0]), complex(*dst[1])
    m = (d[1] - d[0]) / (s[1] - s[0])
    return lambda xy: (lambda w: np.stack([w.real, w.imag], -1))(m * (xy[..., 0] + 1j * xy[..., 1] - s[0]) + d[0]), abs(m)


def cluster(pxy, pz, F, P_cls, c):
    m = P_cls == c
    X = pxy[m] if c == POLE else np.c_[pxy[m], pz[m]]
    if len(X) < 2:
        return []
    pairs = cKDTree(X).query_pairs(0.8 if c == POLE else 0.6, output_type='ndarray')
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(X), len(X)))
    _, comp = connected_components(g, directed=False)
    out = []
    for k in np.unique(comp):
        sel = comp == k
        seen = np.unique(F[m][sel])
        if sel.sum() < 30 or len(seen) < 3:
            continue
        out.append({'class': c, 'xy': np.median(pxy[m][sel], 0), 'points': int(sel.sum()), 'frames': len(seen),
                    'z_min': float(np.quantile(pz[m][sel], 0.05)), 'z_max': float(np.quantile(pz[m][sel], 0.95))})
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('repo')
    parser.add_argument('root', type=Path)
    parser.add_argument('--skip-vggt', action='store_true')
    args = parser.parse_args()
    root = args.root
    (root / 'segments').mkdir(exist_ok=True)
    streets, features = load_osm(root / 'osm.json')
    a_seg, b_seg, seg_names = segments(streets)
    lines, objects, paths = [], [], []
    for name, cfg in STRETCHES.items():
        out = root / 'segments' / f'{name}.npz'
        if not args.skip_vggt or not out.exists():
            run_vggt(args.repo, root, cfg['frames'], out)
        z = np.load(out)
        conf = z['depth_conf'].astype(np.float32)
        pts, cls, fid, centres = lift(root, z)
        origin, up, e1, e2, inlier = ground_frame(pts[cls == ROAD], centres)
        flat = lambda P: np.stack([(P - origin) @ e1, (P - origin) @ e2], -1)
        frames = list(z['frames'])
        (fa, A), (fb, B) = cfg['anchors'].items()
        T, scale = two_point_similarity(flat(centres[[frames.index(fa), frames.index(fb)]]), np.stack([to_xy(*A), to_xy(*B)]))
        path = T(flat(centres))
        pxy, pz = T(flat(pts)), (pts - origin) @ up * scale
        rng_m = np.linalg.norm(pts - centres[fid], axis=1) * scale
        near = rng_m < MAX_RANGE
        cam_h = np.median((centres - origin) @ up) * scale
        street = [k for k, n in enumerate(seg_names) if n == cfg['street']]
        d_street, _ = point_to_segments(path, a_seg[street], b_seg[street])
        lines.append(f'{name}: {len(frames)} frames; depth confidence median {np.median(conf):.2f}; road-plane inliers '
                     f'{inlier:.0%}; scale {scale:.1f} m/unit; camera height above road {cam_h:.2f} m (expected ~1.1-1.4); '
                     f'path length {np.linalg.norm(np.diff(path, axis=0), axis=1).sum():.0f} m; path distance from '
                     f'{cfg["street"]} centreline: median {np.median(d_street):.1f} m, max {d_street.max():.1f} m')
        found = []
        for c in (POLE, SIGN, LIGHT):
            found += cluster(pxy[near], pz[near], fid[near], cls[near], c)
        for o in found:
            o['stretch'] = name
        objects += found
        lines.append('   objects: ' + ', '.join(f'{sum(o["class"] == c for o in found)} {NAMES[c]}' for c in (POLE, SIGN, LIGHT)))
        paths.append(path)

    # ---------------------------------------------------------------- OSM comparison along both stretches
    corridor = cKDTree(np.concatenate(paths))
    lines.append('\nOpenStreetMap features within 20 m of the two stretches, and whether a detected object is nearby:')
    for kind, cl, tol in (('street_lamp', POLE, 5.0), ('traffic_signals', LIGHT, 20.0), ('stop', SIGN, 15.0)):
        R = np.array([xy for k, xy in features if k == kind])
        R = R[corridor.query(R)[0] < 20] if len(R) else R
        O = np.array([o['xy'] for o in objects if o['class'] == cl])
        if len(R) == 0 or len(O) == 0:
            lines.append(f'  {kind}: {len(R)} in OSM, {len(O)} detected {NAMES[cl]}s')
            continue
        dist, _ = cKDTree(O).query(R)
        hit = dist < tol
        lines.append(f'  {kind}: {len(R)} in OSM; {hit.sum()} with a detected {NAMES[cl]} within {tol:.0f} m '
                     f'(median offset {np.median(dist[hit]) if hit.any() else float("nan"):.1f} m)')
    report = '\n'.join(lines)
    (root / 'map_report.txt').write_text(report)
    print(report)
    feats = []
    for o in objects:
        lat, lon = to_latlon(o['xy'])
        feats.append({'type': 'Feature', 'geometry': {'type': 'Point', 'coordinates': [float(lon), float(lat)]},
                      'properties': {'class': NAMES[o['class']], 'stretch': o['stretch'], 'frames_seen': o['frames'],
                                     'height_m': [round(o['z_min'], 1), round(o['z_max'], 1)]}})
    for p in paths:
        lat, lon = to_latlon(p)
        feats.append({'type': 'Feature', 'geometry': {'type': 'LineString', 'coordinates': np.c_[lon, lat].tolist()},
                      'properties': {'class': 'camera path'}})
    (root / 'objects.geojson').write_text(json.dumps({'type': 'FeatureCollection', 'features': feats}))
    draw(root, streets, features, np.concatenate(paths), objects)


if __name__ == '__main__':
    main()

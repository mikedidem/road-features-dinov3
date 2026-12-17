"""Lift both stretches once and save map-frame points for fast iteration; plot raw points over OSM."""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, 'loop')
import map_segments as M
from map_georef import load_osm, to_xy
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
root = Path('loop'); streets, features = load_osm(root / 'osm.json')
fig, ax = plt.subplots(figsize=(8, 10))
for _, s in streets: ax.plot(s[:, 0], s[:, 1], color='#dddddd', lw=8, zorder=1)
for name, cfg in M.STRETCHES.items():
    z = np.load(root / 'segments' / f'{name}.npz')
    pts, cls, fid, centres = M.lift(root, z)
    origin, up, e1, e2, inl = M.ground_frame(pts[cls == 0], centres)
    flat = lambda P: np.stack([(P - origin) @ e1, (P - origin) @ e2], -1)
    frames = list(z['frames']); (fa, A), (fb, B) = cfg['anchors'].items()
    T, scale = M.two_point_similarity(flat(centres[[frames.index(fa), frames.index(fb)]]), np.stack([to_xy(*A), to_xy(*B)]))
    pxy, pz = T(flat(pts)), (pts - origin) @ up * scale
    rng_m = np.linalg.norm(pts - centres[fid], axis=1) * scale
    path = T(flat(centres))
    np.savez_compressed(root / 'segments' / f'{name}_lifted.npz', pxy=pxy, pz=pz, cls=cls, fid=fid, rng=rng_m, path=path, scale=scale)
    for c, col in ((1, '#00b894'), (2, '#f2a600'), (3, '#ec4647')):
        m = (cls == c) & (rng_m < 40)
        ax.scatter(pxy[m, 0], pxy[m, 1], s=0.3, c=col, alpha=0.3, zorder=2)
    ax.plot(path[:, 0], path[:, 1], 'k-', lw=1.5, zorder=3)
for kind, col, mk in (('street_lamp', '#00b894', 'o'), ('traffic_signals', '#ec4647', '^'), ('stop', '#f2a600', 's')):
    R = np.array([xy for k, xy in features if k == kind])
    ax.scatter(R[:, 0], R[:, 1], facecolors='none', edgecolors=col, marker=mk, s=80, zorder=4)
ax.set_xlim(-120, 120); ax.set_ylim(-60, 220); ax.set_aspect('equal')
plt.savefig(root / 'raw_points.png', dpi=110)

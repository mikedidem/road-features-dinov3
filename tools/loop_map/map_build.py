"""Stage A: join VGGT chunks into one reconstruction and lift segmented pixels into 3D.

    python map_build.py <loop dir>

Reads vggt/chunk_*.npz (vggt_run.py), seg/*.png (segment.py), frames/*.jpg.
Writes recon.npz: per-frame camera centre and rotation in one common frame, a ground plane, and
3D points of road / pole / sign / light pixels with their frame index; plus trajectory.png.
Units are VGGT's own (arbitrary); metric scale and georeference come in stage B.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

SIZE, RESIZE_H, CROP_Y = 518, 532, 7  # VGGT 'crop' preprocessing of 1024x1038 frames
CONF_MIN = 2.0                        # depth confidence (1 + exp(x)); 1 = no confidence
ROAD, POLE, SIGN, LIGHT = 0, 1, 2, 3
rng = np.random.default_rng(0)


def load_chunks(root):
    chunks = []
    for p in sorted((root / 'vggt').glob('chunk_*.npz')):
        z = np.load(p)
        chunks.append({k: z[k] for k in z.files})
    return chunks


def world_points(depth, extrinsic, intrinsic):
    """(H,W) depth, camera-from-world (3,4), (3,3) -> (H,W,3) points in that chunk's world frame."""
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    rays = np.stack([(u - intrinsic[0, 2]) / intrinsic[0, 0], (v - intrinsic[1, 2]) / intrinsic[1, 1], np.ones_like(u)], -1)
    cam = rays * depth[..., None]
    R, t = extrinsic[:, :3], extrinsic[:, 3]
    return (cam - t) @ R  # R^T (x - t)


def umeyama(src, dst):
    """Similarity (s, R, t) with dst ~ s R src + t."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (xs ** 2).sum(1).mean()
    return s, R, mu_d - s * R @ mu_s


def robust_sim3(src, dst, iters=5, keep=0.7):
    use = np.ones(len(src), bool)
    for _ in range(iters):
        s, R, t = umeyama(src[use], dst[use])
        r = np.linalg.norm(dst - (s * src @ R.T + t), axis=1)
        use = r <= np.quantile(r, keep)
    return s, R, t, float(np.median(r[use]) / np.median(np.linalg.norm(dst - dst.mean(0), axis=1)))


def occluder_mask(frame_path):
    """Mirror / sun visor: dark region touching the top edge, dilated. In 518x518 crop coordinates."""
    g = np.asarray(Image.open(frame_path).convert('L').resize((SIZE, RESIZE_H), Image.BILINEAR))[CROP_Y:CROP_Y + SIZE]
    regions, _ = ndimage.label(g < 45)
    top = set(np.unique(regions[:3])) - {0}
    m = np.isin(regions, list(top))
    return ndimage.binary_dilation(m, iterations=8)


def main():
    root = Path(sys.argv[1])
    frames = sorted((root / 'frames').glob('*.jpg'))
    chunks = load_chunks(root)
    # ---------------------------------------------------------------- chain chunks into chunk 0's frame
    sims = [(1.0, np.eye(3), np.zeros(3))]
    report = []
    for c in range(1, len(chunks)):
        a, b = chunks[c - 1], chunks[c]
        shared = np.intersect1d(a['frames'], b['frames'])
        src, dst = [], []
        sa, Ra, ta = sims[c - 1]
        for f in shared:
            ia, ib = np.flatnonzero(a['frames'] == f)[0], np.flatnonzero(b['frames'] == f)[0]
            ok = (a['depth_conf'][ia] > CONF_MIN) & (b['depth_conf'][ib] > CONF_MIN)
            pa = world_points(a['depth'][ia].astype(np.float32), a['extrinsic'][ia], a['intrinsic'][ia])[ok]
            pb = world_points(b['depth'][ib].astype(np.float32), b['extrinsic'][ib], b['intrinsic'][ib])[ok]
            pick = rng.choice(len(pa), min(4000, len(pa)), replace=False)
            dst.append(sa * pa[pick] @ Ra.T + ta)
            src.append(pb[pick])
        s, R, t, err = robust_sim3(np.concatenate(src), np.concatenate(dst))
        sims.append((s, R, t))
        report.append(f'chunk {c}: {len(shared)} shared frames, {sum(map(len, src))} points, scale {s:.3f}, '
                      f'relative residual {err:.3f}')
    print('\n'.join(report))

    # ---------------------------------------------------------------- each frame from its most central chunk
    owner = {}
    for c, ch in enumerate(chunks):
        centre = ch['frames'].mean()
        for k, f in enumerate(ch['frames']):
            if f not in owner or abs(f - centre) < owner[f][2]:
                owner[f] = (c, k, abs(f - centre))
    n = len(frames)
    centres, rotations = np.zeros((n, 3)), np.zeros((n, 3, 3))
    pts, cls, fid = [], [], []
    for f in range(n):
        c, k, _ = owner[f]
        ch, (s, R, t) = chunks[c], sims[c]
        E = ch['extrinsic'][k]
        centres[f] = s * (-E[:, :3].T @ E[:, 3]) @ R.T + t
        rotations[f] = E[:, :3] @ R.T  # camera-from-common rotation
        seg = np.array(Image.open(root / 'seg' / f'{frames[f].stem}.png').resize((SIZE, RESIZE_H), Image.NEAREST))
        seg = seg[CROP_Y:CROP_Y + SIZE]
        ok = (ch['depth_conf'][k] > CONF_MIN) & ~occluder_mask(frames[f])
        P = s * world_points(ch['depth'][k].astype(np.float32), E, ch['intrinsic'][k]) @ R.T + t
        for label, cap in ((ROAD, 3000), (POLE, None), (SIGN, None), (LIGHT, None)):
            m = ok & (seg == label)
            idx = np.flatnonzero(m.ravel())
            if cap and len(idx) > cap:
                idx = rng.choice(idx, cap, replace=False)
            pts.append(P.reshape(-1, 3)[idx])
            cls.append(np.full(len(idx), label, np.int8))
            fid.append(np.full(len(idx), f, np.int16))
    pts, cls, fid = np.concatenate(pts), np.concatenate(cls), np.concatenate(fid)

    # ---------------------------------------------------------------- ground plane from road points (RANSAC)
    road = pts[cls == ROAD]
    best, best_n = None, 0
    scale = np.median(np.linalg.norm(np.diff(centres, axis=0), axis=1)[np.linalg.norm(np.diff(centres, axis=0), axis=1) > 0]) + 1e-9
    for _ in range(2000):
        a, b, c = road[rng.choice(len(road), 3, replace=False)]
        nrm = np.cross(b - a, c - a)
        if np.linalg.norm(nrm) < 1e-12:
            continue
        nrm /= np.linalg.norm(nrm)
        inl = np.abs((road - a) @ nrm) < 0.5 * scale
        if inl.sum() > best_n:
            best, best_n = (nrm, a), inl.sum()
    nrm, a = best
    inl = np.abs((road - a) @ nrm) < 0.5 * scale
    q = road[inl]
    nrm = np.linalg.svd(q - q.mean(0))[2][2]
    up = -nrm if np.median((centres - q.mean(0)) @ nrm) < 0 else nrm
    heights = (centres - q.mean(0)) @ up
    print(f'road points {len(road)}, plane inliers {inl.mean():.0%}; camera height above road '
          f'(VGGT units): median {np.median(heights):.4f}, IQR {np.quantile(heights, 0.25):.4f}-{np.quantile(heights, 0.75):.4f}')
    print('points per class:', {n_: int((cls == k).sum()) for k, n_ in enumerate(('road', 'pole', 'sign', 'light'))})

    # ---------------------------------------------------------------- 2D trajectory in the ground plane
    e1 = np.cross(up, [0, 0, 1.0]) if abs(up[2]) < 0.9 else np.cross(up, [1.0, 0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    xy = np.stack([(centres - q.mean(0)) @ e1, (centres - q.mean(0)) @ e2], 1)
    np.savez_compressed(root / 'recon.npz', centres=centres, rotations=rotations, pts=pts, cls=cls, fid=fid,
                        up=up, origin=q.mean(0), e1=e1, e2=e2, heights=heights, xy=xy)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(xy[:, 0], xy[:, 1], '-', color='#257de0', lw=2)
    for f in range(0, n, 15):
        ax.annotate(f'{f / 3:.0f}s', xy[f], fontsize=8, color='#666666')
    ax.plot(*xy[0], 'o', color='#00b894', ms=9)
    ax.set_aspect('equal')
    ax.set_title('Reconstructed camera path (ground plane, VGGT units); labels = video time')
    fig.savefig(root / 'trajectory.png', dpi=110)


if __name__ == '__main__':
    main()

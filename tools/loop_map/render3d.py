"""Render a chase-camera fly-through of each reconstructed stretch, synced to the 30 fps video.

    python render3d.py <loop dir> [--width 900 --height 1080]

For stretch frames f0..f1 (3 fps index) it renders 30 fps frames 10*f0 .. 10*f1, interpolating the
reconstructed camera (position: linear, rotation: slerp). Points: VGGT depth of the stretch's keyframes,
confident pixels within 60 m, coloured by the image, with pole / sign / light pixels in class colours.
Writes v3d/<stretch>/f%05d.jpg (named by 30 fps video frame number).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation, Slerp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from map_build import CROP_Y, RESIZE_H, SIZE, occluder_mask, world_points  # noqa: E402

RGB = {1: (0, 184, 148), 2: (242, 166, 0), 3: (236, 70, 71)}
STRETCHES = ('A_plymouth_ct', 'B_state_st')
TITLES = {'A_plymouth_ct': 'Plymouth Ct, northbound', 'B_state_st': 'State St, southbound'}
FONT = ImageFont.truetype('arial.ttf', 28)
rng = np.random.default_rng(0)
TEST = '--test' in sys.argv
if TEST:
    sys.argv.remove('--test')


def cloud(root, z, scale):
    paths = sorted((root / 'frames').glob('*.jpg'))
    P, C = [], []
    for k, f in enumerate(z['frames']):
        E = z['extrinsic'][k]
        img = np.asarray(Image.open(paths[f]).convert('RGB').resize((SIZE, RESIZE_H), Image.BICUBIC))[CROP_Y:CROP_Y + SIZE]
        seg = np.array(Image.open(root / 'seg' / f'{paths[f].stem}.png').resize((SIZE, RESIZE_H), Image.NEAREST))[CROP_Y:CROP_Y + SIZE]
        conf = z['depth_conf'][k].astype(np.float32)
        depth = z['depth'][k].astype(np.float32)
        ok = (conf >= np.quantile(conf, 0.45)) & ~occluder_mask(paths[f]) & (depth * scale < 60)
        pts = world_points(depth, E, z['intrinsic'][k])
        col = img.astype(np.float32)
        for c, rgb in RGB.items():
            col[seg == c] = 0.15 * col[seg == c] + 0.85 * np.array(rgb)
        idx = np.flatnonzero(ok.ravel())
        idx = rng.choice(idx, min(len(idx), 90_000), replace=False)
        P.append(pts.reshape(-1, 3)[idx])
        C.append(col.reshape(-1, 3)[idx])
    return np.concatenate(P), np.concatenate(C).astype(np.uint8)


def render(P, C, R, c, K, w, h, bg=(18, 18, 22)):
    """Pinhole splat with z-buffer by painter's order; R camera-from-world rotation, c centre."""
    X = (P - c) @ R.T
    m = X[:, 2] > 1e-4
    X, col = X[m], C[m]
    u = (K[0, 0] * X[:, 0] / X[:, 2] + K[0, 2]).astype(int)
    v = (K[1, 1] * X[:, 1] / X[:, 2] + K[1, 2]).astype(int)
    keep = (u >= 1) & (u < w - 1) & (v >= 1) & (v < h - 1)
    u, v, d, col = u[keep], v[keep], X[keep, 2], col[keep]
    order = np.argsort(-d)
    u, v, col, d = u[order], v[order], col[order], d[order]
    img = np.empty((h, w, 3), np.uint8)
    img[:] = bg
    near = d < np.quantile(d, 0.35) if len(d) else d
    for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):  # 2x2 splats
        img[v + dv, u + du] = col
    for du, dv in ((-1, 0), (0, -1), (-1, -1)):  # extra size for near points
        img[v[near] + dv, u[near] + du] = col[near]
    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--width', type=int, default=900)
    parser.add_argument('--height', type=int, default=1080)
    args = parser.parse_args()
    root, w, h = args.root, args.width, args.height
    for name in STRETCHES:
        z = np.load(root / 'segments' / f'{name}.npz')
        scale = float(np.load(root / 'segments' / f'{name}_lifted.npz')['scale'])  # metres per VGGT unit
        P, C = cloud(root, z, scale)
        E = z['extrinsic']
        Rs = Rotation.from_matrix(E[:, :, :3])
        centres = np.array([-e[:, :3].T @ e[:, 3] for e in E])
        keys = z['frames'] * 10
        slerp = Slerp(keys, Rs)
        out = root / 'v3d' / name
        out.mkdir(parents=True, exist_ok=True)
        f = 0.9 * w
        K = np.array([[f, 0, w / 2], [0, f, h * 0.42], [0, 0, 1]])
        times = range(keys[0], keys[-1] + 1) if not TEST else [keys[0] + (keys[-1] - keys[0]) // 3]
        for t in times:
            R = slerp([t]).as_matrix()[0]
            cpos = np.array([np.interp(t, keys, centres[:, i]) for i in range(3)])
            fwd, down = R[2], R[1]  # camera axes in world (OpenCV: x right, y down, z forward)
            # chase camera: 9 m behind, 5 m up, pitched down ~15 degrees
            eye = cpos - fwd * 9 / scale - down * 5 / scale
            th = np.radians(15)
            fwd2, down2 = np.cos(th) * fwd + np.sin(th) * down, np.cos(th) * down - np.sin(th) * fwd
            Rc = np.stack([R[0], down2, fwd2])
            img = Image.fromarray(render(P, C, Rc, eye, K, w, h))
            d = ImageDraw.Draw(img)
            d.rectangle((0, 0, w, 96), fill=(18, 18, 22))
            d.text((20, 18), f'3D reconstruction (VGGT) — {TITLES[name]}', fill=(235, 235, 235), font=FONT)
            d.text((20, 54), 'poles, signs, lights in class colours', fill=(160, 160, 160), font=FONT)
            img.save(out / f'f{t:05d}.jpg', quality=92)
        print(f'{name}: {len(P)} points, {keys[-1] - keys[0] + 1} frames', flush=True)


if __name__ == '__main__':
    main()

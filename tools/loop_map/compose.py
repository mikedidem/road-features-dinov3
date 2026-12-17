"""Assemble videos from v30_overlay (detections) and v3d (fly-through) frames.

    python compose.py <loop dir> <out dir>

Writes detections.mp4 (full drive, detection overlay) and combined.mp4 (full drive: detections left,
3D right; where no 3D exists, the right panel says why).
"""
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

H = 1080
W3 = 900
FONT = ImageFont.truetype('arialbd.ttf', 34)
TEXT = ImageFont.truetype('arial.ttf', 28)
# 30 fps frame ranges (0-based) with no 3D, and why
GAPS = [((920, 1080), 'Phone pointed sideways out of the window during the turn onto Jackson'),
        ((1230, 1370), 'Phone pointed at the rear-view mirror'),
        ((1930, 99999), 'Phone tilted up: mostly sky, mirror and windshield band')]
ENC = ['-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p', '-movflags', '+faststart']


def card(t):
    img = Image.new('RGB', (W3, H), (18, 18, 22))
    d = ImageDraw.Draw(img)
    reason = next((r for (a, b), r in GAPS if a <= t < b), 'Outside the two reconstructed stretches')
    d.text((40, H // 2 - 90), 'No 3D reconstruction here', fill=(235, 235, 235), font=FONT)
    words, line, y = reason.split(), '', H // 2 - 30
    for wd in words:
        if d.textlength(line + ' ' + wd, font=TEXT) > W3 - 80:
            d.text((40, y), line.strip(), fill=(170, 170, 170), font=TEXT)
            line, y = '', y + 38
        line += ' ' + wd
    d.text((40, y), line.strip(), fill=(170, 170, 170), font=TEXT)
    return img


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-framerate', '30', '-i', str(root / 'v30_overlay' / 'f%05d.jpg'),
                    *ENC, str(out / 'detections.mp4')], check=True)
    v3d = {int(p.stem[1:]): p for p in (root / 'v3d').glob('*/f*.jpg')}
    frames = root / 'v30_combined'
    frames.mkdir(exist_ok=True)
    src = sorted((root / 'v30_overlay').glob('f*.jpg'))
    for t, f in enumerate(src):
        left = Image.open(f)
        left = left.resize((round(left.width * H / left.height) // 2 * 2, H), Image.LANCZOS)
        right = Image.open(v3d[t]) if t in v3d else card(t)
        canvas = Image.new('RGB', (left.width + W3, H))
        canvas.paste(left, (0, 0))
        canvas.paste(right, (left.width, 0))
        canvas.save(frames / f.name, quality=93)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-framerate', '30', '-i', str(frames / 'f%05d.jpg'),
                    *ENC, str(out / 'combined.mp4')], check=True)
    print('3D frames used:', sum(t in v3d for t in range(len(src))), 'of', len(src))


if __name__ == '__main__':
    main()

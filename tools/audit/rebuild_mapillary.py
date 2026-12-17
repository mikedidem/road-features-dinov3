"""Rebuild the Mapillary 5k and test archives with the road-convention fix (mapping v2).

Every entry is copied byte for byte except the masks. For each mask the raw Mapillary v2.0
label is resized exactly as before (nearest-neighbour to the existing mask's size), then:
  1. old mapping applied -> must equal the existing mask (proves only the mapping changes);
  2. new mapping applied -> written to the new archive.

    python rebuild_mapillary.py <old zip> <new zip> <5k|test>
"""
import os as _os
from pathlib import Path as _P
ROOT = str(_P(__file__).resolve().parents[2])  # the repository root
DATA = _os.environ.get('DATA_ROOT', str(_P(ROOT).parent))  # where the prepared dataset zips live
RAW = _os.environ.get('RAW_DATA_ROOT', DATA + '/raw')  # the original BDD100K and Mapillary downloads
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import IGNORE, ROAD, UNCLEAR, mapillary_new, mapillary_old  # noqa: E402

RAW = RAW + '/mappilary v2.0.zip'
# Decided on Mapillary *validation* (analyze.py section 2): surfaces the BDD-convention models
# call road >= 87% -> road; split surfaces (32-80% road) -> ignore.
DECISION = {'construction--flat--bike-lane': ROAD, 'construction--flat--service-lane': ROAD,
            'construction--flat--road-shoulder': ROAD, 'construction--flat--parking-aisle': ROAD,
            'construction--flat--parking': IGNORE, 'construction--flat--driveway': IGNORE,
            'construction--flat--pedestrian-area': IGNORE}
assert set(UNCLEAR) <= set(DECISION)
OLD, NEW = mapillary_old(), mapillary_new(DECISION)


def main():
    old_path, new_path, kind = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    raw = zipfile.ZipFile(RAW)
    raw_names = set(raw.namelist())
    old = zipfile.ZipFile(old_path)
    changed = mismatched = 0
    counts = {}
    with zipfile.ZipFile(new_path, 'w', zipfile.ZIP_STORED) as new:
        for info in old.infolist():
            data = old.read(info)
            if info.filename == 'manifest.json':
                continue  # written at the end
            if '/masks/' in info.filename and info.filename.endswith('.png'):
                split, _, name = info.filename.split('/')
                i = name[:-4]
                member = next(m for m in (f'training/v2.0/labels/{i}.png', f'validation/v2.0/labels/{i}.png')
                              if m in raw_names)
                existing = np.array(Image.open(io.BytesIO(data)))
                label = Image.open(io.BytesIO(raw.read(member)))
                label.load()
                label = np.asarray(label)
                if label.shape != existing.shape:
                    label = np.asarray(Image.fromarray(label).resize(existing.shape[::-1], Image.NEAREST))
                if not np.array_equal(OLD[label].astype(np.uint8), existing):
                    mismatched += 1
                    if mismatched <= 3:
                        print('MISMATCH', info.filename, flush=True)
                    continue
                remapped = NEW[label].astype(np.uint8)
                changed += not np.array_equal(remapped, existing)
                c = counts.setdefault(split, np.zeros(256, np.int64))
                c += np.bincount(remapped.ravel(), minlength=256)
                buffer = io.BytesIO()
                Image.fromarray(remapped).save(buffer, format='PNG')
                data = buffer.getvalue()
            new.writestr(info, data)
        if mismatched:
            raise SystemExit(f'{mismatched} masks were not reproduced by the old mapping; archive is incomplete.')
        if kind == '5k':
            manifest = json.loads(old.read('manifest.json'))
            names = manifest['class_names']
            for split, c in counts.items():
                manifest['splits'][split]['pixels_by_class'] = {n: int(c[k]) for k, n in enumerate(names)}
                manifest['splits'][split]['ignore_pixels'] = int(c[IGNORE])
                manifest['splits'][split].pop('images_by_class', None)
            manifest['label_mapping'] = {
                'version': 2,
                'road': [l['name'] for k, l in enumerate(json.loads(raw.read('config_v2.0.json'))['labels'])
                         if NEW[k] == ROAD],
                'ignore_surfaces': [n for n, t in DECISION.items() if t == IGNORE],
                'note': 'v2: lane markings, crosswalks, manholes and road-like lanes count as road, as in BDD100K/Cityscapes.',
            }
            new.writestr('manifest.json', json.dumps(manifest))
    print(f'{new_path.name}: {sum(1 for n in old.namelist() if "/masks/" in n)} masks, all reproduced by the old '
          f'mapping; {changed} changed by the new one.')
    for split, c in counts.items():
        valid = c[:5].sum()
        print(f'  {split}: road {100 * c[0] / valid:.2f}%  other {100 * c[4] / valid:.2f}%  ignore {100 * c[IGNORE] / c.sum():.2f}%')


if __name__ == '__main__':
    main()

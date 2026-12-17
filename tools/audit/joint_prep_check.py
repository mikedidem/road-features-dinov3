"""Run finetune_joint.ipynb's data preparation cell locally on the real archives and check the result."""
from pathlib import Path as _P
import os as _os
ROOT = str(_P(__file__).resolve().parents[2])  # the dinov3_stack folder
DATA = _os.environ.get('DATA_ROOT', str(_P(ROOT).parent))  # where the dataset zips live

import sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, ROOT)
from src.img_seg.street_scene import combine_splits, extract_dataset, load_pairs, check_pairs

if __name__ == '__main__':
    root = Path(sys.argv[1])
    DATASETS = ('bdd100k', 'mapillary_vistas_v2')
    sources = {name: extract_dataset(Path(DATA + '/street_scene_5k') / f'{name}_5k.zip', root / name)
               for name in DATASETS}
    data = root / 'joint'
    combine_splits({n: f / 'train' for n, f in sources.items()}, data / 'train')
    combine_splits({n: f / 'val' for n, f in sources.items()}, data / 'val', count_per_split=250)
    for split, expected in (('train', 10000), ('val', 500)):
        pairs = load_pairs(data / split)
        check_pairs(pairs, expected, sample=40)
        by_source = {n: sum(p.image.name.startswith(n + '_') for p in pairs) for n in DATASETS}
        print(f'{split}: {len(pairs)} pairs OK, by dataset {by_source}')
    # the Mapillary half must carry the NEW labels: compare a few masks with the rebuilt archive's
    import zipfile, io
    z = zipfile.ZipFile(DATA + '/street_scene_5k/mapillary_vistas_v2_5k.zip')
    old = zipfile.ZipFile('D:/datasets/street_scene_roadv1_backup/mapillary_vistas_v2_5k_roadv1.zip')
    same_new = diff_old = 0
    for p in [p for p in load_pairs(data / 'train') if p.image.name.startswith('mapillary_vistas_v2_')][:200]:
        i = p.mask.name[len('mapillary_vistas_v2_'):]
        m = np.array(Image.open(p.mask))
        same_new += np.array_equal(m, np.array(Image.open(io.BytesIO(z.read(f'train/masks/{i}')))))
        diff_old += not np.array_equal(m, np.array(Image.open(io.BytesIO(old.read(f'train/masks/{i}')))))
    print(f'Mapillary train masks: 200/200 checked; equal to new archive: {same_new}; differ from old: {diff_old}')

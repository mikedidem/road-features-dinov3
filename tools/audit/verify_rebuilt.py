from pathlib import Path as _P
import os as _os
ROOT = str(_P(__file__).resolve().parents[2])  # the dinov3_stack folder
DATA = _os.environ.get('DATA_ROOT', str(_P(ROOT).parent))  # where the dataset zips live

import sys, json
from pathlib import Path
sys.path.insert(0, ROOT)
from src.img_seg.street_scene import extract_dataset, load_pairs, check_pairs, prepare_test_set

if __name__ == '__main__':
    S = Path(sys.argv[1])
    out = S / 'check5k'
    for split, n in (('train', 5000), ('val', 2000)):
        check_pairs(load_pairs(out / split), n)
    print('5k: extract + check_pairs OK;', json.loads((out / 'manifest.json').read_text())['label_mapping']['ignore_surfaces'])
    pairs = prepare_test_set(S / 'rebuilt/mapillary_vistas_v2_test.zip', S / 'checktest' / 'mapillary_vistas_v2', workers=6)
    check_pairs(pairs, 2000)
    print('test: prepare_test_set + check_pairs OK')

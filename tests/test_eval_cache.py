"""The evaluation caches must never reuse results computed on different inputs."""
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.img_seg.evaluation import ResultsStore, fingerprint  # noqa: E402
from src.img_seg.street_scene import ImageMaskPair, prepare_test_set  # noqa: E402

def _png(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format='PNG')
    return buffer.getvalue()

def _archive(path, ids, size=32):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, 'w') as zip_file:
        for stem in ids:
            zip_file.writestr(f'test/images/{stem}.png', _png(np.zeros((size, size, 3), np.uint8)))
            zip_file.writestr(f'test/masks/{stem}.png', _png(np.zeros((size, size), np.uint8)))
    return path

def test_prepare_test_set_rebuilds_when_inputs_change(tmp_path):
    out = tmp_path / 'work' / 'prepared'
    first = _archive(tmp_path / 'src' / 'a.zip', ['x', 'y'])
    assert len(prepare_test_set(first, out, max_side=64, workers=1)) == 2
    # same inputs: reused
    assert len(prepare_test_set(first, out, max_side=64, workers=1)) == 2
    # different resize setting: rebuilt at the new size
    pairs = prepare_test_set(first, out, max_side=16, workers=1)
    assert Image.open(pairs[0].image).size == (16, 16)
    # different archive: rebuilt with its ids, nothing left over from the old one
    second = _archive(tmp_path / 'src' / 'b.zip', ['z'])
    pairs = prepare_test_set(second, out, max_side=16, workers=1)
    assert [p.image.stem for p in pairs] == ['z']

def test_results_store_ignores_results_from_other_inputs(tmp_path):
    pairs_a = [ImageMaskPair(Path('a.jpg'), Path('a.png'))]
    pairs_b = [ImageMaskPair(Path('b.jpg'), Path('b.png'))]
    fp_a, fp_b = fingerprint(pairs_a, 'model.pt', 100), fingerprint(pairs_b, 'model.pt', 100)
    assert fp_a != fp_b and fp_a == fingerprint(pairs_a, 'model.pt', 100)
    assert fingerprint(pairs_a, 'model.pt', 101) != fp_a  # a changed model file changes it too

    store = ResultsStore(tmp_path / 'results.json')
    store._results[store._key('m', 'bdd')] = {'model': 'm', 'test_set': 'bdd', 'inputs': fp_a, 'miou': 0.5}
    assert store.get('m', 'bdd', fp_a)['miou'] == 0.5
    assert store.get('m', 'bdd', fp_b) is None

    store._results[store._key('legacy', 'bdd')] = {'model': 'legacy', 'test_set': 'bdd', 'miou': 0.4}
    assert store.get('legacy', 'bdd', fp_a) is None  # no recorded inputs: not trusted


def test_fingerprint_sees_relabelled_masks(tmp_path):
    mask = tmp_path / 'x.png'
    mask.write_bytes(b'labels v1')
    pairs = [ImageMaskPair(tmp_path / 'x.jpg', mask)]
    before = fingerprint(pairs)
    mask.write_bytes(b'labels v2')  # same file name, new labels
    assert fingerprint(pairs) != before

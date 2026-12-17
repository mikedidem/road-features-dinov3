"""Runs every code cell of generated notebooks (except Colab setup) on this machine, with
LightlyTrain and the data replaced by small stand-ins. Checks the cells fit together, the
saved results, and that a rerun skips finished work.

    python tests/dry_run_notebooks.py        (from dinov3_stack/; CPU is enough)
"""
import io
import json
import shutil
import subprocess
import sys
import tempfile
import types
import zipfile
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image
from torch import nn

matplotlib.use('Agg')
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / 'tools'))
import build_notebooks  # noqa: E402

OURS = ['road', 'pole', 'traffic sign', 'traffic light', 'other']
CITYSCAPES = {7: 'road', 17: 'pole', 19: 'traffic light', 20: 'traffic sign', 26: 'car'}


# --------------------------------------------------------------------------- toy data

def encode(array, image_format):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, image_format)
    return buffer.getvalue()


def add_pairs(archive, prefix, count, size, rng):
    width, height = size
    for index in range(count):
        stem = f'{prefix.replace("/", "_")}{index}'
        archive.writestr(f'{prefix}/images/{stem}.jpg',
                         encode(rng.integers(0, 255, (height, width, 3), dtype=np.uint8), 'JPEG'))
        archive.writestr(f'{prefix}/masks/{stem}.png',
                         encode(rng.choice([0, 1, 2, 3, 4, 255], (height, width)).astype(np.uint8), 'PNG'))


def make_archives(root):
    rng = np.random.default_rng(0)
    (root / 'street_scene_5k').mkdir()
    (root / 'street_scene_test').mkdir()
    for dataset in ('bdd100k', 'mapillary_vistas_v2'):
        with zipfile.ZipFile(root / 'street_scene_5k' / f'{dataset}_5k.zip', 'w') as archive:
            archive.writestr('manifest.json', json.dumps({'class_names': OURS, 'ignore_index': 255}))
            add_pairs(archive, 'train', 12, (64, 48), rng)
            add_pairs(archive, 'val', 20, (64, 48), rng)
        with zipfile.ZipFile(root / 'street_scene_test' / f'{dataset}_test.zip', 'w') as archive:
            add_pairs(archive, 'test', 9, (2048, 1536), rng)


# --------------------------------------------------------------------------- stand-in model

class FakeLightlyModel(nn.Module):
    """A LightlyTrain EoMT stand-in: real weights (for merging), and predictions read from
    the ground-truth mask (so a correct pipeline scores mIoU 1.0)."""

    def __init__(self, source):
        super().__init__()
        torch.manual_seed(len(str(source)))
        published = 'dinov3/' in str(source)
        self.classes = CITYSCAPES if published else {i: {'name': n} for i, n in enumerate(OURS)}
        ours_to_model = {0: 7, 1: 17, 2: 20, 3: 19, 4: 26} if published else {i: i for i in range(5)}
        self.ours_to_model = ours_to_model | {255: ours_to_model[4]}
        self.backbone = nn.Linear(8, 8)
        self.class_head = nn.Linear(8, len(self.classes) + 1)
        self.register_buffer('steps', torch.tensor(3))

    def _model_ids(self, path):
        path = Path(path)
        mask = np.array(Image.open(path.parent.parent / 'masks' / f'{path.stem}.png'))
        return torch.from_numpy(np.vectorize(self.ours_to_model.get)(mask))

    def predict(self, path):
        return self._model_ids(path)

    # The inference steps lightly_class_scores calls:
    def preprocess_image(self, path):
        ids = self._model_ids(path)
        height, width = ids.shape
        self._pending = ids
        return torch.zeros(3, height, width), {'origins': [(0, 0, width, False)], 'num_crops': 1,
                                               'resized_h': height, 'resized_w': width,
                                               'orig_h': height, 'orig_w': width}

    def preprocess_batch(self, batch):
        return torch.stack(batch)

    def forward_backend(self, crops):
        return 'mask logits', 'class logits'

    def to_per_pixel_logits_semantic(self, mask_logits, class_logits):
        internal = {key: index for index, key in enumerate(self.classes)}
        ids = self._pending.apply_(internal.get)
        one_hot = torch.nn.functional.one_hot(ids.long(), len(self.classes) + 1)
        return one_hot.permute(2, 0, 1).float()[None]

    def untile(self, crop_logits, origins, image_sizes):
        return [crop_logits[0]]


# --------------------------------------------------------------------------- running cells

def code_cells(notebook):
    return [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code']


def run_notebook(name, tmp, project, replacements=()):
    print(f'\n######## {name}')
    env = {'__name__': '__main__', 'sys': sys, 'Path': Path, 'shutil': shutil, 'torch': torch,
           'project': project}
    for cell in code_cells(build_notebooks.NOTEBOOKS[name])[1:]:   # skip the Colab setup cell
        cell = cell.replace("Path('/content", f"Path(r'{tmp}' + '/content")
        for old, new in replacements:
            cell = cell.replace(old, new)
        exec(cell, env)
    return env


def exported(project, dataset):
    path = project / 'outputs' / f'lightly_eomt_vits16_cityscapes_ft_{dataset}_3000steps_bs8' / 'exported_models' / 'exported_last.pt'
    path.parent.mkdir(parents=True)
    path.write_text('stand-in model')


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        project = tmp / 'dinov3_stack'
        (project / 'outputs').mkdir(parents=True)
        make_archives(tmp)
        for dataset in ('bdd100k', 'mapillary_vistas_v2'):
            exported(project, dataset)
        real_run = subprocess.run

        def run_except_pip(command, *args, **kwargs):              # skip pip installs only
            if isinstance(command, (list, tuple)) and 'pip' in command:
                return None
            return real_run(command, *args, **kwargs)

        subprocess.run = run_except_pip
        sys.modules['lightly_train'] = types.SimpleNamespace(
            load_model=lambda source, device: FakeLightlyModel(source))
        torch.cuda.empty_cache = lambda: None

        small = [("{'mapillary_vistas_v2': 2000, 'bdd100k': 1913}", "{'mapillary_vistas_v2': 9, 'bdd100k': 9}"),
                 ('VAL_IMAGES = 300', 'VAL_IMAGES = 6'),
                 ('best_class_weights(cache)', "best_class_weights(cache, device='cpu')"),
                 ("best_class_weights(cache, levels=(0.5,))", "best_class_weights(cache, levels=(0.5,), device='cpu')")]
        env = run_notebook('ensemble_merge.ipynb', tmp, project, small)
        sweep = json.loads((project / 'outputs' / 'merge_sweep.json').read_text())
        assert len(sweep) == 2 * (11 + 5), len(sweep)                # every setting on both val subsets
        assert all(entry['images'] == 6 for entry in sweep.values())
        assert (project / 'outputs' / 'merge_sweep.png').is_file()
        weights = json.loads((project / 'outputs' / 'ensemble_weights.json').read_text())
        assert np.allclose(np.sum(weights['weights'], axis=0), 1)
        results = json.loads((project / 'outputs' / 'test_results.json').read_text())
        assert len(results) == 4 * 2 and all(r['miou'] == 1.0 for r in results.values()), list(results)
        assert env['best_linear'].startswith('Linear merge, alpha=')

        before = {path: path.stat().st_mtime for path in (project / 'outputs').glob('*.json')}
        run_notebook('ensemble_merge.ipynb', tmp, project, small)   # rerun: nothing new is scored
        assert all(path.stat().st_mtime == mtime for path, mtime in before.items())
    print('\nDRY RUN OF ensemble_merge.ipynb PASSED (first run scores everything; rerun reuses it)')


if __name__ == '__main__':
    main()

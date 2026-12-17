"""Score frozen models against the ORIGINAL dataset labels, per image.

For every (model, dataset, image) it stores a confusion table: raw source label (0-255:
Mapillary v2.0 class id, or BDD100K train id) x predicted class of ours (0-4). Any label
mapping can then be scored offline without running the models again, and per-image tables
allow bootstrap confidence intervals.

Images and masks are resized like ``street_scene.prepare_test_set``: longer side capped at
1024, bilinear for images (saved as JPEG quality 95), nearest-neighbour for masks.

    python raw_rescore.py <cache dir> [--limit N] [--models a,b] [--datasets a,b]

Resumable: results are saved every 100 images and finished images are skipped.
"""
from pathlib import Path as _P
import os as _os
ROOT = str(_P(__file__).resolve().parents[2])  # the repository root
DATA = _os.environ.get('DATA_ROOT', str(_P(ROOT).parent))  # where the dataset zips live
RAW = _os.environ.get('RAW_DATA_ROOT', DATA + '/raw')  # the original BDD100K and Mapillary downloads

import argparse
import io
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT = Path(ROOT)
sys.path.insert(0, str(PROJECT))
from src.img_seg.evaluation import class_lookup  # noqa: E402

MAX_SIDE = 1024
MAPILLARY = RAW + '/mappilary v2.0.zip'
BDD_SEG, BDD_IMG = RAW + '/bdd100k_seg_maps.zip', RAW + '/bdd100k_images_10k.zip'
TESTS = Path(DATA + '/street_scene_test')
RUNS = PROJECT / 'outputs'
MODELS = {
    'zeroshot': 'dinov3/vits16-eomt-cityscapes',
    'bdd': RUNS / 'lightly_eomt_vits16_cityscapes_ft_bdd100k_3000steps_bs8/exported_models/exported_last.pt',
    'mapillary': RUNS / 'roadv1/lightly_eomt_vits16_cityscapes_ft_mapillary_vistas_v2_3000steps_bs8/exported_models/exported_last.pt',
    'mapillary2': RUNS / 'lightly_eomt_vits16_cityscapes_ft_mapillary_vistas_v2_3000steps_bs8/exported_models/exported_last.pt',
    'joint': RUNS / 'lightly_eomt_vits16_cityscapes_ft_joint_6000steps_bs8/exported_models/exported_last.pt',
}


def test_ids(archive):
    with zipfile.ZipFile(archive) as z:
        return sorted(Path(n).stem for n in z.namelist() if n.startswith('test/masks/') and n.endswith('.png'))


def datasets():
    """name -> (image zip, mask zip, [(id, image member, mask member)])"""
    with zipfile.ZipFile(BDD_SEG) as z:
        bdd_val = sorted(Path(n).name[:-len('_train_id.png')] for n in z.namelist()
                         if n.startswith('labels/val/') and n.endswith('.png'))
    with zipfile.ZipFile(MAPILLARY) as z:
        map_val = sorted(Path(n).stem for n in z.namelist()
                         if n.startswith('validation/v2.0/labels/') and n.endswith('.png'))
    bdd = lambda split, ids: [(i, f'10k/{split}/{i}.jpg', f'labels/{split}/{i}_train_id.png') for i in ids]
    mapi = lambda split, ids: [(i, f'{split}/images/{i}.jpg', f'{split}/v2.0/labels/{i}.png') for i in ids]
    return {
        'bdd_test': (BDD_IMG, BDD_SEG, bdd('train', test_ids(TESTS / 'bdd100k_test.zip'))),
        'bdd_val': (BDD_IMG, BDD_SEG, bdd('val', bdd_val)),
        'map_val': (MAPILLARY, MAPILLARY, mapi('validation', map_val)),
        'map_test': (MAPILLARY, MAPILLARY, mapi('training', test_ids(TESTS / 'mapillary_vistas_v2_test.zip'))),
    }


def cached_pair(cache, name, image_zip, mask_zip, item):
    """Resized image path and raw-id mask array; None if image and mask sizes differ."""
    i, image_member, mask_member = item
    image_path = cache / 'data' / name / 'images' / f'{i}.jpg'
    mask_path = cache / 'data' / name / 'masks' / f'{i}.png'
    if not mask_path.is_file():
        image = Image.open(io.BytesIO(image_zip.read(image_member))).convert('RGB')
        mask = Image.open(io.BytesIO(mask_zip.read(mask_member)))
        mask.load()
        if image.size != mask.size:
            return None
        scale = MAX_SIDE / max(image.size)
        if scale < 1:
            size = (round(image.width * scale), round(image.height * scale))
            image, mask = image.resize(size, Image.BILINEAR), mask.resize(size, Image.NEAREST)
        image_path.parent.mkdir(parents=True, exist_ok=True)
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(image_path, quality=95)
        Image.fromarray(np.asarray(mask, dtype=np.uint8)).save(mask_path)
    return image_path, np.array(Image.open(mask_path), dtype=np.int64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('cache', type=Path)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--models', default=','.join(MODELS))
    parser.add_argument('--datasets', default='bdd_test,bdd_val,map_val,map_test')
    args = parser.parse_args()

    import torch
    import lightly_train

    all_sets = datasets()
    for model_name in args.models.split(','):
        model = lightly_train.load_model(str(MODELS[model_name]), device='cuda')
        model.eval()
        lookup = class_lookup(model.classes)
        print(f'{model_name}: classes {model.classes} -> ours {lookup.tolist()}', flush=True)
        for name in args.datasets.split(','):
            image_zip_path, mask_zip_path, items = all_sets[name]
            items = items[:args.limit]
            out = args.cache / 'scores' / f'{model_name}__{name}{"_smoke" if args.limit else ""}.npz'
            out.parent.mkdir(parents=True, exist_ok=True)
            done = dict(np.load(out)) if out.is_file() else {}
            ids = list(done.get('ids', []))
            tables = list(done.get('tables', []))
            seconds = list(done.get('seconds', []))
            skipped = list(done.get('skipped', []))
            finished = set(ids) | set(skipped)
            pred_dir = args.cache / 'pred' / model_name / name
            pred_dir.mkdir(parents=True, exist_ok=True)
            image_zip, mask_zip = zipfile.ZipFile(image_zip_path), zipfile.ZipFile(mask_zip_path)
            start = time.time()

            def save():
                np.savez(out, ids=np.array(ids), tables=np.array(tables, dtype=np.int32).reshape(-1, 256, 5),
                         seconds=np.array(seconds), skipped=np.array(skipped))

            for k, item in enumerate(items, 1):
                if item[0] in finished:
                    continue
                pair = cached_pair(args.cache, name, image_zip, mask_zip, item)
                if pair is None:
                    skipped.append(item[0])
                    continue
                image_path, raw = pair
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.inference_mode():
                    prediction = model.predict(str(image_path)).cpu().numpy()
                torch.cuda.synchronize()
                seconds.append(time.perf_counter() - t0)
                ours = lookup[prediction]
                if ours.shape != raw.shape:
                    raise ValueError(f'{item[0]}: prediction {ours.shape} but mask {raw.shape}')
                tables.append(np.bincount((raw * 5 + ours).ravel(), minlength=256 * 5).reshape(256, 5))
                ids.append(item[0])
                Image.fromarray(ours.astype(np.uint8)).save(pred_dir / f'{item[0]}.png')
                if len(ids) % 100 == 0:
                    save()
                    rate = (time.time() - start) / max(1, k - len(finished))
                    print(f'  {model_name} {name}: {k}/{len(items)} ({rate:.2f} s/image)', flush=True)
            save()
            print(f'{model_name} {name}: {len(ids)} scored, {len(skipped)} skipped (size mismatch) -> {out.name}',
                  flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()

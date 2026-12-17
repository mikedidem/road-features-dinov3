"""The street-scene datasets: classes, archives, and image/mask pairs.

Two kinds of archive, one per dataset (``bdd100k``, ``mapillary_vistas_v2``):

* ``street_scene_5k/<dataset>_5k.zip``: ``train/`` and ``val/`` folders of ``images/`` and
  ``masks/``, longer side already resized to 1024 pixels, plus a ``manifest.json``.
* ``street_scene_test/<dataset>_test.zip``: the held-out test set, ``test/images`` and
  ``test/masks`` at camera resolution. :func:`prepare_test_set` resizes it like the 5k
  sets: bilinear for images, nearest-neighbour for masks (so every mask value stays a
  valid class id). Its image ids do not overlap the 5k sets.

Mask values: 0-4 are :data:`CLASS_NAMES`, 255 is "ignore".
"""
from __future__ import annotations

import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image

CLASS_NAMES = ('road', 'pole', 'traffic sign', 'traffic light', 'other')
IGNORE_INDEX = 255
VALID_MASK_VALUES = frozenset(range(len(CLASS_NAMES))) | {IGNORE_INDEX}
MAX_SIDE = 1024

_TEST_IMAGES = 'test/images/'
_TEST_MASKS = 'test/masks/'
_PREPARED_MARKER = '.prepared'


@dataclass(frozen=True)
class ImageMaskPair:
    image: Path
    mask: Path


def extract_dataset(archive: Path, out_dir: Path) -> Path:
    """Extract a 5k train/val archive to ``out_dir`` once, checking its class mapping."""
    out_dir = Path(out_dir)
    if not (out_dir / 'val' / 'masks').is_dir():
        print(f'Extracting {Path(archive).name} to {out_dir} ...', flush=True)
        with ZipFile(archive) as zip_file:
            manifest = json.loads(zip_file.read('manifest.json'))
            if tuple(manifest['class_names']) != CLASS_NAMES or manifest['ignore_index'] != IGNORE_INDEX:
                raise ValueError(f'{Path(archive).name} uses a different class mapping: {manifest["class_names"]}')
            zip_file.extractall(out_dir)
    return out_dir


def load_pairs(split_dir: Path) -> list[ImageMaskPair]:
    """Pairs in ``split_dir/images`` and ``split_dir/masks``, sorted by id."""
    split_dir = Path(split_dir)
    return [ImageMaskPair(image, split_dir / 'masks' / f'{image.stem}.png')
            for image in sorted((split_dir / 'images').iterdir())]


def copy_subset(split_dir: Path, out_dir: Path, count: int) -> Path:
    """A fresh copy of the first ``count`` pairs of a split (for smoke tests)."""
    out_dir = Path(out_dir)
    shutil.rmtree(out_dir, ignore_errors=True)
    (out_dir / 'images').mkdir(parents=True)
    (out_dir / 'masks').mkdir(parents=True)
    for pair in load_pairs(split_dir)[:count]:
        shutil.copy(pair.image, out_dir / 'images')
        shutil.copy(pair.mask, out_dir / 'masks')
    return out_dir


def combine_splits(splits: dict[str, Path], out_dir: Path, count_per_split: int | None = None) -> Path:
    """One split made from several (for joint training), built once.

    Each file name gets its source name as a prefix (``bdd100k_<id>.jpg``), so ids from
    different datasets cannot collide. ``count_per_split`` keeps only the first pairs of
    each split, so every dataset is equally represented in a small validation set.
    """
    out_dir = Path(out_dir)
    plan = {name: len(load_pairs(split)[:count_per_split]) for name, split in splits.items()}
    marker = out_dir / '.combined.json'
    if marker.is_file() and json.loads(marker.read_text()) == plan:
        return out_dir
    shutil.rmtree(out_dir, ignore_errors=True)
    (out_dir / 'images').mkdir(parents=True)
    (out_dir / 'masks').mkdir(parents=True)
    for name, split in splits.items():
        for pair in load_pairs(split)[:count_per_split]:
            shutil.copy(pair.image, out_dir / 'images' / f'{name}_{pair.image.name}')
            shutil.copy(pair.mask, out_dir / 'masks' / f'{name}_{pair.mask.name}')
    marker.write_text(json.dumps(plan))
    return out_dir


def prepare_test_set(archive: Path, out_dir: Path, max_side: int = MAX_SIDE,
                     workers: int | None = None) -> list[ImageMaskPair]:
    """Extract and resize a test archive into ``out_dir/images`` and ``out_dir/masks``.

    Runs once per input: a marker file records the archive (name and size) and ``max_side``,
    and later calls with the same inputs return the prepared pairs immediately. If the archive
    or the resize setting changed, the folder is rebuilt instead of silently reused.
    The archive is first copied next to ``out_dir``, because random reads over a network
    drive (e.g. Google Drive in Colab) are slow.
    """
    out_dir = Path(out_dir)
    archive = Path(archive)
    plan = json.dumps({'archive': archive.name, 'bytes': archive.stat().st_size, 'max_side': max_side},
                      sort_keys=True)
    marker = out_dir / _PREPARED_MARKER
    if marker.is_file() and marker.read_text().strip() != plan:
        shutil.rmtree(out_dir)  # prepared from a different archive or resize setting
    if not marker.is_file():
        local_archive = _copy_if_needed(archive, out_dir.parent)
        members = _test_members(local_archive)
        (out_dir / 'images').mkdir(parents=True, exist_ok=True)
        (out_dir / 'masks').mkdir(parents=True, exist_ok=True)
        jobs = [(local_archive, image, mask, out_dir, max_side) for image, mask in members]
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(_resize_pair, *zip(*jobs), chunksize=8))  # list() re-raises worker errors
        marker.write_text(plan)
    return load_pairs(out_dir)


def check_pairs(pairs: list[ImageMaskPair], expected_count: int, max_side: int = MAX_SIDE,
                sample: int = 20) -> None:
    """Raise if a set of pairs is incomplete or malformed.

    Every pair must have a mask. A sample of pairs is opened to check that image and mask
    sizes agree, the longer side is at most ``max_side``, and masks hold only valid values.
    """
    if len(pairs) != expected_count:
        raise ValueError(f'Expected {expected_count} pairs, found {len(pairs)}.')
    missing = [pair.mask.name for pair in pairs if not pair.mask.is_file()]
    if missing:
        raise ValueError(f'{len(missing)} masks are missing, e.g. {missing[:3]}.')

    for pair in pairs[::max(1, len(pairs) // sample)]:
        with Image.open(pair.image) as image:
            image_size = image.size
        mask = np.array(Image.open(pair.mask))
        mask_size = (mask.shape[1], mask.shape[0])
        if image_size != mask_size:
            raise ValueError(f'{pair.image.name}: image {image_size} but mask {mask_size}.')
        if max(image_size) > max_side:
            raise ValueError(f'{pair.image.name}: {image_size} is larger than {max_side}.')
        unexpected = set(np.unique(mask).tolist()) - VALID_MASK_VALUES
        if unexpected:
            raise ValueError(f'{pair.mask.name}: unexpected mask values {sorted(unexpected)}.')


def _copy_if_needed(archive: Path, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    local = folder / archive.name
    if not local.is_file() or local.stat().st_size != archive.stat().st_size:
        print(f'Copying {archive.name} to {folder} ...', flush=True)
        shutil.copy(archive, local)
    return local


def _test_members(archive: Path) -> list[tuple[str, str]]:
    """(image member, mask member) for every id, checking that each image has a mask."""
    with ZipFile(archive) as zip_file:
        names = zip_file.namelist()
    images = {PurePosixPath(n).stem: n for n in names if n.startswith(_TEST_IMAGES) and not n.endswith('/')}
    masks = {PurePosixPath(n).stem: n for n in names if n.startswith(_TEST_MASKS) and n.endswith('.png')}
    if images.keys() != masks.keys():
        unmatched = sorted(images.keys() ^ masks.keys())
        raise ValueError(f'{archive.name}: {len(unmatched)} ids lack an image or a mask, e.g. {unmatched[:3]}.')
    return [(images[stem], masks[stem]) for stem in sorted(images)]


def _resize_pair(archive: Path, image_member: str, mask_member: str, out_dir: Path, max_side: int) -> None:
    with ZipFile(archive) as zip_file:
        image = Image.open(zip_file.open(image_member)).convert('RGB')
        mask = Image.open(zip_file.open(mask_member))
        mask.load()
    if image.size != mask.size:
        raise ValueError(f'{image_member}: image {image.size} but mask {mask.size}.')

    scale = max_side / max(image.size)
    if scale < 1:
        size = (round(image.width * scale), round(image.height * scale))
        image = image.resize(size, Image.BILINEAR)
        mask = mask.resize(size, Image.NEAREST)

    stem = PurePosixPath(image_member).stem
    image.save(out_dir / 'images' / f'{stem}.jpg', quality=95)
    mask.save(out_dir / 'masks' / f'{stem}.png')

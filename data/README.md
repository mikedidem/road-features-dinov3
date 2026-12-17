# Data

The datasets are not redistributed here: BDD100K and Mapillary Vistas are available from their
official websites under their own licences. This folder records exactly which images were used
and how they were prepared, so that every reported number refers to a defined set of images.

## Contents

| File | What it is |
|---|---|
| `splits/<dataset>_train.txt`, `_val.txt`, `_test.txt` | The image ids of every split: 5,000 / 998 / 1,913 for BDD100K and 5,000 / 2,000 / 2,000 for Mapillary Vistas v2.0. Train, validation and test ids are disjoint for both datasets. |
| `splits/<dataset>_5k_manifest.json` | The manifest stored inside each training archive: sampling rule and seed (42), maximum image side (1024 px), class names, the Mapillary label mapping (version 2), per-class pixel counts, and the image pairs excluded because image and mask sizes disagreed. |

The BDD100K test ids include the 36 images whose official masks are corrupted
(the BDD100K test ids in `tools/audit/bdd_bigthings.json`, which also lists flagged training
and validation masks); the report scores BDD100K both with and without them.

## Archive layout

The notebooks and tools read zip archives with this layout:

```
street_scene_5k/<dataset>_5k.zip      train/images, train/masks, val/images, val/masks, manifest.json
street_scene_test/<dataset>_test.zip  test/images, test/masks
```

Masks hold one class id per pixel: 0 road, 1 pole, 2 traffic sign, 3 traffic light, 4 other,
255 ignore. Images and masks are resized so that the longer side is at most 1024 px (bilinear for
images, nearest-neighbour for masks).

## Rebuilding the archives

- `notebooks/prepare_street_scene_dataset.ipynb` holds the sampling, label mapping and resizing
  code. It was developed on a smaller pilot bundle; the full archives follow the settings recorded
  in the manifests above.
- `tools/audit/rebuild_mapillary.py` converts Mapillary masks from label mapping version 1 to
  version 2 (lane markings and crosswalks count as road, as in BDD100K) and checks that nothing
  else changes.
- The audit tools read the original downloads from `RAW_DATA_ROOT` (default `DATA_ROOT/raw`):
  `bdd100k_images_10k.zip`, `bdd100k_seg_maps.zip` and the Mapillary Vistas v2.0 zip.
  `DATA_ROOT` defaults to the folder that contains this repository.

A rebuild that uses these id lists gives the same image sets as the reported experiments. A
single script that builds all four archives directly from the original downloads is listed under
future work in the report.

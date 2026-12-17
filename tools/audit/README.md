# Label audit, test scoring and error analysis

These scripts check the labels before trusting any score, score the frozen models on the
held-out test sets with bootstrap intervals, and break the errors down by object size and type.
Report sections 2, 5 and 6 describe the results.

| Step | Script | What it does |
|---|---|---|
| 1 | `bdd_audit.py` | Checks the BDD100K test archive against the original release and compares test with official val |
| 2 | `bdd_align.py` | Measures how well each BDD mask describes its own image (catches masks paired with the wrong image) |
| 3 | `bdd_corrupt.py`, `bdd_bigthings.py` | Flag physically implausible masks: road in the sky, or a pole covering half the frame. Output: `bdd_bigthings.json`, `flagged_*.txt` |
| 4 | `rebuild_mapillary.py`, `verify_rebuilt.py` | Rebuild the Mapillary archives with the corrected lane-marking mapping, proving byte-for-byte that only the mapping changed |
| 5 | `raw_rescore.py` | Runs each frozen model once and caches per-image confusion tables against the *original* labels, so any label mapping can be rescored offline |
| 6 | `analyze.py`, `bdd_rescore_clean.py` | Score from the cache: per-model mIoU, paired bootstrap intervals, with and without the flagged masks |
| 7 | `final_test.py` | The final test table used in the report |
| 8 | `error_analysis.py`, `error_report.py`, `error_figures.py` | Per-object recall by size, false alarms, confusions, day vs night; figures |
| — | `corrupt_examples.py` | The figure of corrupted BDD masks |
| — | `object_widths.py` | Object widths per class in a training archive (report section 1) |

Each script's docstring gives its exact command line. Prepared archives are read from `DATA_ROOT`
(default: the folder that contains the repository) and the original downloads from
`RAW_DATA_ROOT` (default: `DATA_ROOT/raw`); see [`data/README.md`](../../data/README.md).

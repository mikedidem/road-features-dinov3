"""Score segmentation models on a test set with one shared metric, and compare them.

Any model can be scored: it only needs a ``predict(image_path) -> (H, W) class-id array``
function. Models trained with other label sets (e.g. the 19 Cityscapes classes) are mapped
to our five classes by class name with :func:`class_lookup`.

Scores use :class:`src.img_seg.metrics.IOUEval`: one confusion matrix over the whole test
set, at the mask's resolution, with ignore pixels (255) excluded.
"""
from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.img_seg.metrics import IOUEval
from src.img_seg.street_scene import CLASS_NAMES, IGNORE_INDEX, ImageMaskPair

OTHER = CLASS_NAMES.index('other')
SHORT_NAMES = ('road', 'pole', 'sign', 'light', 'other')

Predictor = Callable[[Path], np.ndarray]


@dataclass(frozen=True)
class Score:
    images: int
    miou: float
    pixel_accuracy: float
    iou: dict[str, float]
    precision: dict[str, float]
    recall: dict[str, float]
    ms_per_image: float  # end-to-end wall time per image: reading it from disk, inference, scoring
    confusion_matrix: list[list[int]]  # [ground truth, prediction] pixel counts
    # Per image, in the same order: id and its own confusion matrix. The dataset-wide matrix is
    # their sum; they allow bootstrap confidence intervals and scores on subsets of images.
    image_ids: list[str] = field(default_factory=list)
    per_image_confusion: list[list[list[int]]] = field(default_factory=list)

    @classmethod
    def from_metric(cls, metric: IOUEval, images: int, seconds: float,
                    image_ids: Sequence[str] = (), per_image: Sequence[np.ndarray] = ()) -> Score:
        pixel_accuracy, recall, iou, miou = metric.getMetric()
        confusion = metric.confusion
        precision = np.diag(confusion) / np.maximum(confusion.sum(axis=0), 1)

        def per_class(values: np.ndarray) -> dict[str, float]:
            return dict(zip(CLASS_NAMES, map(float, values)))

        return cls(images=images, miou=float(miou), pixel_accuracy=float(pixel_accuracy),
                   iou=per_class(iou), precision=per_class(precision), recall=per_class(recall),
                   ms_per_image=1000 * seconds / images, confusion_matrix=confusion.tolist(),
                   image_ids=list(image_ids), per_image_confusion=[m.tolist() for m in per_image])


def class_lookup(model_classes: Mapping[int, object]) -> np.ndarray:
    """Array mapping each of a model's class ids to one of our class ids, by name.

    ``model_classes`` maps class id to a name, or to a dict with a ``'name'`` key (as
    LightlyTrain models do). Classes we do not use (car, sky, ...) map to 'other'.
    """
    names = {int(class_id): _class_name(value) for class_id, value in model_classes.items()}
    # Every class except 'other' must exist in the model; 'other' is everything else.
    missing = set(CLASS_NAMES[:OTHER]) - set(names.values())
    if missing:
        raise ValueError(f'The model has no class named {sorted(missing)}; its classes: {names}')

    lookup = np.full(max(names) + 1, OTHER, dtype=np.int64)
    for class_id, name in names.items():
        if name in CLASS_NAMES:
            lookup[class_id] = CLASS_NAMES.index(name)
    return lookup



def score(predict: Predictor, pairs: Sequence[ImageMaskPair], lookup: np.ndarray | None = None,
          progress_every: int = 500) -> Score:
    """Score ``predict`` on ``pairs``.

    ``lookup`` maps the predictor's class ids to ours; leave it out if they already match.
    """
    metric = IOUEval(len(CLASS_NAMES))
    classes = len(CLASS_NAMES)
    per_image = []
    _synchronize()
    start = time.perf_counter()
    for done, pair in enumerate(pairs, 1):
        prediction = np.asarray(predict(pair.image), dtype=np.int64)
        if lookup is not None:
            prediction = lookup[prediction]
        target = np.array(Image.open(pair.mask), dtype=np.int64)
        if prediction.shape != target.shape:
            raise ValueError(f'{pair.image.name}: prediction {prediction.shape} but mask {target.shape}.')
        metric.addBatch(torch.from_numpy(prediction), torch.from_numpy(target))
        valid = target != IGNORE_INDEX
        per_image.append(np.bincount(target[valid] * classes + prediction[valid],
                                     minlength=classes * classes).reshape(classes, classes))
        if progress_every and done % progress_every == 0:
            print(f'  {done}/{len(pairs)} images', flush=True)
    _synchronize()
    seconds = time.perf_counter() - start
    if not np.array_equal(sum(per_image), metric.confusion):  # the two bookkeepings must agree
        raise AssertionError('Per-image confusion matrices do not add up to the dataset-wide one.')
    return Score.from_metric(metric, len(pairs), seconds, [pair.image.stem for pair in pairs], per_image)


def fingerprint(pairs: Sequence[ImageMaskPair], *extra: object) -> str:
    """A short hash identifying an evaluation's inputs: each image's name and its mask's contents,
    plus anything in ``extra`` (for example checkpoint identity and settings). Stored with each
    result so that a result computed on different images, labels or models is never reused."""
    digest = hashlib.sha1()
    for pair in pairs:
        digest.update(pair.image.name.encode() + b'\n')
        if pair.mask.is_file():  # label content, so a relabelled mask under the same name counts as new
            digest.update(hashlib.sha1(pair.mask.read_bytes()).digest())
    for part in extra:
        digest.update(str(part).encode() + b'\n')
    return digest.hexdigest()[:16]


class ResultsStore:
    """Test results in one JSON file, keyed by (model, test set), saved after every change.

    Pass ``inputs`` (see :func:`fingerprint`) to ``put`` and ``get``: ``get`` then returns
    ``None`` for a stored result whose inputs differ or were never recorded, so it is
    recomputed rather than reused.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self._results = json.loads(self.path.read_text()) if self.path.is_file() else {}

    def get(self, model: str, test_set: str, inputs: str | None = None) -> dict | None:
        result = self._results.get(self._key(model, test_set))
        if result is not None and inputs is not None and result.get('inputs') != inputs:
            return None  # computed on different or unrecorded inputs: stale
        return result

    def put(self, model: str, test_set: str, result: Score, inputs: str | None = None,
            **details: object) -> None:
        self._results[self._key(model, test_set)] = {
            'model': model, 'test_set': test_set, 'inputs': inputs, **details, **asdict(result)}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._results, indent=2))

    def on(self, test_set: str) -> dict[str, dict]:
        """Every stored result on ``test_set``, by model name, in the order they were added."""
        return {result['model']: result for result in self._results.values()
                if result['test_set'] == test_set}

    @staticmethod
    def _key(model: str, test_set: str) -> str:
        return f'{model} | {test_set}'


def comparison_table(results: Mapping[str, Mapping], baseline: str | None = None) -> str:
    """Per-class IoU, mIoU, change in mIoU vs ``baseline`` and latency, one row per model.

    ``results`` maps a model name to a stored result (a dict as written by ResultsStore).
    """
    width = max(map(len, results), default=5) + 2
    header = (f'{"model":<{width}}' + ''.join(f'{name:>8}' for name in SHORT_NAMES)
              + f'{"mIoU":>8}{"change":>8}{"ms/img":>8}')
    lines = [header, '-' * len(header)]
    base = results.get(baseline)
    for model, result in results.items():
        change = '' if base is None or model == baseline else f'{result["miou"] - base["miou"]:+.3f}'
        lines.append(f'{model:<{width}}'
                     + ''.join(f'{result["iou"][name]:>8.3f}' for name in CLASS_NAMES)
                     + f'{result["miou"]:>8.3f}{change:>8}{result["ms_per_image"]:>8.0f}')
    return '\n'.join(lines)


def _class_name(value: object) -> str:
    name = value['name'] if isinstance(value, Mapping) else value
    return str(name).lower().strip()


def _synchronize() -> None:
    # GPU work is asynchronous; wait for it so the timing is real.
    if torch.cuda.is_available():
        torch.cuda.synchronize()

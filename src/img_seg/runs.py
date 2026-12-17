"""Launch training and evaluation from a notebook.

Every run happens in a subprocess whose output is streamed into the notebook. If a run
fails, e.g. CUDA out of memory, its GPU memory is released with the process, so the next
attempt (for example with a smaller batch) starts clean.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]

_OUT_OF_MEMORY = ('OutOfMemoryError', 'CUDA out of memory')


@dataclass
class RunResult:
    status: int
    log: str
    seconds: float
    # perf_counter() time of every output line that starts with a requested marker.
    marker_times: dict[str, list[float]] = field(default_factory=dict)

    @property
    def out_of_memory(self) -> bool:
        return any(text in self.log for text in _OUT_OF_MEMORY)

    def check(self) -> RunResult:
        """Raise if the run failed; return it otherwise, for chaining."""
        if self.status != 0:
            raise RuntimeError(f'The run failed with exit status {self.status}: see the log above.')
        return self


def run_streaming(args: Sequence[str], cwd: Path = PROJECT, env: dict[str, str] | None = None,
                  markers: Iterable[str] = ()) -> RunResult:
    """Run ``python <args>`` and print its output as it arrives. Never raises on failure."""
    command = [sys.executable, '-u', '-X', 'utf8', *map(str, args)]
    markers = tuple(markers)
    lines, marker_times = [], {marker: [] for marker in markers}
    start = time.perf_counter()
    with subprocess.Popen(command, cwd=cwd, env={**os.environ, **(env or {})},
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding='utf-8', errors='replace') as process:
        for line in process.stdout:
            print(line, end='', flush=True)
            lines.append(line)
            for marker in markers:
                if line.startswith(marker):
                    marker_times[marker].append(time.perf_counter())
        status = process.wait()
    return RunResult(status, ''.join(lines), time.perf_counter() - start, marker_times)


def first_that_fits(candidates: Iterable[int], attempt: Callable[[int], RunResult]) -> tuple[int, RunResult]:
    """Try ``attempt(candidate)`` in order until one does not run out of GPU memory.

    Order the candidates from fastest to most memory-friendly (e.g. batch 4, then 2).
    A failure other than out-of-memory stops immediately.
    """
    for candidate in candidates:
        result = attempt(candidate)
        if result.status == 0:
            return candidate, result
        if not result.out_of_memory:
            result.check()
        print(f'\n{candidate} does not fit in GPU memory; trying the next setting.\n', flush=True)
    raise RuntimeError('No setting fits in GPU memory.')


@dataclass(frozen=True)
class SegmentationTraining:
    """One run of train_segmentation.py: the DINOv3 backbone with our decoder heads.

    Defaults are the best frozen-backbone recipe (BDD100K mIoU 0.675). Setting
    ``lora_rank`` > 0 adds LoRA adapters to the backbone layers in ``lora_targets``.
    """
    train_dir: Path
    val_dir: Path
    out_name: str  # folder under outputs/
    epochs: int
    lr_drop_epoch: int  # learning rates drop 10x after this epoch
    image_size: tuple[int, int] = (1024, 576)  # width, height
    feature_extractor: str = 'multi'  # 'last' block, or 'multi' = blocks 3, 5, 7 and 11
    decoder: str = 'detail'
    loss: str = 'ce'
    lr: float = 1e-3
    batch: int = 16
    grad_accum: int = 1  # the batch is processed in grad_accum chunks
    amp: bool = False  # bfloat16 autocast
    lora_rank: int = 0
    lora_alpha: float | None = None
    lora_dropout: float = 0.1
    lora_lr: float = 5e-4
    lora_targets: tuple[str, ...] = ('attn.qkv',)
    model_name: str = 'dinov3_vits16'
    weights: str = 'dinov3_vits16_pretrain_lvd1689m-08c60483.pth'
    config: str = 'segmentation_configs/street_scene.yaml'

    @property
    def out_dir(self) -> Path:
        return PROJECT / 'outputs' / self.out_name

    def train_args(self) -> list[str]:
        args = [
            'train_segmentation.py',
            '--train-images', self.train_dir / 'images', '--train-masks', self.train_dir / 'masks',
            '--valid-images', self.val_dir / 'images', '--valid-masks', self.val_dir / 'masks',
            '--config', self.config, '--model-name', self.model_name, '--weights', self.weights,
            *self._model_args(),
            '--loss', self.loss, '--lr', self.lr, '--batch', self.batch, '--grad-accum', self.grad_accum,
            '--epochs', self.epochs, '--scheduler', '--scheduler-epochs', self.lr_drop_epoch,
            '--out-dir', self.out_name,
        ]
        if self.lora_rank:
            args += ['--lora-rank', self.lora_rank, '--lora-dropout', self.lora_dropout,
                     '--lora-lr', self.lora_lr, '--lora-targets', *self.lora_targets]
            if self.lora_alpha is not None:
                args += ['--lora-alpha', self.lora_alpha]
        if self.amp:
            args.append('--amp')
        return list(map(str, args))

    def evaluate_args(self, checkpoint: str, split_dir: Path) -> list[str]:
        """evaluate_segmentation.py on ``split_dir``, at each mask's native resolution."""
        return list(map(str, [
            'evaluate_segmentation.py', '--checkpoint', self.out_dir / checkpoint,
            '--images', split_dir / 'images', '--masks', split_dir / 'masks',
            '--config', self.config, '--model-name', self.model_name, '--weights', self.weights,
            *self._model_args(), '--mask-res', 'native',
        ]))

    def _model_args(self) -> list[object]:
        return ['--feature-extractor', self.feature_extractor, '--decoder', self.decoder,
                '--imgsz', *self.image_size]

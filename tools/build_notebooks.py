"""Writes the project's Colab notebooks. Cells stay short: the logic lives in src/img_seg/.

    python tools/build_notebooks.py <output folder> [notebook name ...]

Writes every notebook, or only the ones named. Each cell is compiled here first, so a
syntax error shows up now rather than in Colab.
"""
import json
import sys
from pathlib import Path

# --------------------------------------------------------------------------- shared cells

SETUP = """import sys
from pathlib import Path

import torch
from google.colab import drive

drive.mount('/content/drive')
project = Path('/content/drive/MyDrive/road-features/dinov3_stack')
if not (project / 'src' / 'img_seg' / 'runs.py').is_file():
    raise FileNotFoundError(f'Project code not found in {project}')
if not torch.cuda.is_available():
    raise RuntimeError('Select a GPU in Runtime > Change runtime type, then rerun this cell.')

sys.path.insert(0, str(project))
print('GPU:', torch.cuda.get_device_name(0))"""

INSTALL_LIGHTLY = """import subprocess

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'lightly-train==0.18.2'], check=True)
import lightly_train"""

# --------------------------------------------------------------------------- ensemble and merging

MERGE_INTRO = """# One model for both datasets: output ensemble vs merged weights

The BDD100K and Mapillary specialists were both fine-tuned from the same checkpoint
(`dinov3/vits16-eomt-cityscapes`). Three ways to combine them **without more training**:

| Method | What it does | Cost at inference | Paper |
|---|---|---|---|
| Output ensemble | Average the two models' per-pixel class probabilities, with a weight per class | 2 forward passes | Deep ensembles (Lakshminarayanan et al., NeurIPS 2017) |
| Linear merge | One model with weights `alpha * BDD + (1 - alpha) * Mapillary` | 1 forward pass | Model soups (Wortsman et al., ICML 2022); WiSE-FT (CVPR 2022) |
| TIES-Merging | Start from the shared checkpoint; add only the large, sign-consistent parts of what each fine-tune changed, times `lambda` | 1 forward pass | Yadav et al., NeurIPS 2023 |

Merging only works for models that share their starting point: fine-tuning from the same
pretrained weights keeps them in one basin of the loss landscape (Neyshabur et al.,
NeurIPS 2020). The combined models are compared with each specialist and with the
zero-shot Cityscapes model; no model is trained on the two datasets together.

**Protocol.** `alpha`, `lambda` and the ensemble weights are chosen on a fixed subset of
each **validation** set (mean mIoU over the two datasets). Only the chosen settings are
scored, once, on the **test** sets.

**Runtime > Change runtime type > GPU, then Runtime > Run all.** About 1.5 h in total;
every result is saved as it is computed, so a rerun continues where it stopped."""

MERGE_PREPARE = INSTALL_LIGHTLY + """
import json

import matplotlib.pyplot as plt

from src.img_seg.ensemble import (average_weights, best_class_weights, cached_scores,
                                  ensemble_predictor, ties_merge)
from src.img_seg.evaluation import ResultsStore, comparison_table, fingerprint, score
from src.img_seg.lightly_finetune import exported_model, lightly_class_scores, lightly_predictor
from src.img_seg.street_scene import CLASS_NAMES, extract_dataset, load_pairs, prepare_test_set

DATASETS = ('bdd100k', 'mapillary_vistas_v2')
TEST_SET_SIZES = {'mapillary_vistas_v2': 2000, 'bdd100k': 1913}
VAL_IMAGES = 300                                 # per dataset, evenly spread over its val set
ALPHAS = [round(0.1 * step, 1) for step in range(11)]  # weight of the BDD model; 1 = BDD, 0 = Mapillary
TIES_SCALES = (0.6, 0.8, 1.0, 1.2, 1.4)          # lambda; the paper's default is 1
TIES_KEEP = 0.2                                  # fraction of each task vector kept; the paper's default
BASE_MODEL = 'dinov3/vits16-eomt-cityscapes'    # the checkpoint both specialists started from
BASELINE = 'Zero-shot (Cityscapes)'              # row the test tables compare against

runs = project / 'outputs'
val_sets = {}
for name in DATASETS:
    pairs = load_pairs(extract_dataset(project.parent / 'street_scene_5k' / f'{name}_5k.zip',
                                       Path('/content/data') / name) / 'val')
    val_sets[name] = pairs[::len(pairs) // VAL_IMAGES][:VAL_IMAGES]
test_sets = {name: prepare_test_set(project.parent / 'street_scene_test' / f'{name}_test.zip',
                                    Path('/content/test_data') / name)
             for name in TEST_SET_SIZES}

specialist_runs = {name: runs / f'lightly_eomt_vits16_cityscapes_ft_{name}_3000steps_bs8' for name in DATASETS}
bdd, mapillary = (lightly_train.load_model(str(exported_model(specialist_runs[name])), device='cuda')
                  for name in DATASETS)
base = lightly_train.load_model(BASE_MODEL, device='cuda')
# identifies the specialist checkpoints in every cached result, so a retrained model is rescored
checkpoints = [exported_model(specialist_runs[name]) for name in DATASETS]
checkpoint_id = [f'{path}:{path.stat().st_size}:{path.stat().st_mtime_ns}' for path in checkpoints]

sweep = ResultsStore(runs / 'merge_sweep.json')    # validation-subset scores of every setting tried
results = ResultsStore(runs / 'test_results.json')  # the same file as test_eval.ipynb

for name in DATASETS:
    print(f'{name}: {len(val_sets[name])} val images for tuning, {len(test_sets[name])} test images')"""

MERGE_SMOKE = """# 1. Both specialists predict the same classes, so their heads can be averaged.
assert bdd.classes == mapillary.classes, (bdd.classes, mapillary.classes)

# 2. The only weights without a counterpart in the shared checkpoint must be the class head
#    (19 Cityscapes classes there, our 5 here). Anything else would mean another architecture.
base_state = base.state_dict()
no_task_vector = sorted(name for name, value in bdd.state_dict().items()
                        if value.is_floating_point() and (name not in base_state or base_state[name].shape != value.shape))
print('Weights averaged plainly (no task vector):', no_task_vector)
assert all(name.startswith('class_head.') for name in no_task_vector), no_task_vector

# 3. The merges reduce to the specialists at the ends of the alpha range.
for alpha, specialist in ((1.0, bdd), (0.0, mapillary)):
    merged = average_weights(bdd, mapillary, alpha).state_dict()
    assert all(torch.equal(merged[name], value) for name, value in specialist.state_dict().items())
print('Linear merge: alpha = 1 is exactly BDD, alpha = 0 exactly Mapillary.')

# 4. Class scores (used by the ensemble) agree with the models' own predictions.
for name, model in zip(DATASETS, (bdd, mapillary)):
    predict, lookup = lightly_predictor(model)
    scores_of = lightly_class_scores(model)
    for pair in val_sets[name][:3]:
        from_scores = scores_of(pair.image).argmax(dim=0).cpu().numpy()
        agreement = (from_scores == lookup[predict(pair.image)]).mean()
        assert agreement > 0.999, f'{name} {pair.image.name}: only {agreement:.2%} of pixels agree'
print('Class scores match predict() on 3 images per model.')

# 5. Every method runs end to end on a few images.
merged = ties_merge(base, [bdd, mapillary], scale=1.0, keep=TIES_KEEP)
predict, lookup = lightly_predictor(merged)
print(f'TIES-merged model, mIoU on 4 images: {score(predict, val_sets["bdd100k"][:4], lookup).miou:.3f}')
ensemble = ensemble_predictor([lightly_class_scores(bdd), lightly_class_scores(mapillary)])
print(f'Ensemble, mIoU on 4 images: {score(ensemble, val_sets["bdd100k"][:4]).miou:.3f}')
del merged, predict, ensemble
torch.cuda.empty_cache()
print('SMOKE TEST PASSED')"""

MERGE_SWEEP = """# Score every merge setting on both validation subsets: about 2 minutes per setting.
def linear_merge(alpha):
    return lambda: average_weights(bdd, mapillary, alpha)


def ties(scale):
    return lambda: ties_merge(base, [bdd, mapillary], scale=scale, keep=TIES_KEEP)


linear_settings = {f'Linear merge, alpha={alpha}': alpha for alpha in ALPHAS}
ties_settings = {f'TIES, lambda={scale}': scale for scale in TIES_SCALES}
settings = {name: linear_merge(alpha) for name, alpha in linear_settings.items()}
settings |= {name: ties(scale) for name, scale in ties_settings.items()}

for setting, build in settings.items():
    pending = [name for name in DATASETS if sweep.get(setting, name, fingerprint(val_sets[name], *checkpoint_id, TIES_KEEP)) is None]
    if not pending:
        continue
    print(f'{setting} ...', flush=True)
    predict, lookup = lightly_predictor(build())
    for name in pending:
        sweep.put(setting, name, score(predict, val_sets[name], lookup, progress_every=0),
                  inputs=fingerprint(val_sets[name], *checkpoint_id, TIES_KEEP))
    del predict
    torch.cuda.empty_cache()


def val_miou(setting):
    return {name: sweep.get(setting, name)['miou'] for name in DATASETS}


def mean_val_miou(setting):
    return sum(val_miou(setting).values()) / len(DATASETS)


print(f'{"setting":<26}' + ''.join(f'{name:>22}' for name in DATASETS) + f'{"mean":>8}')
for setting in settings:
    print(f'{setting:<26}' + ''.join(f'{miou:>22.3f}' for miou in val_miou(setting).values())
          + f'{mean_val_miou(setting):>8.3f}')

best_linear = max(linear_settings, key=mean_val_miou)
best_ties = max(ties_settings, key=mean_val_miou)
print(f'\\nChosen on validation: {best_linear} ({mean_val_miou(best_linear):.3f}), '
      f'{best_ties} ({mean_val_miou(best_ties):.3f})')

# The alpha curve: the specialists sit at the two ends.
figure, axis = plt.subplots(figsize=(7, 4))
for name in DATASETS:
    axis.plot(ALPHAS, [val_miou(f'Linear merge, alpha={a}')[name] for a in ALPHAS], marker='o', label=f'{name} val')
axis.plot(ALPHAS, [mean_val_miou(f'Linear merge, alpha={a}') for a in ALPHAS], 'k--', label='mean')
axis.axhline(mean_val_miou(best_ties), color='grey', linestyle=':', label=f'{best_ties} (mean)')
axis.set(xlabel='alpha (0 = Mapillary specialist, 1 = BDD specialist)', ylabel='mIoU',
         title='Linear merge of the two specialists')
axis.legend()
figure.tight_layout()
figure.savefig(runs / 'merge_sweep.png', dpi=150)
plt.show()
print('Saved:', sweep.path, runs / 'merge_sweep.png', sep='\\n')"""

MERGE_ENSEMBLE = """# Per-class ensemble weights. Each model's class probabilities on the validation subsets are
# computed once (every 4th pixel in each direction), then all 3,125 weightings are tried on them.
weights_file = runs / 'ensemble_weights.json'
weights_inputs = fingerprint([pair for name in DATASETS for pair in val_sets[name]], *checkpoint_id)
stale = not weights_file.is_file() or json.loads(weights_file.read_text()).get('inputs') != weights_inputs
if stale:  # no weights yet, or tuned on other images or checkpoints
    cache = []
    for name in DATASETS:
        print(f'Caching class scores on {name} val ...', flush=True)
        cache.append([cached_scores(lightly_class_scores(model), val_sets[name]) for model in (bdd, mapillary)])
    weights, tuned = best_class_weights(cache)
    _, equal = best_class_weights(cache, levels=(0.5,))
    weights_file.write_text(json.dumps({'weights': weights.tolist(), 'mean_val_miou': tuned,
                                        'equal_weights_mean_val_miou': equal, 'models': list(DATASETS),
                                        'inputs': weights_inputs}, indent=2))
    del cache

chosen = json.loads(weights_file.read_text())
ENSEMBLE_WEIGHTS = chosen['weights']
print(f'{"class":<16}{"weight on BDD":>14}{"weight on Mapillary":>21}')
for class_name, w_bdd, w_map in zip(CLASS_NAMES, *ENSEMBLE_WEIGHTS):
    print(f'{class_name:<16}{w_bdd:>14.2f}{w_map:>21.2f}')
print(f'Mean val mIoU (every 4th pixel): equal weights {chosen["equal_weights_mean_val_miou"]:.3f}, '
      f'per-class weights {chosen["mean_val_miou"]:.3f}')"""

MERGE_TEST = """# Score the chosen settings once on both test sets: about 7 minutes per model and test set
# for one-pass models, twice that for the ensembles.
finalists = {
    f'Merged: {best_linear}': lambda: lightly_predictor(settings[best_linear]()),
    f'Merged: {best_ties}': lambda: lightly_predictor(settings[best_ties]()),
    'Ensemble: equal weights': lambda: (ensemble_predictor(
        [lightly_class_scores(bdd), lightly_class_scores(mapillary)]), None),
    'Ensemble: per-class weights': lambda: (ensemble_predictor(
        [lightly_class_scores(bdd), lightly_class_scores(mapillary)], ENSEMBLE_WEIGHTS), None),
}

for model_name, build in finalists.items():
    pending = [name for name in test_sets if results.get(model_name, name, fingerprint(test_sets[name], *checkpoint_id)) is None]
    if not pending:
        continue
    predict, lookup = build()
    for name in pending:
        print(f'Scoring {model_name} on {name} ...', flush=True)
        results.put(model_name, name, score(predict, test_sets[name], lookup),
                    inputs=fingerprint(test_sets[name], *checkpoint_id), source='ensemble_merge.ipynb')
    del predict
    torch.cuda.empty_cache()

for name, pairs in test_sets.items():
    print(f'\\n{name} test set ({len(pairs)} images); change is mIoU vs {BASELINE}')
    print(comparison_table(results.on(name), baseline=BASELINE))
print('\\nSaved:', results.path)"""

# --------------------------------------------------------------------------- assembly


def markdown(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': text.splitlines(keepends=True)}


def code(text):
    compile(text, '<cell>', 'exec')  # catch syntax errors here, not in Colab
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
            'source': text.splitlines(keepends=True)}


def notebook(*cells):
    return {'cells': list(cells),
            'metadata': {'accelerator': 'GPU', 'colab': {'gpuType': 'L4', 'provenance': []},
                         'kernelspec': {'display_name': 'Python 3', 'name': 'python3'},
                         'language_info': {'name': 'python'}},
            'nbformat': 4, 'nbformat_minor': 0}


NOTEBOOKS = {
    'ensemble_merge.ipynb': notebook(
        markdown(MERGE_INTRO),
        markdown('## Setup'), code(SETUP),
        markdown('## Prepare: data, the two specialists and the shared checkpoint'), code(MERGE_PREPARE),
        markdown('## Smoke test: consistency checks (a few minutes)'), code(MERGE_SMOKE),
        markdown('## Merging: alpha and lambda sweeps on validation'), code(MERGE_SWEEP),
        markdown('## Ensemble: per-class weights on validation'), code(MERGE_ENSEMBLE),
        markdown('## Test scores of the chosen settings'), code(MERGE_TEST),
    ),
}

if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    folder, wanted = Path(sys.argv[1]), sys.argv[2:] or list(NOTEBOOKS)
    for name in wanted:
        (folder / name).write_text(json.dumps(NOTEBOOKS[name], indent=1), encoding='utf-8')
        print('wrote', folder / name)

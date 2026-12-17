"""Checks on the notebook files as committed: they parse, every code cell compiles, package
installs are pinned, and the generated notebook matches its generator."""
import ast
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / 'notebooks').glob('*.ipynb'))
sys.path.insert(0, str(ROOT / 'tools'))


def code_cells(path):
    cells = json.loads(path.read_text(encoding='utf-8'))['cells']
    return [''.join(cell['source']) for cell in cells if cell['cell_type'] == 'code']


@pytest.mark.parametrize('path', NOTEBOOKS, ids=lambda p: p.name)
def test_every_code_cell_compiles(path):
    for index, source in enumerate(code_cells(path)):
        python = '\n'.join('pass' if line.lstrip().startswith(('!', '%')) else line
                           for line in source.splitlines())
        try:
            ast.parse(python)
        except SyntaxError as error:
            pytest.fail(f'{path.name}, code cell {index}: {error}')


@pytest.mark.parametrize('path', NOTEBOOKS, ids=lambda p: p.name)
def test_package_installs_are_pinned(path):
    for source in code_cells(path):
        for package in re.findall(r"'(lightly-train[^']*)'", source):
            assert package == 'lightly-train==0.18.2', f'{path.name}: {package}'


def test_generated_notebook_matches_generator():
    import build_notebooks
    generated = [''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
                 for cell in build_notebooks.NOTEBOOKS['ensemble_merge.ipynb']['cells']
                 if cell['cell_type'] == 'code']
    assert generated == code_cells(ROOT / 'notebooks' / 'ensemble_merge.ipynb')

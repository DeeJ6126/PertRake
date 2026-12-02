"""PertRake: population-anchored single-cell perturbation prediction on Full Tahoe-100M.

Note: The framework is officially named PertRake (Perturbation + Raking) after
retiring Stage 2 Drifting in the 2026-12-02 architecture freeze. The Python
import package name ``celldrifting`` is temporarily preserved for checkpoint
and test compatibility. Active core modules live in ``celldrifting.vae`` and
``celldrifting.model`` (``pop_head``, ``train_pop``, ``infer``); ablated/legacy
v1 modules are isolated in ``celldrifting.model.ablations``.
"""

import json
import os
import uuid
from contextlib import contextmanager
from pathlib import Path


def resolve_root(root=None):
    """Resolve the workspace/data root from an explicit path, env var, or repo root."""
    if root is not None:
        return Path(root)
    env_root = os.environ.get('CELLDRIFTING_ROOT')
    if env_root:
        return Path(env_root)
    return Path(__file__).resolve().parents[1]


DEFAULT_ROOT = resolve_root()
GEN_DIR = Path('ProcessedData/tahoe_full_gen')


@contextmanager
def atomic_path(path):
    """Publish a unique sibling .partial only after its writer succeeds."""
    path = Path(path)
    partial = path.with_name(f'.{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.partial')
    try:
        yield partial
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def write_json(path, value):
    with atomic_path(path) as partial:
        partial.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def write_parquet(path, frame):
    with atomic_path(path) as partial:
        frame.to_parquet(partial, index=False)


@contextmanager
def mapped_output(path, dtype, shape):
    from numpy.lib.format import open_memmap

    with atomic_path(path) as partial:
        array = open_memmap(partial, mode='w+', dtype=dtype, shape=shape)
        try:
            yield array
            array.flush()
        finally:
            array._mmap.close()

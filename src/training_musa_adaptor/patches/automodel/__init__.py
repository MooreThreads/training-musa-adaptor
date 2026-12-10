"""NeMo AutoModel patch definitions for the native MUSA VLM training recipe."""

from __future__ import annotations

from . import (
    checkpoint,
    deepep,
    device_consumers,
    distributed,
    moe_public,
    moe_repairs,
    norm,
    platform,
    recipe_collectives,
    rng,
    signal,
)
from ._install import install as install

PATCHES = (
    *platform.PATCHES,
    *distributed.PATCHES,
    *rng.PATCHES,
    *signal.PATCHES,
    *checkpoint.PATCHES,
    *device_consumers.PATCHES,
    *norm.PATCHES,
    *recipe_collectives.PATCHES,
    *deepep.PATCHES,
    *moe_public.PATCHES,
    *moe_repairs.PATCHES,
)

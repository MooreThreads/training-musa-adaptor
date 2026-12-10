"""NeMo AutoModel patch definitions for the native MUSA VLM training recipe."""

from __future__ import annotations

from . import (
    checkpoint,
    deepep,
    device_consumers,
    distributed,
    dsa_indexer_tilelang,
    kda_tilelang,
    moe_fused,
    moe_permute_zerosync,
    moe_public,
    moe_repairs,
    norm,
    platform,
    recipe_collectives,
    rng,
    signal,
    situ_triton,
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
    *kda_tilelang.PATCHES,
    *moe_fused.PATCHES,
    *moe_permute_zerosync.PATCHES,
    *situ_triton.PATCHES,
    *dsa_indexer_tilelang.PATCHES,
    *recipe_collectives.PATCHES,
    *deepep.PATCHES,
    *moe_public.PATCHES,
    *moe_repairs.PATCHES,
)

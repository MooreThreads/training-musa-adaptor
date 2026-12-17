"""Shared pure-Python MIMO colocated helpers (no heavy top-level imports)."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

__all__ = [
    "is_colocated_config",
    "is_colocated_infra",
    "apply_colocated_comms",
    "encode_and_communicate",
    "bypass_colocated_comms",
    "precomputed_encoder_embeddings",
    "call_with_precomputed_embeddings",
]

_PRECOMPUTED_ATTR = "_mmh_precomputed_encoder_embeddings"
_BYPASS_COMMS_ATTR = "_mmh_bypass_colocated_comms"


def is_colocated_config(cfg: Any) -> bool:
    """Return True when every module in a parallelism config spans the same rank window."""
    mps = getattr(cfg, "module_parallelisms", None)
    if not mps or len(mps) < 2:
        return False
    offsets = {mp.rank_offset for mp in mps.values()}
    spans = {mp.total_ranks for mp in mps.values()}
    return len(offsets) == 1 and len(spans) == 1


def is_colocated_infra(megatron_mimo_infra: Any) -> bool:
    """Return True when all module grids in ``megatron_mimo_infra`` span identical ranks."""
    grids = list(
        (getattr(megatron_mimo_infra, "module_to_grid_map", None) or {}).values()
    )
    if len(grids) < 2:
        return False
    first = grids[0]
    first_offset = getattr(first, "rank_offset", None)
    first_size = getattr(first, "size", None)
    if not isinstance(first_offset, int) or not isinstance(first_size, int):
        return False
    return all(
        getattr(g, "rank_offset", None) == first_offset
        and getattr(g, "size", None) == first_size
        for g in grids[1:]
    )


def apply_colocated_comms(
    mimo_model: Any,
    modality_embeddings: dict[str, torch.Tensor],
    input_ids: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Route modality embeddings through colocated communicators with optional row counts."""
    from megatron.core.models.mimo.config.role import MIMO_LANGUAGE_MODULE_KEY

    lang_key = MIMO_LANGUAGE_MODULE_KEY
    colocated_comms = getattr(mimo_model, "colocated_comms", None) or {}
    special_token_ids = getattr(mimo_model, "special_token_ids", None) or {}
    for modality_name in list(modality_embeddings.keys()):
        comm = colocated_comms.get((modality_name, lang_key))
        if comm is not None:
            num_dest_rows = None
            token_id = special_token_ids.get(modality_name)
            if input_ids is not None and token_id is not None:
                num_dest_rows = int((input_ids == token_id).sum().item())
            modality_embeddings[modality_name] = comm.communicate(
                modality_embeddings[modality_name], num_dest_rows=num_dest_rows
            )
    return modality_embeddings


def encode_and_communicate(
    mimo_model: Any,
    modality_inputs: dict[str, dict[str, Any]] | None,
    input_ids: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Encode all active modality submodules and apply colocated bridge comms."""
    modality_embeddings: dict[str, torch.Tensor] = {}
    if modality_inputs:
        for modality_name, submodule in mimo_model.modality_submodules.items():
            if (
                modality_name in modality_inputs
                and modality_inputs[modality_name] is not None
            ):
                embeddings = submodule.forward(
                    encoder_inputs=modality_inputs[modality_name]
                )
                if embeddings is not None:
                    modality_embeddings[modality_name] = embeddings
    if (
        modality_embeddings
        and getattr(mimo_model, "colocated_comms", None)
        and not getattr(mimo_model, _BYPASS_COMMS_ATTR, False)
    ):
        modality_embeddings = apply_colocated_comms(
            mimo_model, modality_embeddings, input_ids=input_ids
        )
    return modality_embeddings


def _unwrap_targets(model: Any) -> list[Any]:
    targets = [model]
    seen = {id(model)}
    cur = model
    while (
        hasattr(cur, "module") and cur.module is not None and id(cur.module) not in seen
    ):
        cur = cur.module
        targets.append(cur)
        seen.add(id(cur))
    return targets


@contextmanager
def precomputed_encoder_embeddings(
    model: Any, encoder_embeddings: dict[str, torch.Tensor] | None
):
    """Temporarily bind precomputed Phase-1 encoder embeddings on ``model``."""
    if encoder_embeddings is None:
        yield
        return
    targets = _unwrap_targets(model)
    sentinel = object()
    saved = [(t, getattr(t, _PRECOMPUTED_ATTR, sentinel)) for t in targets]
    try:
        for t in targets:
            setattr(t, _PRECOMPUTED_ATTR, encoder_embeddings)
        yield
    finally:
        for t, prev in saved:
            if prev is sentinel:
                try:
                    delattr(t, _PRECOMPUTED_ATTR)
                except AttributeError:
                    pass
            else:
                setattr(t, _PRECOMPUTED_ATTR, prev)


def call_with_precomputed_embeddings(
    model: Any,
    encoder_embeddings: dict[str, torch.Tensor] | None,
    **forward_kwargs: Any,
) -> Any:
    """Invoke ``model(**forward_kwargs)`` while binding precomputed encoder embeddings."""
    with precomputed_encoder_embeddings(model, encoder_embeddings):
        return model(**forward_kwargs)


@contextmanager
def bypass_colocated_comms(mimo_model: Any):
    """Temporarily bypass colocated bridge comms during local bubble encoding."""
    sentinel = object()
    prev = getattr(mimo_model, _BYPASS_COMMS_ATTR, sentinel)
    setattr(mimo_model, _BYPASS_COMMS_ATTR, True)
    try:
        yield
    finally:
        if prev is sentinel:
            try:
                delattr(mimo_model, _BYPASS_COMMS_ATTR)
            except AttributeError:
                pass
        else:
            setattr(mimo_model, _BYPASS_COMMS_ATTR, prev)

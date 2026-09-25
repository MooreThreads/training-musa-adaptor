"""Megatron-Bridge training-side fixes carried from the MUSA 0.4.1 line."""

from __future__ import annotations

import functools

from ..._engine import AttrPatch


def wrap_pytorch_profiler_converter(original):
    """Also map the plugin's ``record_shapes`` to the field the profiler reads (497a4ff6).

    The nemo-run PyTorch profiler plugin emits ``profiling.record_shapes``, but
    Bridge builds ``torch.profiler.profile`` from
    ``profiling.pytorch_profiler_collect_shapes``, so the plugin option had no
    effect. Append the matching override unless the converter already sets it.
    """

    @functools.wraps(original)
    def converter(args):
        overrides = original(args)
        key = "profiling.pytorch_profiler_collect_shapes="
        if not any(str(o).startswith(key) for o in overrides):
            overrides = list(overrides) + [f"{key}{str(args.record_shapes).lower()}"]
        return overrides

    return converter


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

_BRIDGE_GATE = ("megatron-bridge >=0.4.2,<0.4.3",)
_PLUGINS = "megatron.bridge.recipes.run_plugins"


def _profiler_converter(current):
    return wrap_pytorch_profiler_converter(current)


PATCHES = (
    AttrPatch(
        id="megatron.bridge.run-plugins.profiler.collect-shapes",
        target=f"{_PLUGINS}:_default_pytorch_profiler_converter",
        replace=_profiler_converter,
        version_gates=_BRIDGE_GATE,
        rationale=(
            "The nemo-run PyTorch profiler plugin emits profiling.record_shapes, but "
            "Bridge builds torch.profiler.profile from "
            "profiling.pytorch_profiler_collect_shapes, so record_shapes=True never "
            "recorded shapes (497a4ff6)."
        ),
        strategy=(
            "Wrapper: append profiling.pytorch_profiler_collect_shapes with the same "
            "value unless the converter already emits it; custom converters are not "
            "touched."
        ),
        upstream=(
            "Megatron-Bridge 0.4.2 recipes/run_plugins.py:_default_pytorch_profiler_converter; "
            "training/profiling.py"
        ),
        remove_when="Remove when upstream maps record_shapes to the profiler field.",
    ),
)

"""Deepen Swift's gradient-accumulation-fusion dependency probe.

Swift defaults ``MegatronArguments.gradient_accumulation_fusion`` to True and
downgrades it with a warning in ``__post_init__`` when ``import apex`` fails.
On MUSA the apex package is importable without its compiled extensions, so
the request survives argument validation, while megatron-core consumes
``fused_weight_gradient_mlp_cuda`` directly and raises RuntimeError in
ColumnParallelLinear construction.  The wrapper re-runs Swift's own
degradation semantic against the kernel megatron-core actually imports.
"""

from __future__ import annotations

import functools
import warnings
from typing import Any

from ..._engine import AttrPatch

__all__ = ["PATCHES"]

_MODULE = "swift.megatron.arguments.megatron_args"
_FUSED_MODULE = "fused_weight_gradient_mlp_cuda"
_PROBE_UNSET = object()
#: Cached availability of the fused kernel; probed lazily, read everywhere.
_probe_result: Any = _PROBE_UNSET


def _fused_wgrad_available() -> bool:
    """Mirror megatron-core's fusion dependency probe.

    Only a genuinely absent module counts as unavailable.  A present module
    whose import fails (broken dependencies, ABI or JIT initialization
    errors) keeps its original exception so the root cause is not masked by
    a silent downgrade.
    """
    global _probe_result
    if _probe_result is _PROBE_UNSET:
        try:
            import fused_weight_gradient_mlp_cuda  # noqa: F401

        except ModuleNotFoundError:
            _probe_result = False
        else:
            _probe_result = True
    return _probe_result


def replace_post_init(original: Any) -> Any:
    """Wrap ``MegatronArguments.__post_init__`` with the deeper probe."""

    @functools.wraps(original)
    def post_init(self):
        original(self)
        if not getattr(self, "gradient_accumulation_fusion", False):
            return
        if _fused_wgrad_available():
            return
        message = (
            f"{_FUSED_MODULE} is not installed, "
            "so gradient accumulation fusion is disabled."
        )
        # Reuse the exact logger instance Swift's own apex guard warns
        # through, so the downgrade is indistinguishable in user logs.
        logger = original.__globals__.get("logger")
        if logger is not None:
            logger.warning(message)
        else:
            warnings.warn(message, stacklevel=2)
        self.gradient_accumulation_fusion = False

    return post_init


_GATES = ("ms-swift >=4.0.0,<4.7.0",)
_UPSTREAM = (
    "swift/megatron/arguments/megatron_args.py: MegatronArguments(RLHFMegatronArgumentsMixin, "
    "MegatronTunerMixin) declares gradient_accumulation_fusion: bool = True and guards it in "
    "__post_init__ (try: import apex / except ImportError: logger.warning + set False) "
    "identically in every audited release: v4.0.0 (5e853413, field 359 / guard 626), "
    "v4.1.0 (5b40cf2b, 372 / 662), v4.2.0 (73b97df1, 383 / 685), v4.3.0 (2d3694fb, 441 / 762), "
    "v4.4.0 (0bf4560c, 495 / 813), v4.5.0 (074cacc1, 495 / 850), v4.5.3 (faed594c, 495 / 858), "
    "v4.6.0 (ad818a2c, 515 / 902) from release sdists, and the v4.6.1 checkout at tag "
    "v4.6.1 (58808cc; field 528, guard 924-929); only line numbers drift, and the apex probe "
    "never checks the kernel in any of them. megatron-core 0.20.1 consumes the kernel "
    "directly (megatron/core/tensor_parallel/layers.py: module-level import probe, "
    "RuntimeError in ColumnParallelLinear.__init__ when unavailable), and in the target "
    "venv apex imports while importing fused_weight_gradient_mlp_cuda raises "
    "ModuleNotFoundError. v4.6.1 is the tail tag of the 4.6 line (upstream ls-remote); "
    "<4.7.0 is an unaudited conservative boundary. megatron-core gates are not declared: "
    "the kernel import probe is the behaviour gate, and the wrapper is inert wherever "
    "the kernel exists."
)

PATCHES = (
    AttrPatch(
        id="ms-swift.megatron-args.fused-wgrad-probe",
        target=f"{_MODULE}:MegatronArguments.__post_init__",
        replace=replace_post_init,
        version_gates=_GATES,
        rationale=(
            "Swift's apex probe passes on MUSA because the apex package imports "
            "without its compiled extensions, so the default "
            "gradient_accumulation_fusion=True request survives argument "
            "validation; megatron-core then raises RuntimeError in "
            "ColumnParallelLinear construction because "
            "fused_weight_gradient_mlp_cuda is missing."
        ),
        strategy=(
            "Wrap MegatronArguments.__post_init__: run Swift's full original "
            "validation chain first, then apply Swift's own degradation "
            "semantic (warn through the module's logger, set False) when "
            "fusion is still requested and the fused kernel module "
            "megatron-core imports is genuinely absent. Explicit False and "
            "stacks where the kernel exists are untouched; a present but "
            "broken kernel import keeps its original exception. The "
            "dataclass-generated __init__ resolves self.__post_init__ "
            "dynamically, so replacing the class attribute suffices without "
            "rebinding importers."
        ),
        upstream=_UPSTREAM,
        remove_when=(
            "Remove when megatron-core consumes a different fused-wgrad "
            "module or Swift's guard probes the real dependency; retire "
            "after MUSA megatron tests pass with the patch disabled while "
            "an apex-plus-kernel stack keeps fusion enabled."
        ),
    ),
)

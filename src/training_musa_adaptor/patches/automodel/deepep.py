"""MUSA DeepEP compatibility and deterministic local MoE reductions."""

from __future__ import annotations

import functools
import importlib
import inspect
import logging
from contextvars import ContextVar
from typing import Any

from ..._engine import AttrPatch, HookPatch
from ...backends import automodel_moe as _moe
from ...backends import automodel_support as _support
from ...ops.moe_routes import empty_route_output as _empty_route_output
from ...ops.moe_routes import zero_edges as _zero_edges

__all__ = ["PATCHES", "require_deepep_patches", "required_patch_ids"]

logger = logging.getLogger("training_musa_adaptor")

_FUSED_A2A_TRIGGER = "nemo_automodel.components.moe.megatron.fused_a2a"
_EVENT_OVERLAP_PATCH_ID = _moe.DEEPEP_EVENT_OVERLAP_PATCH_ID
_EVENT_OVERLAP_SPEC = _moe.DEEPEP_EVENT_OVERLAP_SPEC
_EVENT_OVERLAP_VERSION_GATES = _support.VERSION_GATES + (
    f"deep-ep {_EVENT_OVERLAP_SPEC}",
)
_BUFFER_SHIM_PATCH_ID = _moe.DEEPEP_BUFFER_SHIM_PATCH_ID
_BUFFER_SHIM_SPEC = _moe.DEEPEP_BUFFER_SHIM_SPEC
_BUFFER_SHIM_VERSION_GATES = _support.VERSION_GATES + (f"deep-ep {_BUFFER_SHIM_SPEC}",)
_BUFFER_TARGET = f"{_FUSED_A2A_TRIGGER}:Buffer"
_INIT_TOKEN_DISPATCHER_TARGET = (
    "nemo_automodel.components.moe.experts:GroupedExpertsDeepEP.init_token_dispatcher"
)
_MOE_PERMUTE_FUSION_PATCH_ID = "automodel.deepep.moe-permute-unfused"
_FORWARD_TARGET = "nemo_automodel.components.moe.experts:GroupedExpertsDeepEP.forward"
_EMPTY_ROUTE_PATCH_ID = "automodel.deepep.empty-route-graph"
_PERMUTE_TARGET = "nemo_automodel.components.moe.megatron.moe_utils:permute"
_UNPERMUTE_TARGET = "nemo_automodel.components.moe.megatron.moe_utils:unpermute"
_PERMUTE_ID = "automodel.deepep.deterministic.permute"
_UNPERMUTE_ID = "automodel.deepep.deterministic.unpermute"

_event_overlap_owned: tuple[Any, Any] | None = None
_STABLE_INDEX_SELECT: Any = None


def _deep_ep_version_v1() -> bool:
    return _moe.deep_ep_version_v1()


def _deep_ep_version_v2() -> bool:
    return _moe.deep_ep_version_v2()


def prepare_event_overlap() -> bool:
    """Expose deep_ep.utils.event.EventOverlap on deep_ep.utils for DeepEP 2.x."""
    global _event_overlap_owned
    if not _support.require_module(_FUSED_A2A_TRIGGER):
        return False
    if not _deep_ep_version_v2():
        return False
    try:
        deep_ep = importlib.import_module("deep_ep")
        utils = importlib.import_module("deep_ep.utils")
        event = importlib.import_module("deep_ep.utils.event")
    except ModuleNotFoundError:
        return False
    event_overlap = getattr(event, "EventOverlap", None)
    if (
        not inspect.isclass(event_overlap)
        or getattr(deep_ep, "EventOverlap", None) is not event_overlap
    ):
        return False
    if _event_overlap_owned is not None:
        if (
            _event_overlap_owned == (utils, event_overlap)
            and vars(utils).get("EventOverlap") is event_overlap
        ):
            return True
        raise RuntimeError("DeepEP utils.EventOverlap alias ownership changed")
    if vars(utils).get("EventOverlap") is event_overlap:
        return False
    if "EventOverlap" in vars(utils):
        raise RuntimeError(
            "deep_ep.utils.EventOverlap already exists with an unexpected object"
        )
    utils.__dict__["EventOverlap"] = event_overlap
    _event_overlap_owned = (utils, event_overlap)
    return True


def undo_event_overlap() -> None:
    """Remove only the EventOverlap alias installed by this adapter."""
    global _event_overlap_owned
    if _event_overlap_owned is None:
        return
    module, value = _event_overlap_owned
    if vars(module).get("EventOverlap") is value:
        module.__dict__.pop("EventOverlap", None)
    _event_overlap_owned = None


def required_patch_ids() -> tuple[str, ...]:
    """Return DeepEP patch IDs required for the installed deep_ep build."""
    return _moe.required_deepep_patch_ids()


def require_deepep_patches() -> None:
    """Resolve the pinned bindings before DeepEP can initialize a communicator."""
    _moe.require_deepep_patches()


def replace_buffer(original: Any) -> Any:
    """Adapt NeMo's explicit teardown argument to the MUSA DeepEP 1.1 Buffer."""
    if not _deep_ep_version_v1():
        return None
    if not _support.require_class_or_method_target(
        original, _BUFFER_TARGET, expected_module_prefix="deep_ep"
    ):
        return None
    # Adapt only the vendor API this shim was written for. A build that accepts
    # explicitly_destroy or provides destroy() must keep its own teardown.
    supports_teardown = _moe.buffer_supports_explicit_teardown(original)
    if supports_teardown is None:
        return None
    if supports_teardown:
        logger.warning(
            "%s: vendor Buffer already supports explicit teardown; declining shim",
            _BUFFER_SHIM_PATCH_ID,
        )
        return None

    class MusaDeepEPBuffer(original):  # type: ignore[valid-type, misc]
        """MUSA vendor Buffer shim with an explicit teardown audit record."""

        _musa_shim = True
        _vendor_teardown_available = False

        def __init__(self, *args: Any, explicitly_destroy: bool = False, **kwargs: Any):
            self.explicitly_destroy_requested = bool(explicitly_destroy)
            self.teardown_status = "vendor teardown unavailable"
            super().__init__(*args, **kwargs)

        def destroy(self) -> None:
            logger.warning(
                "DeepEP MUSA Buffer destroy requested; vendor teardown unavailable"
            )
            self.teardown_status = "vendor teardown unavailable"

    MusaDeepEPBuffer.__name__ = "MusaDeepEPBuffer"
    MusaDeepEPBuffer.__qualname__ = "MusaDeepEPBuffer"
    return MusaDeepEPBuffer


def _musa_mesh(ep_mesh: Any) -> bool:
    """Return whether a DeviceMesh is backed by the native MUSA device type."""
    return getattr(ep_mesh, "device_type", None) == "musa"


def replace_init_token_dispatcher(original: Any) -> Any:
    """Disable TE/Triton permutation fusion only for MUSA DeepEP meshes.

    The upstream method hard-codes ``moe_permute_fusion=True`` while building
    ``TokenDispatcherConfig``. Binding a private constructor into the verified
    function keeps the rest of the initialization body intact while ensuring
    the flag is already false when the dispatcher is constructed.
    """
    if not _support.require_target(original, _INIT_TOKEN_DISPATCHER_TARGET):
        return None

    config_factory = original.__globals__["TokenDispatcherConfig"]
    force_unfused: ContextVar[bool] = ContextVar(
        "training_musa_adaptor_force_moe_permute_unfused", default=False
    )

    def _config(*args: Any, **kwargs: Any) -> Any:
        if force_unfused.get():
            kwargs["moe_permute_fusion"] = False
        return config_factory(*args, **kwargs)

    bound_original = _support.bind_function_globals(
        original, TokenDispatcherConfig=_config
    )

    accepts_max_local = (
        "max_num_local_experts" in inspect.signature(original).parameters
    )

    def _validate_init(self: Any, ep_mesh: Any) -> None:
        if (
            _musa_mesh(ep_mesh)
            and getattr(self, "dispatcher_backend", None) == "deepep"
            and ep_mesh.size() <= 1
        ):
            raise ValueError(
                "dispatcher=deepep requires an actual MUSA ep mesh with ep_size > 1"
            )
        if (
            _musa_mesh(ep_mesh)
            and getattr(self, "dispatcher_backend", None) == "deepep"
            and self.dispatcher_share_token_dispatcher
        ):
            dispatcher_type = original.__globals__["MoEFlexTokenDispatcher"]
            manager = dispatcher_type.shared_deepep_manager
            if manager is not None:
                experts = self.config.n_routed_experts
                expected = (
                    experts,
                    experts // ep_mesh.size(),
                    self.config.n_activated_experts,
                )
                actual = (
                    manager.num_experts,
                    manager.num_local_experts,
                    manager.router_topk,
                )
                if getattr(manager, "permute_fusion", False):
                    raise ValueError(
                        "cached shared DeepEP token dispatcher has permute_fusion=True; "
                        "MUSA requires unfused permutation"
                    )
                if manager.group is not ep_mesh.get_group() or actual != expected:
                    raise ValueError(
                        "dispatcher_share_token_dispatcher=True requires the same EP group "
                        f"and (experts, local experts, top-k): cached={actual}, requested={expected}; "
                        "use dispatcher_share_token_dispatcher=False for independent layers"
                    )

    if accepts_max_local:

        @functools.wraps(original)
        def _init_with_max_local(
            self: Any, ep_mesh: Any, max_num_local_experts: Any = None
        ) -> Any:
            _validate_init(self, ep_mesh)
            token = force_unfused.set(_musa_mesh(ep_mesh))
            try:
                return bound_original(
                    self, ep_mesh, max_num_local_experts=max_num_local_experts
                )
            finally:
                force_unfused.reset(token)

        return _init_with_max_local

    @functools.wraps(original)
    def _init_legacy(self: Any, ep_mesh: Any) -> Any:
        _validate_init(self, ep_mesh)
        token = force_unfused.set(_musa_mesh(ep_mesh))
        try:
            return bound_original(self, ep_mesh)
        finally:
            force_unfused.reset(token)

    return _init_legacy


def replace_grouped_experts_forward(original: Any) -> Any:
    """Keep an empty DeepEP branch shape-correct and connected to autograd."""
    if not _support.require_target(original, _FORWARD_TARGET):
        return None

    g = original.__globals__
    experts_cls = g.get("GroupedExpertsDeepEP")
    if not callable(getattr(experts_cls, "_has_dispatched_rows", None)):
        raise RuntimeError(
            "GroupedExpertsDeepEP._has_dispatched_rows is unavailable; "
            "unsupported AutoModel snapshot"
        )
    accepts_per_expert = "per_expert_output" in inspect.signature(original).parameters
    if accepts_per_expert and not callable(g.get("_apply_per_expert_output")):
        raise RuntimeError(
            "_apply_per_expert_output is unavailable; unsupported AutoModel snapshot"
        )

    def _run_forward(
        self: Any,
        x: Any,
        token_mask: Any,
        weights: Any,
        indices: Any,
        post_expert_output: Any,
        per_expert_output: Any,
    ) -> Any:
        extra = (per_expert_output,) if accepts_per_expert else ()
        if x.device.type != "musa":
            return original(
                self, x, token_mask, weights, indices, post_expert_output, *extra
            )
        if self.token_dispatcher is None:
            raise RuntimeError(
                "token_dispatcher is not initialized. Call init_token_dispatcher first."
            )
        assert not isinstance(x, g["DTensor"])
        assert (
            self.n_routed_experts % self.ep_size == 0
        ), f"Number of experts must be divisible by ep_size (ep_size={self.ep_size})"

        dispatched = self._dispatch_tokens(x, token_mask, weights, indices)
        local_hidden, tokens_per_expert, permuted_probs = dispatched
        if self._has_dispatched_rows(local_hidden, tokens_per_expert):
            # Delegate the entire non-empty path upstream while reusing the
            # single dispatch result and avoiding a second row-count check.
            owner = _support.ScopedAttributes(
                self,
                _dispatch_tokens=lambda _x, _m, _w, _i: dispatched,
                _has_dispatched_rows=lambda _h, _t: True,
            )
            return original(
                owner, x, token_mask, weights, indices, post_expert_output, *extra
            )

        # There are no received rows. Avoid zero-row grouped/dense GEMMs and
        # keep zero edges to the dispatch output, expert parameters, biases,
        # and trainable router probabilities so backward still traverses the
        # dispatch node.
        compute_dtype = local_hidden.dtype
        gate_and_up = self.gate_and_up_projs.to_local().to(compute_dtype)
        down = self.down_projs.to_local().to(compute_dtype)
        output2 = _empty_route_output(
            local_hidden,
            gate_and_up,
            down,
            permuted_probs,
            *(
                param.to_local()
                for param in (self.gate_up_proj_bias, self.down_proj_bias)
                if param is not None and param.requires_grad
            ),
        )
        if post_expert_output is not None:
            output2 = post_expert_output(output2)
        if per_expert_output is not None:
            output2 = g["_apply_per_expert_output"](
                per_expert_output, output2, tokens_per_expert
            )
        if self.config.apply_router_weight_after_down:
            output2 = g["_apply_router_weight_fp32"](
                output2, permuted_probs, compute_dtype
            )
        return self.token_dispatcher.token_unpermutation(output2)

    if accepts_per_expert:

        @functools.wraps(original)
        def _forward_with_per_expert(
            self: Any,
            x: Any,
            token_mask: Any,
            weights: Any,
            indices: Any,
            post_expert_output: Any = None,
            per_expert_output: Any = None,
        ) -> Any:
            return _run_forward(
                self,
                x,
                token_mask,
                weights,
                indices,
                post_expert_output,
                per_expert_output,
            )

        return _forward_with_per_expert

    @functools.wraps(original)
    def _forward_legacy(
        self: Any,
        x: Any,
        token_mask: Any,
        weights: Any,
        indices: Any,
        post_expert_output: Any = None,
    ) -> Any:
        return _run_forward(
            self, x, token_mask, weights, indices, post_expert_output, None
        )

    return _forward_legacy


def _stable_layout(sorted_indices: Any, num_rows: int) -> tuple[Any, Any, int]:
    """Return a unique dense slot for every repeated source row."""
    import torch

    count = int(sorted_indices.numel())
    if count == 0:
        empty = sorted_indices.new_empty((0,))
        return empty, empty, 0

    # Stable argsort preserves the original arrival order within a source row.
    order = torch.argsort(sorted_indices, stable=True)
    rows = sorted_indices.index_select(0, order)
    counts = torch.bincount(rows, minlength=num_rows)
    max_slots = int(counts.max().item())
    starts = torch.cumsum(counts, dim=0) - counts
    arrival_slot = torch.arange(count, device=rows.device, dtype=rows.dtype)
    arrival_slot = arrival_slot - torch.repeat_interleave(starts, counts)
    dense_index = rows * max_slots + arrival_slot
    return order, dense_index, max_slots


def _stable_row_sum(values: Any, sorted_indices: Any, num_rows: int) -> Any:
    """Sum rows in a fixed source-row/arrival-slot order."""
    if values.ndim != 2:
        raise ValueError(
            f"expected a 2-D token tensor, got shape={tuple(values.shape)}"
        )
    if sorted_indices.numel() == 0:
        output = values.new_zeros((num_rows, values.shape[1]))
        # Keep a zero dependency on an empty input for the backward graph.
        return _zero_edges(output, values)

    order, dense_index, max_slots = _stable_layout(sorted_indices, num_rows)
    values_sorted = values.index_select(0, order)
    dense = values.new_zeros((num_rows * max_slots, values.shape[1]))
    dense = dense.index_copy(0, dense_index, values_sorted)
    return dense.view(num_rows, max_slots, values.shape[1]).sum(dim=1)


def _stable_index_select(tokens: Any, sorted_indices: Any) -> Any:
    """Gather tokens with a deterministic repeated-index backward."""
    global _STABLE_INDEX_SELECT
    import torch

    if _STABLE_INDEX_SELECT is None:

        class StableIndexSelect(torch.autograd.Function):
            @staticmethod
            def forward(ctx: Any, input_tokens: Any, indices: Any) -> Any:
                order, dense_index, max_slots = _stable_layout(
                    indices, input_tokens.shape[0]
                )
                ctx.save_for_backward(order, dense_index)
                ctx.num_rows = input_tokens.shape[0]
                ctx.trailing_shape = tuple(input_tokens.shape[1:])
                ctx.max_slots = max_slots
                return input_tokens.index_select(0, indices)

            @staticmethod
            def backward(ctx: Any, grad_output: Any) -> tuple[Any, None]:
                order, dense_index = ctx.saved_tensors
                grad_tokens = grad_output.new_zeros((ctx.num_rows, *ctx.trailing_shape))
                if dense_index.numel() == 0:
                    return grad_tokens, None
                sorted_grad = grad_output.index_select(0, order)
                dense = grad_output.new_zeros(
                    (ctx.num_rows * ctx.max_slots, *ctx.trailing_shape)
                )
                dense = dense.index_copy(0, dense_index, sorted_grad)
                return (
                    dense.view(ctx.num_rows, ctx.max_slots, *ctx.trailing_shape).sum(
                        dim=1
                    ),
                    None,
                )

        _STABLE_INDEX_SELECT = StableIndexSelect
    return _STABLE_INDEX_SELECT.apply(tokens, sorted_indices)


def _permuted_probs(
    probs: Any,
    sorted_indices: Any,
    routing_map: Any,
    num_tokens: int,
    drop_and_pad: bool,
) -> Any:
    """Mirror NeMo's probability selection without the final reduction."""
    import torch

    if routing_map is None:
        raise AssertionError("routing_map is required when probs is provided")
    num_experts = routing_map.size(1)
    if drop_and_pad:
        num_permuted_tokens = sorted_indices.size(0)
        capacity = num_permuted_tokens // num_experts
        probs_t = probs.T.contiguous().reshape(-1)
        indices_dim0 = torch.arange(num_experts, device=routing_map.device).unsqueeze(
            -1
        )
        indices_dim1 = sorted_indices.view(num_experts, capacity)
        indices_1d = (indices_dim0 * num_tokens + indices_dim1).reshape(-1)
        return probs_t.index_select(0, indices_1d)
    return probs.T.contiguous().masked_select(routing_map.T.contiguous())


def replace_permute(original: Any) -> Any:
    if not _support.require_target(original, _PERMUTE_TARGET):
        return None

    @functools.wraps(original)
    def permute(
        tokens: Any,
        routing_map: Any,
        probs: Any = None,
        num_out_tokens: Any = None,
        fused: bool = False,
        drop_and_pad: bool = False,
    ) -> Any:
        if tokens.device.type != "musa" or fused:
            return original(
                tokens,
                routing_map,
                probs=probs,
                num_out_tokens=num_out_tokens,
                fused=fused,
                drop_and_pad=drop_and_pad,
            )

        # Reuse NeMo's metadata/layout construction without retaining its
        # unordered index_select in the gradient graph.
        _, permuted_probs, sorted_indices = original(
            tokens.detach(),
            routing_map,
            probs=probs,
            num_out_tokens=num_out_tokens,
            fused=False,
            drop_and_pad=drop_and_pad,
        )
        permuted_tokens = _stable_index_select(tokens, sorted_indices)
        return permuted_tokens, permuted_probs, sorted_indices

    return permute


def replace_unpermute(original: Any) -> Any:
    if not _support.require_target(original, _UNPERMUTE_TARGET):
        return None

    @functools.wraps(original)
    def unpermute(
        permuted_tokens: Any,
        sorted_indices: Any,
        restore_shape: Any,
        probs: Any = None,
        routing_map: Any = None,
        fused: bool = False,
        drop_and_pad: bool = False,
    ) -> Any:
        if permuted_tokens.device.type != "musa" or fused:
            return original(
                permuted_tokens,
                sorted_indices,
                restore_shape,
                probs=probs,
                routing_map=routing_map,
                fused=fused,
                drop_and_pad=drop_and_pad,
            )

        input_dtype = permuted_tokens.dtype
        if probs is not None:
            permuted_probs = _permuted_probs(
                probs,
                sorted_indices,
                routing_map,
                probs.size(0),
                drop_and_pad,
            )
            permuted_tokens = permuted_tokens * permuted_probs.unsqueeze(-1)

        output_tokens = _stable_row_sum(
            permuted_tokens,
            sorted_indices,
            restore_shape[0],
        )
        return output_tokens.to(dtype=input_dtype)

    return unpermute


PATCHES = (
    HookPatch(
        id=_EVENT_OVERLAP_PATCH_ID,
        trigger=_FUSED_A2A_TRIGGER,
        run=prepare_event_overlap,
        undo=undo_event_overlap,
        version_gates=_EVENT_OVERLAP_VERSION_GATES,
        rationale=(
            "DeepEP 2.x split deep_ep/utils.py into a package whose utils/__init__.py "
            "omits EventOverlap, breaking NeMo fused_a2a's import path."
        ),
        strategy=(
            "Before verified fused_a2a executes under deep-ep >=2.0,<3.0, alias "
            "deep_ep.utils.event.EventOverlap onto deep_ep.utils only when missing "
            "and identical to deep_ep.EventOverlap; decline when natively exported "
            "and refuse foreign objects."
        ),
        upstream="NeMo AutoModel 85ba620e components/moe/megatron/fused_a2a.py:32; DeepEP 2.1.0 deep_ep/utils/__init__.py",
        remove_when=(
            "Remove when DeepEP deep_ep/utils/__init__.py exports EventOverlap natively "
            "or NeMo AutoModel imports EventOverlap from deep_ep."
        ),
    ),
    AttrPatch(
        id=_EMPTY_ROUTE_PATCH_ID,
        target=_FORWARD_TARGET,
        replace=replace_grouped_experts_forward,
        version_gates=_support.VERSION_GATES,
        rationale=(
            "The DeepEP all-zero receive branch runs zero-row matmuls on MUSA and "
            "must retain autograd edges for frozen-router backward and trainable biases."
        ),
        strategy=(
            "For MUSA only, dispatch once; delegate non-empty receives directly to "
            "upstream via ScopedAttributes, and return shape-correct zero-edge outputs "
            "when no local rows are received."
        ),
        upstream="NeMo AutoModel 85ba620e components/moe/experts.py:GroupedExpertsDeepEP.forward",
        remove_when=(
            "Remove after native MUSA DeepEP empty receives preserve frozen-router and "
            "trainable-bias autograd graphs without zero-row GEMM failures."
        ),
    ),
    AttrPatch(
        id=_MOE_PERMUTE_FUSION_PATCH_ID,
        target=_INIT_TOKEN_DISPATCHER_TARGET,
        replace=replace_init_token_dispatcher,
        version_gates=_support.VERSION_GATES,
        rationale=(
            "MUSA does not provide the TransformerEngine/Triton fused index "
            "permutation used by the DeepEP dispatcher."
        ),
        strategy=(
            "Bind a private TokenDispatcherConfig constructor into the verified "
            "method so MUSA receives moe_permute_fusion=False before dispatcher "
            "construction; CUDA keeps the upstream value."
        ),
        upstream="NeMo AutoModel 85ba620e components/moe/experts.py:GroupedExpertsDeepEP.init_token_dispatcher",
        remove_when=(
            "Remove when the MUSA TransformerEngine/Triton fused permutation "
            "path is validated for DeepEP."
        ),
    ),
    AttrPatch(
        id=_BUFFER_SHIM_PATCH_ID,
        target=_BUFFER_TARGET,
        replace=replace_buffer,
        version_gates=_BUFFER_SHIM_VERSION_GATES,
        rationale=(
            "MUSA deep_ep 1.1.x Buffer rejects NeMo's explicitly_destroy keyword and "
            "does not expose vendor destroy()."
        ),
        strategy=(
            "Replace only fused_a2a.Buffer under deep-ep >=1.1,<1.2 with a subclass "
            "that consumes explicitly_destroy and records unavailable vendor teardown; "
            "decline if vendor already exposes explicit teardown."
        ),
        upstream="NeMo AutoModel 85ba620e components/moe/megatron/fused_a2a.py:Buffer",
        remove_when=(
            "Remove when deep-ep 1.1.x compatibility is retired in favor of DeepEP 2.x."
        ),
    ),
    AttrPatch(
        id=_PERMUTE_ID,
        target=_PERMUTE_TARGET,
        replace=replace_permute,
        rebind_prefixes=("nemo_automodel.components.moe.megatron",),
        version_gates=_support.VERSION_GATES,
        rationale=(
            "MUSA repeated token rows make the default index_select backward "
            "accumulate tokens.grad through unordered index_add_ operations."
        ),
        strategy=(
            "Keep NeMo's routing metadata, but gather through a custom autograd "
            "function whose backward writes unique row/arrival slots and sums "
            "them in a fixed order."
        ),
        upstream="NeMo AutoModel 85ba620e components/moe/megatron/moe_utils.py:permute",
        remove_when=(
            "Remove after the native MUSA repeated-index backward is bitwise "
            "deterministic across repeated training runs."
        ),
    ),
    AttrPatch(
        id=_UNPERMUTE_ID,
        target=_UNPERMUTE_TARGET,
        replace=replace_unpermute,
        rebind_prefixes=("nemo_automodel.components.moe.megatron",),
        requires=(_PERMUTE_ID,),
        version_gates=_support.VERSION_GATES,
        rationale=(
            "The DeepEP combine path calls unpermute with probs=None and BF16 "
            "expert outputs; repeated rows make scatter_add_ order-dependent."
        ),
        strategy=(
            "Reduce each source row through unique dense slots in stable arrival "
            "order, preserving router-weight and dtype boundaries."
        ),
        upstream="NeMo AutoModel 85ba620e components/moe/megatron/moe_utils.py:unpermute",
        remove_when=(
            "Remove after native MUSA repeated-index scatter_add_ is bitwise "
            "deterministic across repeated training runs."
        ),
    ),
)

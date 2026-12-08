"""Module-local MoE adapters for the MUSA stack.

These patches replace names inside ``megatron.core.transformer.moe.moe_utils``
only. The forwarding ``torch`` namespace adapts exactly the kernels the MUSA
stack cannot run (FP64 top-k) and forwards everything else unchanged, so the
upstream routing functions, group-limited top-k and router replay keep their
semantics.

A second family bridges Megatron's TE>=2.7 fused-router symbols (which MT-TE
2.0 binds to ``None``, so every ``moe_router_fusion=True`` model dies on
"fused_topk_with_score_function is not available") to torch_musa_op_extension' fused
router: same call signatures, FP32 math and write-back casting as
TransformerEngine's kernels, reference-accurate semantics.
"""

from __future__ import annotations

import functools
import logging
from typing import Any

from ..._engine import AttrPatch
from ..._engine import compat as _compat
from ...backends import musa_available as _musa_live

__all__ = ["PATCHES"]


logger = logging.getLogger("training_musa_adaptor")


def _fp64_topk(torch, input, k, dim, largest, sorted):
    """Reference top-k for FP64: MUSA's MuDNN TopK has no DOUBLE kernel.

    Take the indices at the input's own precision on CPU (never demote to
    FP32: near-tied scores could reorder), move the discrete indices back to
    the device and gather from the original tensor, so gradients keep flowing
    through it -- indices are discrete and need no gradient.
    """
    if dim is None:
        dim = -1  # torch.topk's documented default
    _, cpu_indices = torch.topk(
        input.detach().cpu(), k=k, dim=dim, largest=largest, sorted=sorted
    )
    indices = cpu_indices.to(input.device)
    return torch.return_types.topk((input.gather(dim, indices), indices))


class _MoeTorchProxy:
    """``torch`` namespace for moe_utils that adapts only broken kernels."""

    def __init__(self, torch):
        self._torch = torch

    def __getattr__(self, name):
        return getattr(self._torch, name)

    def topk(self, input, k, dim=-1, largest=True, sorted=True, *, out=None):
        if out is not None:
            return self._torch.topk(
                input, k, dim=dim, largest=largest, sorted=sorted, out=out
            )
        if (
            input.dtype == self._torch.float64
            and input.device.type == "musa"
            and _musa_live()
        ):
            logger.debug(
                "MoE topk FP64 reference path: shape=%s k=%s dim=%s",
                tuple(input.shape),
                k,
                dim,
            )
            return _fp64_topk(self._torch, input, k, dim, largest, sorted)
        return self._torch.topk(input, k, dim=dim, largest=largest, sorted=sorted)


def _moe_torch_namespace(original: Any) -> Any:
    # Version metadata decides applicability. Import-time kernel probes can
    # initialize the wrong rank's device and leave asynchronous errors behind.
    if _compat.distribution_version("torch-musa") is None:
        return None
    return _MoeTorchProxy(original)


# Dtypes the MT-TE moe permutation kernel accepts. The kernel's own error text
# says "Invalid type for 16 bit", but the measured constraint is the opposite:
# float32 and float64 fail while float16/bfloat16 pass (muDNN
# ``permutation_mask.mu`` rejects the 32/64-bit key). FP8 subclasses are
# untested and deliberately left on the fused path.
def _fused_permute_unsupported(tensor) -> bool:
    """True when the fused permute kernel cannot serve this tensor's dtype."""
    import torch

    if not _musa_live() or tensor.device.type != "musa":
        return False
    return tensor.dtype in (torch.float32, torch.float64)


def _moe_permute_unfused(original: Any) -> Any:
    """Demote the fused MoE permute to upstream's reference implementation.

    ``fused_permute`` (TE ``moe_permute``) aborts in ``nvte_permute_mask`` for
    float32/float64 tokens. Upstream's ``fused=False`` branch is the reference
    implementation with identical semantics, and the paired unpermute patch
    keeps both ends on the same index format.
    """

    @functools.wraps(original)
    def permute(
        tokens,
        routing_map,
        probs=None,
        num_out_tokens=None,
        fused=False,
        drop_and_pad=False,
    ):
        demote = fused and _fused_permute_unsupported(tokens)
        if demote:
            logger.debug(
                "MoE permute unfused fallback: dtype=%s shape=%s",
                tokens.dtype,
                tuple(tokens.shape),
            )
        return original(
            tokens,
            routing_map,
            probs=probs,
            num_out_tokens=num_out_tokens,
            fused=False if demote else fused,
            drop_and_pad=drop_and_pad,
        )

    return permute


def _moe_unpermute_unfused(original: Any) -> Any:
    """Demote the fused MoE unpermute; pairs with the permute fallback."""

    @functools.wraps(original)
    def unpermute(
        permuted_tokens,
        sorted_indices,
        restore_shape,
        probs=None,
        routing_map=None,
        fused=False,
        drop_and_pad=False,
    ):
        demote = fused and _fused_permute_unsupported(permuted_tokens)
        if demote:
            logger.debug(
                "MoE unpermute unfused fallback: dtype=%s", permuted_tokens.dtype
            )
        return original(
            permuted_tokens,
            sorted_indices,
            restore_shape,
            probs=probs,
            routing_map=routing_map,
            fused=False if demote else fused,
            drop_and_pad=drop_and_pad,
        )

    return unpermute


def _moe_permute_unfused_core17(original: Any) -> Any:
    """core 0.17-0.19 adds expert alignment; 0.18 changes its default to zero."""
    import inspect

    align_size = inspect.signature(original).parameters["align_size"].default

    @functools.wraps(original)
    def permute(
        tokens,
        routing_map,
        probs=None,
        num_out_tokens=None,
        fused=False,
        drop_and_pad=False,
        tokens_per_expert=None,
        align_size=align_size,
    ):
        demote = fused and _fused_permute_unsupported(tokens)
        return original(
            tokens,
            routing_map,
            probs=probs,
            num_out_tokens=num_out_tokens,
            fused=False if demote else fused,
            drop_and_pad=drop_and_pad,
            tokens_per_expert=tokens_per_expert,
            align_size=align_size,
        )

    return permute


def _moe_unpermute_unfused_core17(original: Any) -> Any:
    """core 0.17-0.19 restoration, including positional fused and pad offsets."""

    @functools.wraps(original)
    def unpermute(
        permuted_tokens,
        sorted_indices,
        restore_shape,
        probs=None,
        routing_map=None,
        fused=False,
        drop_and_pad=False,
        pad_offsets=None,
    ):
        demote = fused and _fused_permute_unsupported(permuted_tokens)
        return original(
            permuted_tokens,
            sorted_indices,
            restore_shape,
            probs=probs,
            routing_map=routing_map,
            fused=False if demote else fused,
            drop_and_pad=drop_and_pad,
            pad_offsets=pad_offsets,
        )

    return unpermute


def _reviewed_row_reduction(original):
    return not hasattr(original, "__wrapped__")


def _deterministic_routed_tokens(torch, values):
    return (
        type(values) is torch.Tensor
        and values.device.type == "musa"
        and values.dtype == torch.bfloat16
        and values.layout == torch.strided
        and values.ndim == 2
        and values.is_contiguous()
        and torch.are_deterministic_algorithms_enabled()
        and not torch.compiler.is_compiling()
        and not torch._C._are_functorch_transforms_active()
        and torch.autograd.forward_ad._current_level < 0
        and not torch.musa.is_current_stream_capturing()
        and torch.musa.get_device_capability(values.device) == (3, 1)
    )


def _moe_permute_unfused_core20(original):
    """Core 0.20.0/0.20.1 add a fifth result and the batch-invariant map."""
    import torch

    from ...ops.row_lookup import bind_row_lookup, make_stable_row_lookup

    gathered = None
    if _reviewed_row_reduction(original):
        gathered = bind_row_lookup(
            original,
            "tokens",
            "sorted_indices",
            make_stable_row_lookup(torch),
            "index_select",
        )

    @functools.wraps(original)
    def permute(
        tokens,
        routing_map,
        probs=None,
        num_out_tokens=None,
        fused=False,
        drop_and_pad=False,
        tokens_per_expert=None,
        align_size=0,
        return_batch_invariant_inverse_map=False,
    ):
        if (
            fused
            and type(tokens) is torch.Tensor
            and _fused_permute_unsupported(tokens)
            and num_out_tokens is not None
            and tokens.numel() > 0
            and not return_batch_invariant_inverse_map
            and not (
                probs is not None and tokens_per_expert is not None and align_size > 0
            )
        ):
            # The reference path does not insert TE's per-expert alignment pads.
            # Leave aligned layouts and the upstream fused/inverse-map error intact.
            fused = False
        implementation = original
        if (
            gathered is not None
            and not fused
            and not drop_and_pad
            and not return_batch_invariant_inverse_map
            and num_out_tokens is not None
            and torch.is_grad_enabled()
            and _deterministic_routed_tokens(torch, tokens)
            and tokens.requires_grad
            and type(routing_map) is torch.Tensor
            and routing_map.device == tokens.device
            and routing_map.dtype == torch.bool
            and not original.__globals__["is_batch_invariant_mode_enabled"]()
        ):
            # IndexSelectBackward adds one gradient per expert back into the
            # same token row. Keep Core's forward gather and routing metadata.
            implementation = gathered
        return implementation(
            tokens,
            routing_map,
            probs,
            num_out_tokens,
            fused,
            drop_and_pad,
            tokens_per_expert,
            align_size,
            return_batch_invariant_inverse_map,
        )

    return permute


def _moe_unpermute_unfused_core20(original):
    import torch
    from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
        is_batch_invariant_mode_enabled,
    )

    from ...ops.row_lookup import make_stable_row_sum

    row_sum = None
    if _reviewed_row_reduction(original):
        row_sum = make_stable_row_sum(torch)

    @functools.wraps(original)
    def unpermute(
        permuted_tokens,
        sorted_indices,
        restore_shape,
        probs=None,
        routing_map=None,
        fused=False,
        drop_and_pad=False,
        pad_offsets=None,
        batch_invariant_inverse_map=None,
    ):
        if (
            fused
            and type(permuted_tokens) is torch.Tensor
            and permuted_tokens.device.type == "musa"
            and sorted_indices.ndim == 1
            and sorted_indices.dtype == torch.int64
            and pad_offsets is None
            and not is_batch_invariant_mode_enabled()
        ):
            # The reference permutation emits flat token indices. TE emits a 2-D
            # row map (also when aligned expert counts happen to need no padding).
            # Follow the map that was produced, even if expert compute changed dtype.
            fused = False
        if (
            row_sum is not None
            and not fused
            and probs is None
            and not drop_and_pad
            and pad_offsets is None
            and batch_invariant_inverse_map is None
            and _deterministic_routed_tokens(torch, permuted_tokens)
            and type(sorted_indices) is torch.Tensor
            and sorted_indices.device == permuted_tokens.device
            and sorted_indices.dtype == torch.int64
            and not is_batch_invariant_mode_enabled()
            and sorted_indices.layout == torch.strided
            and sorted_indices.is_contiguous()
            and sorted_indices.ndim == 1
            and len(sorted_indices) == len(permuted_tokens)
            and isinstance(restore_shape, (tuple, list))
            and len(restore_shape) == 2
            and permuted_tokens.shape[1] == restore_shape[1] > 0
        ):
            # BF16 index_add_ on S5000 can vary between identical calls under
            # deterministic algorithms. Accumulate each token in input order.
            return row_sum(permuted_tokens, sorted_indices, restore_shape[0])
        return original(
            permuted_tokens,
            sorted_indices,
            restore_shape,
            probs,
            routing_map,
            fused,
            drop_and_pad,
            pad_offsets,
            batch_invariant_inverse_map,
        )

    return unpermute


def _device_fp64_router(original, torch, inp, weight, bias):
    # Core saves the original-precision operands and casts them inside its GEMMs.
    # Its no-bias FP64 branch reaches vendor BLAS; add the bias on-device.
    output = original(inp.contiguous(), weight.contiguous(), None, torch.float64)
    if output.requires_grad:
        output.register_hook(lambda grad: grad.contiguous())
    return output if bias is None else output + bias.to(torch.float64)


def _router_fp64_linear(original):
    device_blas = callable(original.__globals__.get("RouterGatingLinearFunction"))

    @functools.wraps(original)
    def linear(inp, weight, bias, router_dtype):
        import torch

        if (
            inp.device.type != "musa"
            or router_dtype != torch.float64
            or not _musa_live()
        ):
            return original(inp, weight, bias, router_dtype)
        plain = (torch.Tensor, torch.nn.Parameter)
        dtypes = (torch.bfloat16, torch.float32, torch.float64)
        if (
            device_blas
            and type(inp) in plain
            and type(weight) in plain
            and inp.device == weight.device
            and inp.layout == weight.layout == torch.strided
            and not (inp.is_nested or weight.is_nested)
            and inp.dtype in dtypes
            and weight.dtype in dtypes
            and inp.ndim in (2, 3)
            and weight.ndim == 2
            and inp.shape[-1] == weight.shape[1]
            and inp.numel()
            and weight.numel()
            and (
                bias is None
                or (
                    type(bias) in plain
                    and bias.device == inp.device
                    and bias.dtype == weight.dtype
                    and bias.layout == torch.strided
                    and not bias.is_nested
                    and bias.shape == (weight.shape[0],)
                )
            )
            and torch.musa.get_device_capability(inp.device) == (3, 1)
        ):
            return _device_fp64_router(original, torch, inp, weight, bias)
        # Earlier Core and vendor builds retain their verified FP64 path.
        return torch.nn.functional.linear(
            inp.to(device="cpu", dtype=torch.float64),
            weight.to(device="cpu", dtype=torch.float64),
            bias.to(device="cpu", dtype=torch.float64) if bias is not None else None,
        ).to(inp.device)

    return linear


def _torch_musa_op_extension_router_entry_points():
    """Return optional fused-router entry points, declining an absent component.

    Some torch-musa-op-extension builds provide attention/GEMM without a router module.
    Missing that optional component keeps upstream routing. Import failures
    inside a present router module still propagate with their original cause.
    """
    try:
        from torch_musa_op_extension.router import (
            fused_compute_score_for_moe_aux_loss,
            fused_moe_aux_loss,
            fused_topk_with_score_function,
        )
    except ModuleNotFoundError as exc:
        if exc.name not in {
            "torch_musa_op_extension",
            "torch_musa_op_extension.router",
        }:
            raise
        logger.info(
            "torch_musa_op_extension fused router unavailable (%s: %s); Megatron's "
            "moe_router_fusion keeps upstream's TE>=2.7 requirement error",
            type(exc).__name__,
            exc,
        )
        return None
    return (
        fused_topk_with_score_function,
        fused_moe_aux_loss,
        fused_compute_score_for_moe_aux_loss,
    )


def _fused_router_bridge(entry_index: int):
    """Build the replace() for one fused-router symbol.

    Only ever replaces the ``None`` placeholder MT-TE 2.0 leaves behind: a
    real TransformerEngine implementation (TE>=2.7 stacks) wins, the
    DISABLE list can restore upstream, and a
    missing torch_musa_op_extension declines so Megatron's own error surfaces.
    """

    def replace(original: Any) -> Any:
        if original is not None:
            return None
        if not _musa_live():
            return None
        entry_points = _torch_musa_op_extension_router_entry_points()
        if entry_points is None:
            return None
        return entry_points[entry_index]

    return replace


_TOPK_BRIDGE = _fused_router_bridge(0)
_AUX_LOSS_BRIDGE = _fused_router_bridge(1)
_SCORE_BRIDGE = _fused_router_bridge(2)


PATCHES = (
    AttrPatch(
        id="megatron.moe.router-gating.fp64-host",
        rebind_prefixes=("megatron",),
        target="megatron.core.transformer.moe.moe_utils:router_gating_linear",
        # RouterGatingLinearFunction exists from core_v0.13.0 with the same
        # (inp, weight, bias, router_dtype) signature through core_v0.20.1
        # (moe_utils.py:1495; router.py:147 calls all four positionally),
        # the newest release line in the checkout. <0.21 is a conservative
        # check boundary: no core_v0.21 tag exists at audit time.
        version_gates=("megatron-core >=0.13,<0.21",),
        replace=_router_fp64_linear,
        rationale="FP64 router addmm fails in MuDNN RunWithBiasAdd once delayed-wgrad construction succeeds.",
        strategy=(
            "For reviewed Core 0.20.1 on S5000, reuse its no-bias FP64 autograd function with BLAS-compatible "
            "operand and gradient strides, and add a trainable bias on-device. Other supported MUSA FP64 paths "
            "retain the differentiable CPU projection. Other router precisions use upstream."
        ),
        upstream="Megatron-LM megatron/core/transformer/moe/moe_utils.py:RouterGatingLinearFunction",
        remove_when="Remove when native FP64 router projection and gradients pass on MUSA with bias.",
    ),
    AttrPatch(
        id="megatron.moe.topk.fp64-reference",
        rebind_prefixes=("megatron",),
        target="megatron.core.transformer.moe.moe_utils:torch",
        # The fp64-router scenario this proxy protects (RouterGatingLinearFunction
        # with a free-form moe_router_dtype) exists from core_v0.13.0;
        # moe_router_dtype keeps its 'fp64' choice through core_v0.19.0, the
        # newest release line in the checkout.
        version_gates=(
            "megatron-core >=0.13,<0.20",
            "torch_musa >=2.7.1,<2.7.2",
        ),
        replace=_moe_torch_namespace,
        rationale=(
            "MoE routing calls torch.topk on router scores. With "
            "moe_router_dtype='fp64' the scores are float64 and MuDNN's TopK "
            "kernel rejects that type ('TopkOut MUDNN failed in: Run'; muDNN "
            "logs 'Unsupported in data type: DOUBLE'), so every routing step of "
            "the fp64 discrepancy/aux-loss tests fails. The device-side "
            "alternatives (sort, argsort, max-with-indices) fail for float64 "
            "too, so the fallback needs a host-side index pass. Verified on "
            "torch_musa 2.7.1 / muDNN v3107 with Megatron core_v0.16.1."
        ),
        strategy=(
            "Bind moe_utils's module-local torch global to a forwarding proxy "
            "that adapts only topk: for float64 MUSA inputs it takes indices at "
            "the same precision on CPU, moves the discrete indices back and "
            "gathers values from the original tensor so gradients still flow "
            "through it. dim/largest/sorted and the (values, indices) contract "
            "are preserved, out= is delegated, and every other torch attribute "
            "forwards untouched. Non-float64 inputs and non-MUSA runtimes use "
            "the native kernel. "
            "Enable only the audited 2.7.1 vendor line; applying the patch "
            "never allocates tensors, initializes devices or runs a kernel probe."
        ),
        upstream=(
            "NVIDIA/Megatron-LM megatron/core/transformer/moe/moe_utils.py "
            "(_compute_topk, group_limited_topk, capacity top-k)"
        ),
        remove_when=(
            "Remove when MuDNN TopK supports float64 (or the router stops "
            "producing fp64 scores on MUSA): disable this patch id and re-run "
            "transformer/moe/test_moe_layer_discrepancy.py, test_aux_loss.py and "
            "the fp64 routing cases; delete only if the native path passes."
        ),
    ),
    AttrPatch(
        id="megatron.moe.topk.fp64-reference.torch29",
        target="megatron.core.transformer.moe.moe_utils:torch",
        rebind_prefixes=("megatron",),
        replace=_moe_torch_namespace,
        version_gates=(
            "megatron-core >=0.13,<0.21",
            "torch_musa >=2.9.0,<2.14",
        ),
        rationale="The 2.9.0.post1 and 2.13.0.post1 vendor FP64 topk still rejects DOUBLE; probing it while importing Megatron launches device work before rank initialization.",
        strategy="Install the module-local FP64 reference proxy from version metadata alone. Keep FP64 CPU index selection and gather gradients, forwarding all other operations; no runtime capability trial or swallowed kernel error.",
        upstream="The core_v0.13.0 through core_v0.20.1 moe_utils torch namespace and FP64 router callers retain the audited contract. The ms-swift 4.5.3/MUSA 2.9 report records TopkOut MUDNN failure in the old import probe, and the 2.13.0.post1 device probe still rejects float64 topk natively in all three shapes; <2.14 is a conservative check boundary (no 2.14 tag exists at audit time).",
        remove_when="Disable the patch and verify native FP64 topk values, indices and router gradients in a separate diagnostic process on a fixed vendor build before extending support or retiring the reference.",
    ),
    AttrPatch(
        id="megatron.moe.permutation.unfused-musa",
        rebind_prefixes=("megatron",),
        target="megatron.core.transformer.moe.moe_utils:permute",
        # The fused permute branch (fused_permute, drop_and_pad) that this
        # patch demotes exists from core_v0.11.0. Capped at <0.17:
        # core_v0.17.0 adds tokens_per_expert/align_size and its a2a
        # dispatcher passes them, so that contract is carried by the separate
        # core17 variant below.
        version_gates=("megatron-core >=0.11,<0.17.0rc0",),
        replace=_moe_permute_unfused,
        rationale=(
            "The token dispatcher's fused permute calls TE's moe_permute, whose "
            "MUSA kernel (nvte_permute_mask) aborts for float32 tokens with "
            "'Invalid type for 16 bit' despite the 16-bit wording: measured on "
            "torch_musa 2.7.1, float32/float64 fail while float16/bfloat16 pass. "
            "This breaks every MoE a2a-token-dispatcher case that runs with "
            "moe_permute_fusion enabled and non-16-bit activations."
        ),
        strategy=(
            "Demote exactly the fused branch to upstream's own reference "
            "implementation by re-calling the original with fused=False when the "
            "token dtype is a confirmed-broken one on a live MUSA device. "
            "probs/num_out_tokens/drop_and_pad and the (permuted tokens, "
            "permuted probs, sorted indices) contract are unchanged, gradients "
            "flow through upstream's scatter path, and float16/bfloat16/FP8 "
            "inputs keep the fused kernel. Use together with the unpermute patch "
            "so both ends use the same index format."
        ),
        upstream="NVIDIA/Megatron-LM megatron/core/transformer/moe/moe_utils.py:permute",
        remove_when=(
            "Remove when the MUSA TE permutation kernel supports 32-bit inputs: "
            "disable both permutation patch ids and re-run "
            "transformer/moe/test_a2a_token_dispatcher.py forward/backward; "
            "delete only if the fused path passes."
        ),
    ),
    AttrPatch(
        id="megatron.moe.unpermutation.unfused-musa",
        rebind_prefixes=("megatron",),
        target="megatron.core.transformer.moe.moe_utils:unpermute",
        # Same fused-permute envelope as the permute companion (unpermute
        # gains pad_offsets in core_v0.17.0 -- carried by the core17 variant
        # below).
        version_gates=("megatron-core >=0.11,<0.17.0rc0",),
        replace=_moe_unpermute_unfused,
        requires=("megatron.moe.permutation.unfused-musa",),
        rationale=(
            "The fused unpermute uses the same MUSA permutation kernel family as "
            "the fused permute. Restoring tokens must stay on the same index "
            "format as the permute that produced them: mixing a non-fused "
            "permute with the fused unpermute (or vice versa) silently "
            "scrambles token order."
        ),
        strategy=(
            "Demote the fused branch to upstream's reference implementation under "
            "the same dtype condition as the permute patch, keeping probs, "
            "routing_map, restore_shape and drop_and_pad semantics. Declared as "
            "requiring the permute companion so ONLY/DISABLE cannot activate "
            "unpermute without permute; selecting permute alone is not a complete "
            "dispatch/restore compatibility path."
        ),
        upstream="NVIDIA/Megatron-LM megatron/core/transformer/moe/moe_utils.py:unpermute",
        remove_when=(
            "Remove together with megatron.moe.permutation.unfused-musa after the "
            "MUSA TE permutation kernel supports 32-bit inputs and the a2a "
            "dispatcher forward/backward passes on the fused path."
        ),
    ),
    AttrPatch(
        id="megatron.moe.permutation.unfused-musa.core17",
        rebind_prefixes=("megatron",),
        target="megatron.core.transformer.moe.moe_utils:permute",
        # core_v0.17.0 adds tokens_per_expert/align_size to permute and its
        # a2a dispatcher passes them; a separate variant keeps the 0.11-0.16
        # patch simple. Contract unchanged through core_v0.19.2 (the last
        # 0.19 line; core_v0.20.0's diff adds nothing to it). BROKEN from
        # core_v0.20.0: permute gains return_batch_invariant_inverse_map and
        # the a2a dispatcher passes it explicitly (token_dispatcher.py:684 in
        # core_v0.20.1), which this fixed-signature wrapper does not accept.
        # <0.20 is therefore a confirmed contract boundary, not a
        # conservative check line; the 0.20.x contract is handled by the
        # separate .core20 variant below.
        version_gates=("megatron-core >=0.17.0rc0,<0.20",),
        replace=_moe_permute_unfused_core17,
        rationale=(
            "Same MUSA fused-permute abort as the 0.11-0.16 patch, on the "
            "core_v0.17.0+ contract: permute gains tokens_per_expert/align_size "
            "and the a2a dispatcher passes them explicitly, so the earlier "
            "fixed-signature wrapper would TypeError. The MUSA TE permutation "
            "kernel still rejects float32/float64 tokens on this stack."
        ),
        strategy=(
            "Separate variant patch (not a wider signature bolted onto the "
            "validated 0.11-0.16 one): expose the audited core17-19 parameters, "
            "preserve the captured align_size default (-1 in core17, 0 later), "
            "and demote fused for either positional or keyword calls when the "
            "token dtype is a confirmed-broken one on a live MUSA device. "
            "Use together with the core17 unpermute variant."
        ),
        upstream="NVIDIA/Megatron-LM megatron/core/transformer/moe/moe_utils.py:permute",
        remove_when=(
            "Remove when the MUSA TE permutation kernel supports 32-bit inputs: "
            "disable both core17 permutation patch ids and re-run "
            "transformer/moe/test_a2a_token_dispatcher.py forward/backward; "
            "delete only if the fused path passes."
        ),
    ),
    AttrPatch(
        id="megatron.moe.unpermutation.unfused-musa.core17",
        rebind_prefixes=("megatron",),
        target="megatron.core.transformer.moe.moe_utils:unpermute",
        # Same core17 contract as the permute variant (unpermute gains
        # pad_offsets in core_v0.17.0). Contract unchanged through
        # core_v0.19.2. BROKEN from core_v0.20.0: unpermute gains
        # batch_invariant_inverse_map and the a2a dispatcher passes it
        # explicitly (token_dispatcher.py:904 in core_v0.20.1), which this
        # fixed-signature wrapper does not accept. <0.20 is therefore a
        # confirmed contract boundary; the 0.20.x contract is handled by the
        # separate .core20 variant below.
        version_gates=("megatron-core >=0.17.0rc0,<0.20",),
        replace=_moe_unpermute_unfused_core17,
        requires=("megatron.moe.permutation.unfused-musa.core17",),
        rationale=(
            "The fused unpermute uses the same MUSA permutation kernel family "
            "as the fused permute, and core_v0.17.0 adds pad_offsets to its "
            "signature. Restoring tokens must stay on the same index format as "
            "the permute that produced them: mixing a non-fused permute with "
            "the fused unpermute (or vice versa) silently scrambles token order."
        ),
        strategy=(
            "Separate variant patch paired with the core17 permute fallback: "
            "expose the audited pad_offsets signature and demote positional "
            "or keyword fused under the same dtype condition. Requires core17 "
            "permute variant so ONLY/DISABLE cannot activate unpermute without "
            "permute."
        ),
        upstream="NVIDIA/Megatron-LM megatron/core/transformer/moe/moe_utils.py:unpermute",
        remove_when=(
            "Remove together with megatron.moe.permutation.unfused-musa.core17 "
            "after the MUSA TE permutation kernel supports 32-bit inputs and "
            "the a2a dispatcher forward/backward passes on the fused path."
        ),
    ),
    AttrPatch(
        id="megatron.moe.permutation.unfused-musa.core20",
        rebind_prefixes=("megatron",),
        target="megatron.core.transformer.moe.moe_utils:permute",
        version_gates=("megatron-core >=0.20,<0.21",),
        replace=_moe_permute_unfused_core20,
        rationale="The MUSA TE permutation kernel rejects FP32/FP64. Core 0.20 added an inverse map.",
        strategy="Use the five-result reference for unaligned FP32/FP64 routing. On S5000 keep eager deterministic BF16 index_select and accumulate its repeated expert gradients per token in input order in FP32.",
        upstream="NVIDIA/Megatron-LM core_v0.20.0/0.20.1 moe_utils.permute and token_dispatcher.py",
        remove_when="Native TE passes the FP32/FP64 AllToAll permutation checks and repeated BF16 gather gradients are bitwise stable on S5000.",
    ),
    AttrPatch(
        id="megatron.moe.unpermutation.unfused-musa.core20",
        rebind_prefixes=("megatron",),
        target="megatron.core.transformer.moe.moe_utils:unpermute",
        version_gates=("megatron-core >=0.20,<0.21",),
        replace=_moe_unpermute_unfused_core20,
        requires=("megatron.moe.permutation.unfused-musa.core20",),
        rationale="The reference dispatcher's flat indices require the matching scatter for correct token order and gradients.",
        strategy="Select the matching index layout. For deterministic eager BF16 unweighted flat maps on S5000, sum contributions per token in a fixed order in FP32. Preserve batch-invariant routing and its inverse map.",
        upstream="NVIDIA/Megatron-LM core_v0.20.0/0.20.1 moe_utils.unpermute and token_dispatcher.py",
        remove_when="Native deterministic BF16 unpermutation gives repeatable results on S5000 and the paired Core 0.20 forward permutation fallback is retired.",
    ),
    AttrPatch(
        id="megatron.moe.fused-router.topk-with-score-function",
        rebind_prefixes=("megatron",),
        target="megatron.core.extensions.transformer_engine:fused_topk_with_score_function",
        # The TE>=2.7 fused-router import guards (and the moe_router_fusion
        # config that consumes them) exist from core_v0.14.0; the same
        # is_te_min_version('2.7.0.dev') guard is still in place at
        # core_v0.19.0, the newest release line in the checkout.
        version_gates=("megatron-core >=0.14,<0.20",),
        replace=_TOPK_BRIDGE,
        rationale=(
            "Megatron's moe_router_fusion path calls TE>=2.7's "
            "fused_topk_with_score_function for every routing step "
            "(moe_utils.topk_softmax_with_capacity, fused=True). MT-TE 2.0 "
            "binds the symbol to None under its is_te_min_version('2.7.0.dev') "
            "import guard, so 12 megatron-FSDP cases and any "
            "moe_router_fusion=True training die on 'fused_topk_with_score_"
            "function is not available. Please install TE >= 2.6.0'."
        ),
        strategy=(
            "Bridge the None placeholder to torch_musa_op_extension' fused router "
            "(torch_musa_op_extension.router.fused_topk_with_score_function): identical "
            "keyword signature, TransformerEngine's precision contract (FP32 "
            "math, write-back cast, sigmoid expert_bias steering selection "
            "only, post-softmax over the selected scores, group-limited "
            "routing, 1e-20 sigmoid epsilon) and differentiable probabilities "
            "through the reference composition; torch_musa_op_extension' own tests pin "
            "it bit-exactly against Megatron's reference math. Only replaces "
            "the None placeholder -- a real TE>=2.7 implementation wins; "
            "disabling these router patches and a missing "
            "torch_musa_op_extension both decline to keep upstream's error."
        ),
        upstream=(
            "NVIDIA/Megatron-LM megatron/core/transformer/moe/moe_utils.py:"
            "topk_softmax_with_capacity; TransformerEngine pytorch/router.py"
        ),
        remove_when=(
            "Remove when MT-TransformerEngine ships the fused router: disable "
            "this id and re-run the moe_router_fusion cases (megatron-FSDP "
            "test_mcore_fully_sharded_data_parallel, transformer/moe router "
            "tests); delete only if the native symbols pass."
        ),
    ),
    AttrPatch(
        id="megatron.moe.fused-router.moe-aux-loss",
        rebind_prefixes=("megatron",),
        target="megatron.core.extensions.transformer_engine:fused_moe_aux_loss",
        # Same TE>=2.7 fused-router guard envelope as the topk bridge
        # (core_v0.14.0; verified through core_v0.19.0).
        version_gates=("megatron-core >=0.14,<0.20",),
        replace=_AUX_LOSS_BRIDGE,
        rationale=(
            "The same TE>=2.7 import guard leaves fused_moe_aux_loss as None; "
            "moe_utils.switch_load_balancing_loss_func(fused=True) raises for "
            "every moe_router_fusion model with a nonzero moe_aux_loss_coeff."
        ),
        strategy=(
            "Bridge the None placeholder to torch_musa_op_extension' "
            "fused_moe_aux_loss (same keyword signature, FP32 accumulation, "
            "probs-dtype write-back, int or 0-dim-tensor total_num_tokens for "
            "graph-safe replays, differentiable). Same decline rules as the "
            "topk bridge."
        ),
        upstream=(
            "NVIDIA/Megatron-LM megatron/core/transformer/moe/moe_utils.py:"
            "switch_load_balancing_loss_func; TransformerEngine "
            "pytorch/router.py:fused_moe_aux_loss"
        ),
        remove_when=(
            "Remove together with megatron.moe.fused-router."
            "topk-with-score-function after MT-TransformerEngine ships the "
            "fused router."
        ),
    ),
    AttrPatch(
        id="megatron.moe.fused-router.score-for-aux-loss",
        rebind_prefixes=("megatron",),
        target="megatron.core.extensions.transformer_engine:"
        "fused_compute_score_for_moe_aux_loss",
        # Same TE>=2.7 fused-router guard envelope as the topk bridge
        # (core_v0.14.0; verified through core_v0.19.0).
        version_gates=("megatron-core >=0.14,<0.20",),
        replace=_SCORE_BRIDGE,
        rationale=(
            "The same TE>=2.7 import guard leaves "
            "fused_compute_score_for_moe_aux_loss as None; "
            "moe_utils.compute_routing_scores_for_aux_loss(fused=True) raises "
            "for sequence-aux-loss routers under moe_router_fusion."
        ),
        strategy=(
            "Bridge the None placeholder to torch_musa_op_extension' "
            "fused_compute_score_for_moe_aux_loss (routing map + FP32 "
            "normalized scores, differentiable scores). Same decline rules as "
            "the topk bridge."
        ),
        upstream=(
            "NVIDIA/Megatron-LM megatron/core/transformer/moe/moe_utils.py:"
            "compute_routing_scores_for_aux_loss; TransformerEngine "
            "pytorch/router.py:fused_compute_score_for_moe_aux_loss"
        ),
        remove_when=(
            "Remove together with megatron.moe.fused-router."
            "topk-with-score-function after MT-TransformerEngine ships the "
            "fused router."
        ),
    ),
)

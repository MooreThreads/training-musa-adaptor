"""MUSA block FP8 linear with audited dynamic/static v4 contracts."""

from __future__ import annotations

import functools
import inspect
from typing import Any

from ..._engine import AttrPatch

# HF targets/callers match v5.16.1; public Torch operations and unchanged
# DeepSpeed partitioner re-audited on the 2.9.0.post1 image. <2.9.1 remains
# a conservative review boundary; see IMAGE_VERSION_GATE_AUDIT_2026-10-19.md.


def _native_loader(loader: Any) -> bool:
    """Recognize the audited plain loader before capturing provider ownership."""
    return (
        inspect.isfunction(loader)
        and loader.__module__ == "transformers.integrations.finegrained_fp8"
        and loader.__name__ == "load_finegrained_fp8_kernel"
        and loader is inspect.unwrap(loader)
    )


def _declares_output_dtype(original: Any) -> bool:
    """Whether the captured linear still exposes the removed ``output_dtype``.

    Transformers 5.16.1 declared ``output_dtype`` behind ``@deprecate_kwarg`` and
    already ignored it; 5.17.0 removed the parameter with the decorator, so the
    only contract difference is the declaration.  ``inspect.signature`` follows
    the decorator's ``__wrapped__`` to the audited parameter list.
    """
    try:
        return "output_dtype" in inspect.signature(original).parameters
    except (TypeError, ValueError):
        return False


def _decode_block_scale(torch: Any, scales: Any) -> Any:
    """Decode E8M0 bytes on device without invoking an unsupported float cast."""
    if scales.dtype == torch.float32:
        return scales
    code = scales.view(torch.uint8).to(torch.int32)
    # E8M0 b encodes 2**(b-127); zero is the FP32 subnormal 2**-127,
    # while 255 is NaN. Other codes are exactly the FP32 exponent field.
    bits = code << 23
    bits = torch.where(code == 0, 1 << 22, bits)
    bits = torch.where(code == 255, 0x7F800001, bits)
    return bits.view(torch.float32)


def _make_block_matmul(torch: Any, *, static: bool, tensor_wide: bool = False) -> Any:
    class BlockMatmul(torch.autograd.Function):
        @staticmethod
        def forward(ctx, input, weight, scales, activation_scale, block_n, block_k):
            # The upstream opaque triton_op has no core backward formula.
            # Keep bias outside this boundary so bias-only gradients still work.
            with torch.autocast("musa", enabled=False):
                scales = _decode_block_scale(torch, scales)
                rows = input.reshape(-1, input.shape[-1]).float()
                static_scale = activation_scale.reshape(()).float() if static else None
                output = torch.zeros(
                    (*input.shape[:-1], weight.shape[0]),
                    device=input.device,
                    dtype=torch.float32,
                )
                flat_output = output.view(-1, weight.shape[0])
                row_scale = rows.abs().amax(-1) / 448.0 if tensor_wide else None
                for start in range(0, weight.shape[1], block_k):
                    values = rows[:, start : start + block_k]
                    if static:
                        # CUDA v4 uses cvt.rn.satfinite.e4m3: overflow saturates,
                        # whereas a raw Torch E4M3 cast would produce NaN.
                        quantized = (
                            (values / static_scale)
                            .clamp(-448, 448)
                            .to(torch.float8_e4m3fn)
                            .float()
                        )
                    else:
                        if row_scale is not None:
                            raw_scale = row_scale
                        else:
                            raw_scale = values.abs().amax(-1) / 448.0
                        quantized = (
                            (values / raw_scale.clamp_min(1e-12)[:, None])
                            .to(torch.float8_e4m3fn)
                            .float()
                        )
                    for column in range(0, weight.shape[0], block_n):
                        block = weight[
                            column : column + block_n, start : start + block_k
                        ]
                        product = quantized @ block.float().t()
                        if not static and not tensor_wide:
                            product = product * raw_scale[:, None]
                        if not tensor_wide:
                            product = (
                                product * scales[column // block_n, start // block_k]
                            )
                        flat_output[:, column : column + block_n].add_(product)
                if row_scale is not None:
                    flat_output.mul_(row_scale[:, None]).mul_(scales.reshape(()))
                if static_scale is not None:
                    output.mul_(static_scale)
                return output.to(input.dtype)

        @staticmethod
        def backward(ctx, grad_output):
            raise RuntimeError(
                "MUSA finegrained FP8 block matmul has no registered autograd formula"
            )

    return BlockMatmul


def _replace_linear(original: Any, *, static: bool, tensor_wide: bool = False) -> Any:
    import torch

    namespace = getattr(inspect.unwrap(original), "__globals__", {})
    loader = namespace.get("load_finegrained_fp8_kernel")
    if not _native_loader(loader) or "_FINEGRAINED_FP8" not in namespace:
        return None
    plain = (torch.Tensor, torch.nn.Parameter)

    BlockMatmul = _make_block_matmul(torch, static=static, tensor_wide=tensor_wide)

    def run(
        input,
        weight,
        weight_scale_inv,
        block_size,
        bias,
        activation_scale,
        output_dtype,
        delegate,
    ):
        supported = (
            namespace.get("load_finegrained_fp8_kernel") is loader
            and namespace.get("_FINEGRAINED_FP8") is None
            and all(
                type(tensor) in plain for tensor in (input, weight, weight_scale_inv)
            )
            and all(
                tensor.layout == torch.strided and not tensor.is_nested
                for tensor in (input, weight, weight_scale_inv)
            )
            and input.device.type == "musa"
            and weight.device == input.device == weight_scale_inv.device
            and input.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and weight.dtype == torch.float8_e4m3fn
            and (
                weight_scale_inv.dtype == torch.float32
                or (
                    not static
                    and not tensor_wide
                    and weight_scale_inv.dtype == getattr(torch, "float8_e8m0fnu", None)
                )
            )
            and input.ndim >= 2
            and weight.ndim == 2
            and input.shape[-1] == weight.shape[-1]
            and input.numel() > 0
            and weight.numel() > 0
            and input.is_contiguous()
            and weight.is_contiguous()
            and (
                (
                    type(activation_scale) in plain
                    and activation_scale.device == input.device
                    and activation_scale.layout == torch.strided
                    and not activation_scale.is_nested
                    and activation_scale.dtype
                    in (torch.float16, torch.bfloat16, torch.float32)
                    and activation_scale.numel() == 1
                )
                if static
                else activation_scale is None
            )
        )
        if supported:
            if tensor_wide:
                supported = (
                    activation_scale is None
                    and weight_scale_inv.numel() == 1
                    and (
                        block_size is None
                        or (
                            type(block_size) in (tuple, list)
                            and len(block_size) == 2
                            and all(type(size) is int for size in block_size)
                            and tuple(block_size) == tuple(weight.shape)
                        )
                    )
                )
            else:
                supported = (
                    type(block_size) in (tuple, list)
                    and len(block_size) == 2
                    and all(
                        type(size) is int and size in (32, 64, 128, 256)
                        for size in block_size
                    )
                    and tuple(block_size) != tuple(weight.shape)
                    and weight_scale_inv.shape
                    == (
                        (weight.shape[0] + block_size[0] - 1) // block_size[0],
                        (weight.shape[1] + block_size[1] - 1) // block_size[1],
                    )
                )
        if not supported:
            return delegate(
                input,
                weight,
                weight_scale_inv,
                block_size,
                bias,
                activation_scale,
                output_dtype,
            )
        tile = (128, 128) if tensor_wide else block_size
        output = BlockMatmul.apply(
            input, weight, weight_scale_inv, activation_scale, *tile
        )
        if bias is not None:
            output.add_(bias)
        return output

    if _declares_output_dtype(original):

        def delegate(
            input,
            weight,
            weight_scale_inv,
            block_size,
            bias,
            activation_scale,
            output_dtype,
        ):
            # Supported 5.16.1 already ignores this argument and suppresses its
            # post-5.16 deprecation notice. Positional forwarding retains that
            # supported contract, not keyword provenance for older warning policies.
            return original(
                input,
                weight,
                weight_scale_inv,
                block_size,
                bias,
                activation_scale,
                output_dtype,
            )

        @functools.wraps(original)
        def linear(
            input,
            weight,
            weight_scale_inv,
            block_size=None,
            bias=None,
            activation_scale=None,
            output_dtype=None,
        ):
            return run(
                input,
                weight,
                weight_scale_inv,
                block_size,
                bias,
                activation_scale,
                output_dtype,
                delegate,
            )

    else:

        def delegate(
            input,
            weight,
            weight_scale_inv,
            block_size,
            bias,
            activation_scale,
            output_dtype,
        ):
            # 5.17.0 removed the deprecated declaration, so the forwarded call must
            # not carry it; passing it would break the audited rejection behavior.
            return original(
                input, weight, weight_scale_inv, block_size, bias, activation_scale
            )

        @functools.wraps(original)
        def linear(
            input,
            weight,
            weight_scale_inv,
            block_size=None,
            bias=None,
            activation_scale=None,
        ):
            return run(
                input,
                weight,
                weight_scale_inv,
                block_size,
                bias,
                activation_scale,
                None,
                delegate,
            )

    return linear


def replace_linear(original: Any) -> Any:
    return _replace_linear(original, static=False)


def replace_static_linear(original: Any) -> Any:
    return _replace_linear(original, static=True)


# Version audit: the kernels clause extends to <0.20 for all four
# fp8 patches (tags v0.16.0-v0.19.1 checked; no v0.20 tag exists). The
# factories and run-time guards probe only the transformers finegrained_fp8
# namespace and import nothing from kernels. Within the transformers window,
# kernels 0.18.x/0.19.x are rejected by transformers' own
# [0.16.0,0.17.0)/[0.17.0,0.18.0) acceptance check and 0.16.x/0.17.x stay
# opt-out by default, so _FINEGRAINED_FP8 stays None and the fallback must
# apply; once a kernel actually loads the sentinel is set and the wrappers
# delegate by design (live probe on the 5.17.0/0.19.1 stack: module imports
# fine, finegrained_fp8_linear raises at call time).
PATCHES: tuple[AttrPatch, ...] = (
    AttrPatch(
        id="transformers.fp8.dynamic-block-musa",
        target="transformers.integrations.finegrained_fp8:finegrained_fp8_linear",
        replace=replace_linear,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "kernels >=0.16,<0.20",
        ),
        rationale="The current Hub v4 has no MUSA build for block FP8 linear, although MUSA supports the constituent E4M3 casts and FP32 matrix operations.",
        strategy="Select before execution for plain contiguous MUSA activations/E4M3 weights with FP32 or exactly decoded UE8M0 dynamic block scales, supported power-of-two blocks and no loaded/overridden provider. Quantize activations per row/K block, accumulate scaled FP32 products, cast before bias addition. Keep core backward rejection and bias-only autograd; delegate other formats, providers, layouts and tensor-wide/static routes. No retry after execution failure.",
        upstream="HF finegrained_fp8_linear/loader audited 5.15.1/5.16.1/5.17.0/5.18.0/5.19.0 (5.17.0 removes the deprecated output_dtype declaration, bound per captured signature); kernel v4 3c8fcc86c0e42b7abe5bcf666d3a3afdce93a0e8 dynamic block quantization; source audit and independent reference in FP8 kernel assessment.",
        remove_when="Remove when the supported stack provides a validated MUSA kernel; verify activation quantization, output/bias ordering, provider ownership, core backward rejection, bias gradients, AMP and original linear cases without this decomposition.",
    ),
)


PATCHES += (
    AttrPatch(
        id="transformers.fp8.static-block-musa",
        target="transformers.integrations.finegrained_fp8:finegrained_fp8_linear",
        replace=replace_static_linear,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "kernels >=0.16,<0.20",
        ),
        rationale="The missing MUSA Hub build also blocks calibrated static-activation FP8 linears; static quantization differs from the dynamic block formula.",
        strategy="Select plain MUSA E4M3/block-FP32 inputs and a single FP16/BF16/FP32 activation scale before execution, respecting loaded/replaced providers. Saturate normalized activations to finite E4M3 range, accumulate per-block weight-scaled FP32 products, then multiply the static scale once before output casting and external bias. Preserve core backward rejection, bias gradients and unsupported-route delegation; no retry.",
        upstream="HF 5.15.1/5.16.1/5.17.0/5.18.0/5.19.0 linear/loader audit (5.17.0 drops the deprecated output_dtype declaration); finegrained-fp8 v3/v4 static block implementation and Triton 3.2 NVIDIA satfinite E4M3 lowering; source evidence in FP8 static record.",
        remove_when="Remove when a native MUSA static block kernel passes saturation, zero/nonfinite scales, output/bias ordering, ownership and gradient-boundary tests without this composition.",
    ),
)


def replace_tensor_linear(original: Any) -> Any:
    return _replace_linear(original, static=False, tensor_wide=True)


PATCHES += (
    AttrPatch(
        id="transformers.fp8.tensor-scale-musa",
        target="transformers.integrations.finegrained_fp8:finegrained_fp8_linear",
        replace=replace_tensor_linear,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "kernels >=0.16,<0.20",
        ),
        rationale="The unavailable MUSA Hub build also blocks E4M3 linear layers with a single weight scale and per-token activation quantization.",
        strategy="For the audited plain MUSA inputs, one FP32 weight scale and None/full-weight block size without explicit activation_scale, quantize each full activation row once semantically, accumulate raw FP32 products in bounded weight tiles, then apply row and weight scales once. Preserve loaded/replaced providers, output/bias ordering and backward boundaries. Explicit activation scales and other formats delegate without retry.",
        upstream="HF 5.15.1/5.16.1/5.17.0/5.18.0/5.19.0 target audit (5.17.0 drops the deprecated output_dtype declaration); official kernel v4 3c8fcc86c0e42b7abe5bcf666d3a3afdce93a0e8 matmul_2d, tensor-dynamic matmul and fp8_act_quant(A,K), compared with v3.",
        remove_when="Remove when native MUSA tensor-scale FP8 preserves full-row quantization, scalar-scale/output ordering and gradient/provider contracts; static per-tensor and other formats are outside this patch.",
    ),
)


def _expert_forward(original: Any, owner: Any, matmul: Any, *, grouped: bool) -> Any:
    import sys

    import torch

    namespace = original.__globals__
    loader = namespace["load_finegrained_fp8_kernel"]
    plain = (torch.Tensor, torch.nn.Parameter)
    gate = owner._apply_gate
    activation_forward: dict[Any, Any] = {
        cls: cls.forward
        for cls in (
            torch.nn.SiLU,
            torch.nn.ReLU,
            torch.nn.GELU,
            torch.nn.Tanh,
            torch.nn.Sigmoid,
        )
    }

    # HF maps "silu" to this already-imported, kernel-decorated class;
    # torch.nn.SiLU is its "swish" entry. Do not instantiate or kernelize it.
    hf_silu = getattr(
        sys.modules.get("transformers.activations"), "SiLUActivation", None
    )
    hf_forward = getattr(hf_silu, "forward", None)
    if (
        isinstance(hf_silu, type)
        and issubclass(hf_silu, torch.nn.Module)
        and hf_silu.__module__ == "transformers.activations"
        and hf_silu.__name__ == "SiLUActivation"
        and callable(hf_forward)
    ):
        activation_forward[hf_silu] = hf_forward

    @functools.wraps(original)
    def forward(self, hidden_states, top_k_index, top_k_weights):
        def delegate():
            return original(self, hidden_states, top_k_index, top_k_weights)

        if (
            type(self) is not owner
            or namespace.get("load_finegrained_fp8_kernel") is not loader
            or namespace.get("_FINEGRAINED_FP8") is not None
            or getattr(self, "activation_scheme", None) != "dynamic"
            or type(getattr(self, "has_gate", None)) is not bool
            or type(getattr(self, "num_experts", None)) is not int
            or self.num_experts <= 0
        ):
            return delegate()
        activation: Any = getattr(self, "act_fn", None)
        if (
            type(activation) not in activation_forward
            or getattr(activation.forward, "__func__", None)
            is not activation_forward[type(activation)]
            or getattr(activation, "inplace", False) is not False
        ):
            return delegate()
        block: Any = getattr(self, "block_size", None)
        if (
            type(block) not in (tuple, list)
            or len(block) != 2
            or any(type(n) is not int or n not in (32, 64, 128, 256) for n in block)
            or (
                self.has_gate
                and getattr(self._apply_gate, "__func__", None) is not gate
            )
        ):
            return delegate()
        up: Any = getattr(self, "gate_up_proj" if self.has_gate else "up_proj", None)
        up_scale: Any = getattr(
            self,
            "gate_up_proj_scale_inv" if self.has_gate else "up_proj_scale_inv",
            None,
        )
        down: Any = getattr(self, "down_proj", None)
        down_scale: Any = getattr(self, "down_proj_scale_inv", None)
        tensors = (
            hidden_states,
            top_k_index,
            top_k_weights,
            up,
            up_scale,
            down,
            down_scale,
        )
        if (
            not all(type(t) in plain for t in tensors)
            or not all(t.layout == torch.strided and not t.is_nested for t in tensors)
            or hidden_states.device.type != "musa"
            or not all(t.device == hidden_states.device for t in tensors)
            or hidden_states.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or hidden_states.ndim != 2
            or hidden_states.numel() == 0
            or top_k_index.ndim != 2
            or top_k_index.shape[0] != hidden_states.shape[0]
            or top_k_index.shape[1] == 0
            or top_k_index.dtype not in (torch.int32, torch.int64)
            or top_k_weights.shape != top_k_index.shape
            or top_k_weights.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or top_k_weights.requires_grad
        ):
            return delegate()
        bn, bk = block
        for weight, scale in ((up, up_scale), (down, down_scale)):
            if (
                weight.dtype != torch.float8_e4m3fn
                or scale.dtype
                not in (torch.float32, getattr(torch, "float8_e8m0fnu", None))
                or weight.ndim != 3
                or weight.shape[0] != self.num_experts
                or not weight.is_contiguous()
                or weight.shape[1] == 0
                or weight.shape[2] == 0
                or weight.shape[1] % bn
                or weight.shape[2] % bk
                or tuple(weight.shape[1:]) == (bn, bk)
                or tuple(scale.shape)
                != (self.num_experts, weight.shape[1] // bn, weight.shape[2] // bk)
            ):
                return delegate()
        if (
            up.shape[2] != hidden_states.shape[1]
            or down.shape[1] != hidden_states.shape[1]
            or up.shape[1] != down.shape[2] * (2 if self.has_gate else 1)
        ):
            return delegate()

        count, top_k = top_k_index.shape
        ids = top_k_index.reshape(-1)
        # Preserve all non-local sentinels as E, while native index_select
        # rejects negative routing indices instead of silently zeroing them.
        ids = torch.index_select(
            torch.arange(self.num_experts + 1, device=ids.device),
            0,
            ids.clamp_max(self.num_experts).long(),
        )
        routing = top_k_weights.reshape(-1)
        if grouped:
            ids, perm = torch.sort(ids)
            selected = hidden_states[perm // top_k]
            routing = routing[perm]
        else:
            selected = hidden_states.repeat_interleave(top_k, dim=0)

        def project(inputs, weights, scales):
            # Fixed-size masks avoid nonzero/count transfers and keep graph
            # replay valid when routing values change. Cost scales with E*S.
            output = torch.zeros(
                inputs.shape[0],
                weights.shape[1],
                device=inputs.device,
                dtype=inputs.dtype,
            )
            for expert in range(self.num_experts):
                value = matmul.apply(
                    inputs, weights[expert], scales[expert], None, bn, bk
                )
                output = torch.where((ids == expert)[:, None], value, output)
            return output

        projected = project(selected, up, up_scale)
        projected = (
            self._apply_gate(projected) if self.has_gate else self.act_fn(projected)
        )
        projected = project(projected, down, down_scale)
        weighted = projected * routing.to(projected.dtype)[:, None]
        weighted = weighted.masked_fill((ids >= self.num_experts)[:, None], 0)
        if grouped:
            inverse = torch.empty_like(perm)
            inverse[perm] = torch.arange(perm.numel(), device=perm.device)
            weighted = weighted[inverse]
        return (
            weighted.view(count, top_k, hidden_states.shape[1])
            .sum(1)
            .to(hidden_states.dtype)
        )

    return forward


def replace_expert_lookup(original: Any) -> Any:
    """Adapt native registry selections without mutating shared registrations."""
    import sys

    import torch

    name = "transformers.integrations.finegrained_fp8"
    module = sys.modules.get(name)
    if module is None:
        return None
    owner = getattr(module, "FP8Experts", None)
    interface = getattr(module, "FP8ExpertsInterface", None)
    owner_gate = getattr(owner, "_apply_gate", None)
    loader = getattr(module, "load_finegrained_fp8_kernel", None)
    if (
        not isinstance(owner, type)
        or not isinstance(interface, type)
        or owner.__module__ != name
        or interface.__module__ != name
        or not inspect.isfunction(owner_gate)
        or owner_gate.__module__ != name
        or owner_gate is not inspect.unwrap(owner_gate)
        or not _native_loader(loader)
        or not hasattr(module, "_FINEGRAINED_FP8")
    ):
        return None
    native = {}
    replacements = {}
    matmul = _make_block_matmul(torch, static=False)
    for key, grouped in (("batched_mm", False), ("grouped_mm", True)):
        fn = getattr(module, f"fp8_{key}_experts_forward", None)
        if (
            not inspect.isfunction(fn)
            or fn.__module__ != name
            or fn is not inspect.unwrap(fn)
        ):
            return None
        native[key] = fn
        replacements[key] = _expert_forward(fn, owner, matmul, grouped=grouped)

    registry_type: Any = interface

    @functools.wraps(original)
    def lookup(self, key):
        selected = original(self, key)
        if (
            type(self) is registry_type
            and key not in self._local_mapping
            and key in native
            and selected is native[key]
        ):
            return replacements[key]
        return selected

    return lookup


PATCHES += (
    AttrPatch(
        id="transformers.fp8.experts-block-musa",
        target="transformers.integrations.finegrained_fp8:FP8ExpertsInterface.__getitem__",
        replace=replace_expert_lookup,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "kernels >=0.16,<0.20",
        ),
        rationale="Native FP8 grouped/batched model dispatch has no matching MUSA Hub provider. Module functions are retained by the expert registry, so patching their names alone misses model execution.",
        strategy="Wrap only native registry selections; preserve local/global overrides and shared mapping ownership. Preflight plain MUSA dynamic E4M3 block-aligned tensors and delegate unsupported requests or loaded/replaced providers without probing or catching errors. Decode UE8M0 scale bytes to FP32 on device when needed, then compose fixed-shape per-expert FP32 block projections and native gating, ordering and reduction; preserve core backward rejection. Routing-weight gradients, tensor-wide/MX/FP4/static formats delegate. Direct helper calls remain native.",
        upstream="HF 5.15.1/5.16.1/5.17.0/5.18.0/5.19.0 expert/registry audit; 5.16 removes to_local, while registry retains function objects; 5.17.0-5.18.0 make the sentinel mask expert-parallel-only inside the delegated native forwards. Official finegrained-fp8 v4 3c8fcc86c0e42b7abe5bcf666d3a3afdce93a0e8 aligned block, quantization, sentinel and opaque autograd contracts.",
        remove_when="Remove when a MUSA provider preserves the recorded expert quantization, provider/registry ownership, gradient boundaries and graph replay without the E*S projection cost.",
    ),
)

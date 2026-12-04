"""Normalize an absent optional kernels User-Agent before Hub header building.

With HF_HUB_DISABLE_TELEMETRY=1, kernels 0.16.2 passes an empty string to
HfApi. The installed Hub appends a separator and emits an illegal trailing
space. No credential, trust flag, repository or backend policy is modified.
"""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch

# HF targets/callers match v5.16.1; public Torch operations and unchanged
# DeepSpeed partitioner re-audited on the 2.9.0.post1 image. <2.9.1 remains
# a conservative review boundary; see IMAGE_VERSION_GATE_AUDIT_2026-10-19.md.


def replace_api_factory(original: Any) -> Any:
    import torch

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        return None

    @functools.wraps(original)
    def create(user_agent=None):
        api = original(user_agent=user_agent)
        if api.user_agent == "":
            api.user_agent = None
        return api

    return create


PATCHES: tuple[AttrPatch, ...] = (
    AttrPatch(
        id="transformers.hub-kernels.empty-user-agent",
        target="kernels.utils:_get_hf_api",
        replace=replace_api_factory,
        version_gates=(
            "kernels >=0.16,<0.17",
            "huggingface_hub >=1.31,<2.3",
        ),
        rationale="With telemetry disabled, the installed kernels/Hub pair creates a User-Agent with trailing whitespace and fails HTTP validation before publisher or build lookup.",
        strategy="Normalize only the empty optional user_agent on the returned HfApi to None on MUSA; preserve object identity, arguments, credentials, nonempty metadata, trust checks and all exceptions. Deployment is pinned to the reproduced dependency pair.",
        upstream="huggingface/kernels v0.15.2-v0.16.2 kernels/src/kernels/utils.py:_get_hf_api; huggingface_hub 1.31.0 and 2.2.0 utils/_headers.py:_http_user_agent (both keep an empty user_agent component, verified live on 2.2.0). The upper bound stops before an unaudited 2.3 line; round report source audit",
        remove_when="Remove when telemetry-disabled kernel metadata lookup builds a legal header without this normalization on the supported dependency pair.",
    ),
)


def replace_causal_conv_mapping(original: Any) -> Any:
    """Restore the Mamba causal-conv Hub mapping expected by 5.16 kernel callers."""
    import torch

    musa = getattr(torch, "musa", None)
    if musa is None or not musa.is_available() or not isinstance(original, dict):
        return None
    if "causal-conv1d" in original:
        return None
    mapping = dict(original)
    mapping["causal-conv1d"] = {
        "repo_id": "kernels-community/causal-conv1d",
        "version": 1,
    }
    return mapping


PATCHES += (
    AttrPatch(
        id="transformers.hub-kernels.causal-conv1d-mapping",
        target="transformers.integrations.hub_kernels:_HUB_KERNEL_MAPPING",
        replace=replace_causal_conv_mapping,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "kernels >=0.16,<0.17",
        ),
        rationale=(
            "Transformers 5.16.1's lazy loader and Mamba2 kernel callers still "
            "request causal-conv1d, but this source snapshot omits its Hub mapping, "
            "so the loader returns None before consulting get_kernel."
        ),
        strategy=(
            "On MUSA, copy the captured mapping and add only the causal-conv1d "
            "repository/version entry. Preserve existing entries, caller mapping "
            "overrides, non-MUSA processes and all loader errors."
        ),
        upstream=(
            "Transformers 5.15.1-5.19.0 integrations.hub_kernels lazy_load_kernel and "
            "models.mamba2 kernelized function names; the 5.19.0 mapping still omits "
            "causal-conv1d while mamba2 keeps requesting it; kernels-community/causal-conv1d"
        ),
        remove_when=(
            "Remove when the supported Transformers/kernels pair includes the "
            "causal-conv1d mapping upstream and its lazy loader test passes without "
            "this compatibility entry."
        ),
    ),
)


def replace_fla_cpu_fallback(original: Any) -> Any:
    """Keep CPU GDN/KDA and dense MUSA recurrent GDN calls on the Torch body."""
    import inspect

    import torch

    musa = getattr(torch, "musa", None)
    if musa is None or not musa.is_available():
        return None

    @functools.wraps(original)
    def factory(func_name, package, internal_path=None):
        decorate = original(func_name, package, internal_path=internal_path)
        if package != "fla" or func_name not in (
            "chunk_gated_delta_rule",
            "fused_recurrent_gated_delta_rule",
            "chunk_kda",
            "fused_recurrent_kda",
        ):
            return decorate

        @functools.wraps(decorate)
        def decorate_cpu(torch_function):
            wrapped = decorate(torch_function)
            # This is the decorator's generic dispatch layer for four distinct
            # GDN/KDA callables (and Func.forward), not a fixed model forward.
            # The selected captured callable still validates its own arguments.
            first_name = next(iter(inspect.signature(torch_function).parameters))

            def use_torch(args, kwargs):
                if func_name in ("chunk_kda", "fused_recurrent_kda"):
                    # FLA and the Torch fallback differ after the five core
                    # positional inputs. Only their shared keyword contract is
                    # safe; advanced gate/layout/CP options stay with FLA.
                    if len(args) > 5 or kwargs.keys() - {
                        "query",
                        "key",
                        "value",
                        "g",
                        "beta",
                        "initial_state",
                        "output_final_state",
                        "use_qk_l2norm_in_kernel",
                        # GLM5 Next forwards this model metadata; both paths
                        # ignore it (the Hub wrapper filters it before FLA).
                        "input_ids",
                        "output_router_logits",
                    }:
                        return False
                query = args[0] if args else kwargs.get(first_name)
                if not (
                    type(query) is torch.Tensor
                    and kwargs.get("cu_seqlens") is None
                    and kwargs.get("scale") is None
                    and kwargs.get("head_first", False) is False
                ):
                    return False
                if query.device.type == "cpu":
                    return True
                # fla 0.5.x inserts gk/gv between g and beta in the
                # fused_recurrent signature, so positional transformers
                # callers bind their beta to gk while FLA's beta stays None
                # (ones: silently wrong numbers), and FLA's recurrent
                # backward raises NotImplementedError. Dense MUSA recurrent
                # calls therefore use the Torch reference body, which also
                # restores decode-path gradients; packed and advanced calls
                # keep FLA.
                return (
                    func_name == "fused_recurrent_gated_delta_rule"
                    and query.device.type == "musa"
                    and len(args) <= 5
                    and not (
                        kwargs.keys()
                        - {
                            "query",
                            "key",
                            "value",
                            "g",
                            "beta",
                            "initial_state",
                            "output_final_state",
                            "use_qk_l2norm_in_kernel",
                            # Dense decode always forwards cu_seqlens=None (the
                            # packed path was rejected above). Other layer
                            # keywords stay outside this contract and keep FLA.
                            "cu_seqlens",
                        }
                    )
                )

            if isinstance(wrapped, torch.nn.Module):
                # The original decorator creates a fresh Func class per call.
                # Keep that class/instance and its kernel_layer_name/signature.
                # Hub kernelize can still replace instance.forward explicitly;
                # its fallback class now retains this CPU dispatch as well.
                cls: Any = type(wrapped)
                forward = cls.forward

                @functools.wraps(forward)
                def cpu_forward(self, *args, **kwargs):
                    if use_torch(args, kwargs):
                        return torch_function(*args, **kwargs)
                    return forward(self, *args, **kwargs)

                cls.forward = cpu_forward
                return wrapped

            @functools.wraps(wrapped)
            def cpu_function(*args, **kwargs):
                if use_torch(args, kwargs):
                    return torch_function(*args, **kwargs)
                return wrapped(*args, **kwargs)

            return cpu_function

        return decorate_cpu

    return factory


PATCHES += (
    AttrPatch(
        id="transformers.hub-kernels.fla-cpu-fallback",
        target="transformers.integrations.hub_kernels:use_kernel_func_from_hub_with_fallback",
        replace=replace_fla_cpu_fallback,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "kernels >=0.16,<0.20",
            "fla-core >=0.5,<0.6",
        ),
        rationale=(
            "In the MUSA/FLA stack the HF decorator chooses FLA once at import "
            "time, so CPU checkpoint loading and CPU training invoke Triton "
            "with CPU pointers instead of the existing Torch GDN/KDA fallback. "
            "On MUSA, fla 0.5.x additionally displaces positional recurrent "
            "callers (gk/gv sit between g and beta, so transformers' beta "
            "binds to gk while FLA's beta stays None and silently becomes "
            "ones) and leaves FLA's recurrent backward unimplemented, losing "
            "decode-path gradients."
        ),
        strategy=(
            "For the two GDN and two KDA FLA decorator names, route plain CPU "
            "queries with dense default-layout/scale arguments to the captured "
            "Torch function before dispatch. Preserve arguments, gradients, "
            "dtype, the generated Hub module class/instance/signature and "
            "explicit Hub kernel replacements. KDA permits only five core "
            "positional inputs, shared semantic keywords and the two audited "
            "GLM5 metadata keys; advanced or unknown options delegate. Dense "
            "MUSA fused_recurrent_gated_delta_rule calls with at most five "
            "positional inputs and only the shared keyword contract (plus the "
            "cu_seqlens=None that decode always forwards) also use the Torch "
            "reference body, restoring positional-caller numerics and "
            "decode-path gradients; packed, keyword-advanced, chunk and KDA "
            "MUSA calls keep FLA. MUSA/CUDA/subclass and explicit "
            "packed/custom-scale requests keep the captured dispatch; no "
            "retry after kernel failure."
        ),
        upstream=(
            "HF use_kernel_func_from_hub_with_fallback audited v5.15.1-v5.19.0: "
            "export guard appears in 5.16.0, and 5.17.0 adds the nested "
            "full_module_path import plus a fallback warning (both inherited "
            "through the captured decorator); CPU dispatch is absent on every "
            "line. Kernel wrapper contract audited kernels v0.16.2-v0.19.1: "
            "kernel_layer_name and the generated Func module class are present "
            "on every audited line, use_kernel_forward_from_hub only gains the "
            "optional condition argument after 0.17.0, and the 0.19 line "
            "relocates layer internals under kernels._internals without "
            "changing the decorator contract. MUSA recurrent routing is "
            "justified against installed fla-core 0.5.2: the "
            "fused_recurrent signature is (q, k, v, g, gk, gv, beta, scale, "
            "...) and its backward raises NotImplementedError; the "
            "transformers 5.17.0 GDN family call sites (qwen3_next, qwen3_5, "
            "qwen3_5_moe, qwen4_exp, olmo_hybrid modeling+modular) all bind "
            "q/k/v positionally with g=/beta= keyword plus cu_seqlens=None, "
            "so keyword-bound model numbers are unaffected while positional "
            "test calls are displaced. The fla-core clause bounds the "
            "audited 0.5 line; the Torch body's eight-name keyword contract "
            "was verified from the 5.17.0 source."
        ),
        remove_when=(
            "Remove when upstream dispatches CPU GDN/KDA to its Torch "
            "reference while retaining Hub kernelize ownership, and FLA "
            "restores positional beta binding and implements the recurrent "
            "backward; verify CPU gradients/checkpoint nodes and MUSA "
            "recurrent numerics/gradients without this patch."
        ),
    ),
)


def replace_deepgemm_fp8_padding(original: Any) -> Any:
    """Keep quantized payload bytes intact while using native byte assignment."""
    import torch

    @functools.wraps(original)
    def pad(x, sorted_to_padded, total_padded_rows):
        if (
            type(x) is torch.Tensor
            and x.device.type == "musa"
            and x.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
            and not x.requires_grad
        ):
            payload = x.contiguous().view(torch.uint8)
            return original(payload, sorted_to_padded, total_padded_rows).view(x.dtype)
        return original(x, sorted_to_padded, total_padded_rows)

    return pad


PATCHES += (
    AttrPatch(
        id="transformers.deepgemm.fp8-padding-bytes",
        target="transformers.integrations.deepgemm:_pad_for_deepgemm",
        replace=replace_deepgemm_fp8_padding,
        version_gates=("transformers >=5.16.1,<5.20",),
        rationale="MUSA lacks FP8 IndexPut used by DeepGEMM's non-arithmetic padded-row routing helper; a real integration dispatch test stops before its mocked GEMM call.",
        strategy="For plain non-grad MUSA e4m3fn/e5m2 tensors, delegate the original padding helper on contiguous uint8 views, then restore the FP8 view. Preserve every payload bit, indices, shape, device and undefined padding bytes; retain CPU/subclass/grad and other dtype paths and all kernel capability checks.",
        upstream="HF _pad_for_deepgemm and deepgemm_fp8_fp4_experts_forward audited at 5.15.1/5.16.0/5.16.1/5.17.0/5.18.0/5.19.0; helper unchanged, dispatch removed to_local weight access at 5.16.0. Verified against the installed 5.19.0 module on the MUSA 2.7.1 stack.",
        remove_when="Remove when native MUSA FP8 indexed assignment preserves all byte patterns and routed layouts; verify the original dispatch case and independent bitwise layout tests without this patch. This patch does not supply DeepGEMM CUDA kernels.",
    ),
)

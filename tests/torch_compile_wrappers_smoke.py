"""Real Inductor forward/backward through registered dtype and SDP wrappers."""

import torch

import training_musa_adaptor as adaptor
from training_musa_adaptor._engine import compat

_2_13_APPLIED = (
    "torch.dynamo.double-wrapper-allow-binding",
    "torch.dynamo.sdp-probe.guards-213",
    "torch.dynamo.sdp-probe.constant-fold-213",
    "torch.dynamo.native-type-binding-213",
    "torch.dynamo.musa-device-ctx",
    "torch.compiler.musagraph-mark-step",
    "torch.ops.mean.double-tensor-cpu",
    "torch.ops.softmax.double-cpu",
    "torch.ops.where.double-cpu",
)
_2_9_APPLIED = (
    "torch.dynamo.native-reduction-bindings",
    "torch.ops.mean.double-tensor-cpu",
    "torch.ops.softmax.double-cpu",
    "torch.ops.where.double-cpu",
    "torch.ops.ue8m0.to-fp32-conversion",
    "torch.dynamo.sdp-probe.guards",
    "torch.dynamo.sdp-probe.constant-fold",
)


def expected_applied_ids():
    """按 torch_musa 发行线返回本 smoke 期望 applied 的补丁集。

    2.13 线 trace_rules 判定链由 allow-binding 变体接管，SDP 探针表由
    sdp-probe 的 -213 变体接管；2.9 线的 native-reduction/ue8m0 判定
    gate（>=2.9,<2.10 等）在 2.13 不命中。
    """
    musa = compat.distribution_version("torch-musa") or ""
    if musa.startswith("2.13."):
        return _2_13_APPLIED
    if musa.startswith("2.9."):
        return _2_9_APPLIED
    raise SystemExit(f"smoke 未覆盖 torch_musa 版本线: {musa!r}")


def main():
    adaptor.install()
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        raise SystemExit(77)

    def forward(value):
        value = value.to(torch.float32)
        probability = torch.softmax(value, dim=-1)
        return torch.where(value > 0, probability, 0.0).mean(dim=-1)

    compiled = torch.compile(forward, fullgraph=True)
    for offset in (0.0, 1.0):
        value = (
            torch.arange(12, device="musa", dtype=torch.float32).reshape(3, 4)
            - 5
            + offset
        ).requires_grad_()
        cpu = value.detach().cpu().requires_grad_()
        expected = torch.where(cpu > 0, torch.softmax(cpu, -1), 0.0).mean(-1)
        actual = compiled(value)
        torch.testing.assert_close(actual.cpu(), expected, atol=1e-6, rtol=1e-5)
        actual.sum().backward()
        expected.sum().backward()
        torch.testing.assert_close(value.grad.cpu(), cpu.grad, atol=1e-6, rtol=1e-5)

    def stateful(value):
        return value + 1 if torch.backends.cuda.math_sdp_enabled() else value - 1

    compiled_state = torch.compile(stateful, fullgraph=True)
    old = torch.backends.cuda.math_sdp_enabled()
    try:
        for flag in (True, False, True):
            torch.backends.cuda.enable_math_sdp(flag)
            torch.testing.assert_close(
                compiled_state(value), value + (1 if flag else -1)
            )
    finally:
        torch.backends.cuda.enable_math_sdp(old)
    statuses = {p["id"]: p["status"] for p in adaptor.report()["patches"]}
    for patch_id in expected_applied_ids():
        assert statuses[patch_id] == "applied", (patch_id, statuses[patch_id])
    print("INDUCTOR: dtype forward/backward, second call, SDP state guards passed")


if __name__ == "__main__":
    main()

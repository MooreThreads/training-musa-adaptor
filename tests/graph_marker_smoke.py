"""Native MUSA iteration boundaries preserve state across compiled functions."""

import torch

import training_musa_adaptor as adaptor


def main():
    from torch._inductor import cudagraph_trees as cuda
    from torch_musa._inductor import musagraph_trees as musa

    assert adaptor.is_applied("torch.compiler.musa-step-marker")
    before_cuda = cuda.MarkStepBox.mark_step_counter
    before_musa = musa.MarkStepBox.mark_step_counter

    class Sampler:
        mask = None

        def accept(self, value):
            self.mask = value > 0
            return value * 2

        def renoise(self, value):
            return torch.where(self.mask, value, -value)

    sampler = Sampler()
    accept = torch.compile(sampler.accept, fullgraph=True, mode="reduce-overhead")
    renoise = torch.compile(sampler.renoise, fullgraph=True, mode="reduce-overhead")
    for step in range(6):
        value = torch.arange(32, device="musa", dtype=torch.float32) - 16 + step
        torch.compiler.cudagraph_mark_step_begin()
        accepted = accept(value).clone()
        result = renoise(accepted)
        expected = value.cpu() * 2
        expected = torch.where(value.cpu() > 0, expected, -expected)
        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
        del result, accepted
    assert cuda.MarkStepBox.mark_step_counter == before_cuda
    assert musa.MarkStepBox.mark_step_counter == before_musa - 6
    manager = musa.get_manager(0, create_if_none_exists=False)
    assert manager is not None and list(manager.get_roots())
    print(
        "PASS native MUSA counter, isolated CUDA counter and six stateful graph iterations"
    )


if __name__ == "__main__":
    main()

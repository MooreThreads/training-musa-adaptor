"""Real graph modules retain separate TLS state through MUSA autograd."""

import sys
import threading

import torch

import training_musa_adaptor as adaptor


def main():
    adaptor.install()
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        raise SystemExit(77)
    # Exercise both module orders; sorting would erase the MUSA-first case.
    # isort: off
    if "--musa-first" in sys.argv:
        from torch_musa._inductor import musagraph_trees as musa
        from torch._inductor import cudagraph_trees as cuda
    else:
        from torch._inductor import cudagraph_trees as cuda
        from torch_musa._inductor import musagraph_trees as musa

    # isort: on
    cuda_dict = cuda.get_obj(cuda.local, "tree_manager_containers")
    musa_dict = musa.get_obj(musa.local, "tree_manager_containers")
    assert cuda_dict is not musa_dict
    main_thread = threading.get_ident()
    threads = []

    class Check(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            return value.clone()

        @staticmethod
        def backward(ctx, grad):
            threads.append(threading.get_ident())
            assert cuda.get_obj(cuda.local, "tree_manager_containers") is cuda_dict
            assert musa.get_obj(musa.local, "tree_manager_containers") is musa_dict
            return grad

    value = torch.ones(3, device="musa", requires_grad=True)
    for _ in range(3):
        Check.apply(value).sum().backward()
    assert any(thread != main_thread for thread in threads), threads
    torch.testing.assert_close(value.grad, torch.full_like(value, 3))
    for _ in range(3):
        torch.compiler.reset()
    print("TLS GRAPH: worker propagation, isolated managers and reset passed")


if __name__ == "__main__":
    main()

"""Native TLS ownership and graph-key isolation in a fresh process."""

import gc
import sys
import weakref

import torch

from training_musa_adaptor.patches.torch import tls


def main():
    assert tls.install_tls()

    class Payload:
        pass

    value = Payload()
    reference = weakref.ref(value)
    initial = sys.getrefcount(value)
    torch._C._stash_obj_in_tls("tma_smoke", value)
    assert sys.getrefcount(value) == initial + 1
    assert torch._C._get_obj_in_tls("tma_smoke") is value
    del value
    gc.collect()
    assert reference() is not None
    torch._C._stash_obj_in_tls("tma_smoke", None)
    gc.collect()
    assert reference() is None

    musa = {"__name__": "torch_musa._inductor.musagraph_trees", "torch": torch}
    exec(
        "def stash(value):\n"
        "    torch._C._stash_obj_in_tls('tree_manager_locks', value)\n"
        "def get():\n"
        "    assert torch._C._is_key_in_tls('tree_manager_locks')\n"
        "    return torch._C._get_obj_in_tls('tree_manager_locks')\n",
        musa,
    )
    cuda_value, musa_value = {"cuda": 1}, {"musa": 2}
    torch._C._stash_obj_in_tls("tree_manager_locks", cuda_value)
    musa["stash"](musa_value)
    assert torch._C._get_obj_in_tls("tree_manager_locks") is cuda_value
    assert musa["get"]() is musa_value
    assert not tls.install_tls()
    tls.uninstall_tls()
    assert not hasattr(torch._C._stash_obj_in_tls, "__wrapped__")
    print("TLS: native ownership, GC, replacement, key isolation and undo passed")


if __name__ == "__main__":
    main()

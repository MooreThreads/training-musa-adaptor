"""Late activation keeps Accelerate's bool-size aliases and ownership coherent."""

import json

import torch
from accelerate import utils
from accelerate.utils import modeling
from accelerate.utils.dataclasses import CustomDtype

import training_musa_adaptor as adaptor


def main():
    native = modeling.dtype_byte_size
    assert utils.dtype_byte_size is native
    assert native(torch.bool) == 0.125
    adaptor.install()
    assert utils.dtype_byte_size is modeling.dtype_byte_size
    assert modeling.dtype_byte_size(torch.bool) == 1
    assert modeling.dtype_byte_size(CustomDtype.INT2) == 0.25
    assert modeling.dtype_byte_size(CustomDtype.INT4) == 0.5
    assert modeling.dtype_byte_size(torch.float32) == 4
    adaptor.uninstall()
    assert modeling.dtype_byte_size is native and utils.dtype_byte_size is native
    adaptor.install()
    external = lambda dtype: 7
    utils.dtype_byte_size = external
    adaptor.uninstall()
    assert utils.dtype_byte_size is external and modeling.dtype_byte_size is native
    utils.dtype_byte_size = native
    print(
        json.dumps(
            {
                "aliases_restored": True,
                "external_owner_preserved": True,
                "packed_sizes_unchanged": True,
            }
        )
    )


if __name__ == "__main__":
    main()

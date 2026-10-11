"""MUSA callbacks for Transformers' TRANSFORMERS_TEST_DEVICE_SPEC interface.

The upstream loader expects a basename in the process working directory.
The report runner copies this file into its frozen run directory for that use.
This file supplies actual backend capabilities; it does not modify test checks.
"""

import torch
import torch_musa  # noqa: F401

DEVICE_NAME = "musa"
DEVICE_COUNT_FN = torch.musa.device_count
MANUAL_SEED_FN = torch.musa.manual_seed
EMPTY_CACHE_FN = torch.musa.empty_cache

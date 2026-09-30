"""``python -m pytest`` with training-musa-adaptor activated first.

Run it as a module (``python -m tma_pytest <pytest args>``, or under
``torch.distributed.run -m tma_pytest ...``).  It calls ``install()`` before torch or
Megatron is imported, so the patches apply to an interpreter that only has the
package on PYTHONPATH -- no pip install, no torch.backends entry point.

Like ``python -m pytest`` it leaves the working directory first on ``sys.path``.
``install()`` returns immediately when TRAINING_MUSA_ADAPTOR_ENABLED=0, which is how
the stock image can be run through the same entry.
"""

from __future__ import annotations

import sys

import training_musa_adaptor as tma

tma.install()

import pytest  # noqa: E402  (must come after install())

if __name__ == "__main__":
    sys.exit(pytest.main(sys.argv[1:]))

"""Keep CPU sampler factories independent of the vendor default-device probe.

accelerate 1.12's ``SeedableRandomSampler.__iter__`` (a ``RandomSampler``
subclass that overrides ``__iter__``) creates its generator from
``torch.get_default_device()`` when none was passed.  On a stack whose
reported default device is musa (e.g. MT-TE replaces the device getter) but
index factories still use CPU, the MUSA generator is rejected by randperm.
A real MUSA factory requires its MUSA generator and must remain unchanged.

``torch.random-sampler.musa-cpu-generator``
(patches/torch/ops.py) already normalizes a musa generator to a CPU one
inside ``RandomSampler.__iter__``.  This patch is the complementary layer
at the accelerate boundary: because SeedableRandomSampler overrides
``__iter__``, the musa generator is constructed -- and seeded through
vendor generator APIs -- before the base-class delegation runs.  Fixing the
device choice where it is made avoids creating the MUSA generator at all;
the torch-level patch remains the fallback for samplers that arrive with a
MUSA generator already attached. Both boundaries use the exact zero-length
randperm/randint factory, not a generic ``torch.empty`` allocation.

Version gates: ``SeedableRandomSampler.__iter__`` is source-identical from
accelerate v1.11.0 through v1.15.0 (wheels v1.12.0-v1.14.0 diffed; the
class body is byte-identical); v1.16.0 only drops the ``hasattr`` fallback
around ``torch.get_default_device()`` in the generator construction (a
branch never taken on torch lines that define the API), and the installed
1.16.0 distribution matches the v1.16.0 tag symbol byte-for-byte. The
``>=1.11`` lower bound is the LF 0.9.5 dependency and the first audited
release in this adapter board; ``<1.17`` is a conservative review boundary
(v1.16.0 is the latest upstream tag; no 1.17 release line has been audited),
not an observed incompatibility. Device validation covers the
Torch-MUSA 2.9.0 line only; later stacks need separate device checks.
"""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch, compat

__all__ = ["PATCHES"]


def replace_seedable_random_sampler_iter(original: Any) -> Any:
    """Match a missing generator to the sampler's actual index factory."""
    if compat.distribution_version("torch-musa") is None:
        return None
    import torch

    @functools.wraps(original)
    def __iter__(self):
        if self.generator is None:
            default_device = (
                torch.get_default_device()
                if hasattr(torch, "get_default_device")
                else "cpu"
            )
            if getattr(default_device, "type", str(default_device)) == "musa":
                # Probe the operation RandomSampler will call. A zero-length
                # result identifies its factory without consuming CPU/MUSA RNG;
                # torch.empty(0) can follow a different vendor wrapper.
                if getattr(self, "replacement", False):
                    index_device = torch.randint(1, (0,), dtype=torch.int64).device.type
                else:
                    index_device = torch.randperm(0, dtype=torch.int64).device.type
            else:
                index_device = None
            if index_device == "cpu":
                generator = torch.Generator(device="cpu")
                generator.manual_seed(self.initial_seed)
                self.generator = generator
        yield from original(self)

    return __iter__


PATCHES = (
    AttrPatch(
        id="accelerate.seedable-random-sampler.cpu-generator-musa",
        target="accelerate.data_loader:SeedableRandomSampler.__iter__",
        replace=replace_seedable_random_sampler_iter,
        version_gates=("accelerate >=1.11,<1.17",),
        rationale=(
            "SeedableRandomSampler.__iter__ builds its generator on "
            "torch.get_default_device() when none was passed; with a musa "
            "reported default device that generator cannot serve CPU index "
            "factories. The wrapper probes the exact zero-length randperm or "
            "randint factory; real MUSA factories accept MUSA generators and "
            "are left unchanged. "
            "SeedableRandomSampler overrides __iter__, so the base-class "
            "normalization in torch.random-sampler.musa-cpu-generator only "
            "runs after a MUSA generator was already constructed and seeded; "
            "this patch makes the device choice correctly at the boundary "
            "where it happens."
        ),
        strategy=(
            "Wrap __iter__: only when self.generator is None and the current "
            "reported default device is musa and the exact zero-length sampler "
            "factory selects CPU, attach a CPU torch.Generator seeded with "
            "self.initial_seed; otherwise delegate to the captured original "
            "(which re-seeds per epoch and iterates unchanged). An existing "
            "generator, a non-musa default device, and processes without "
            "torch_musa (factory declines) pass through untouched; laziness "
            "and the epoch contract are preserved."
        ),
        upstream=(
            "huggingface/accelerate "
            "src/accelerate/data_loader.py:SeedableRandomSampler.__iter__, "
            "source-identical from v1.11.0 through v1.15.0 (wheel diffs "
            "v1.12.0-v1.14.0); v1.16.0 only removes the "
            "hasattr(torch, get_default_device) fallback in the generator "
            "construction, a branch never taken on torch lines that define "
            "the API, and the installed 1.16.0 distribution matches the "
            "v1.16.0 tag symbol byte-for-byte (symbol audit); "
            "torch_musa audited at 2.9.0.post1+08d66e7. "
            "The queried Torch APIs are get_default_device and CPU Generator; "
            "the factory bounds applicability to the audited Torch APIs; later "
            "vendor stacks are unvalidated, not a demonstrated API break. Migrated from "
            "llmtutorial/llamafactory/sitecustomize.py."
        ),
        remove_when=(
            "Remove when accelerate chooses a generator compatible with "
            "its actual index factories, or the vendor getter no longer "
            "misreports their device. Verify both CPU factories with a MUSA "
            "getter and real MUSA factories with this patch disabled."
        ),
    ),
)

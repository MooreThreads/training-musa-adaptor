"""Accelerate (huggingface/accelerate) patch suite.

Every patch in this package declares an ``accelerate`` version gate next to
a ``torch-musa`` gate.  The audited sources are the wheels v1.12.0-v1.14.0
plus the installed v1.15.0 distribution, re-checked per version on
2026-11-11 (docs/archive/ACCELERATE_GATE_EXTENSION_2026-11-11.md):

- the upper bound ``<1.16`` is a conservative review boundary, NOT an
  observed incompatibility; extend a gate past it only after a new
  multi-version source audit of the target and its callers;
- the lower bounds are floors, not contract boundaries: ``data_loader.py``
  follows the audited container stack (its target is source-identical from
  v1.11.0) and ``ddp.py`` follows HF's minimum accelerate dependency;
- the ``torch-musa`` gate is limited to the validated 2.9.0 line (audited
  at 2.9.0.post1+08d66e7); 2.9.1 and later stacks need separate device
  checks.

``ddp.py``'s target lives in the consumer framework
(``transformers.trainer:Trainer._build_accelerator_args``), so its
resolvability is guaranteed by the transformers gate; the accelerate gate
there documents the dependency floor.  Modules are named for the boundary
they patch, and the suite name ``accelerate`` is accepted in ONLY/DISABLE.
"""

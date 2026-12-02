"""Accelerate (huggingface/accelerate) patch suite.

Every patch in this package declares an ``accelerate`` version gate.  The
audited sources are the wheels v1.12.0-v1.14.0 plus the installed v1.15.0
and v1.16.0 distributions:

- the upper bound ``<1.17`` is a conservative review boundary, NOT an
  observed incompatibility; extend a gate past it only after a new
  multi-version source audit of the target and its callers;
- the lower bounds are floors, not contract boundaries: ``data_loader.py``
  follows the audited container stack (its target is source-identical from
  v1.11.0) and ``ddp.py`` follows HF's minimum accelerate dependency;
- vendor-stack clauses are not declared: each factory probes the MUSA
  runtime conditions itself, so the framework windows alone decide
  applicability.

``ddp.py``'s target lives in the consumer framework
(``transformers.trainer:Trainer._build_accelerator_args``), so its
resolvability is guaranteed by the transformers gate; the accelerate gate
there documents the dependency floor.  Modules are named for the boundary
they patch, and the suite name ``accelerate`` is accepted in ONLY/DISABLE.
"""

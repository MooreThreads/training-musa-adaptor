"""Megatron (megatron-core) patch suite.

Every patch in this package declares a ``megatron-core`` version gate next
to any dependency-specific gate (e.g. ``transformer_engine``).  The ranges
are calibrated against the upstream NVIDIA/Megatron-LM release branches in
the reference checkout (``core_v0.4.0`` ... ``core_v0.19.0``; the validated
adaptation base is ``core_v0.16.1`` == ``megatron-core 0.16.1``):

- the lower bound is the first release whose target contract (the module,
  attribute, signature or config field the wrapper codes against) exists.
  The engine reports an unresolvable target as ``failed``, not ``skipped``,
  so the gate must guarantee resolvability inside the declared range;
- the upper bound is the first release where the target is removed, renamed
  or its call contract visibly changes -- verified per target against the
  core_v0.17/0.18/0.19 branches, NOT a blanket "validated line" cap.
  Targets whose contract survives are capped at ``<0.20``: core_v0.19.0 is
  the newest release line in the checkout, so the range means
  "source-verified through the newest line"; re-verify when core_v0.20.0
  lands.

Where an interface change is visible at a release boundary, the adaptation
is split into a separate variant patch (own id, own gate) instead of
widening one wrapper's signature -- each patch stays simple and reviewable:

- ``megatron.moe.permutation.unfused-musa`` (<0.17.0rc0) vs
  ``...unfused-musa.core17`` (>=0.17.0rc0): permute/unpermute gain
  ``tokens_per_expert``/``align_size``/``pad_offsets`` in core_v0.17.0;
- ``megatron.embeddings.fused-rope-thd.apex`` (<0.17.0rc0) vs
  ``...apex.core17`` (>=0.17.0rc0): the dispatcher passes ``interleaved=`` to
  the thd kernel from core_v0.17.0.

Variant boundaries at 0.17 are written ``0.17.0rc0``, not ``0.17``: the
upstream ``core_v0.17.0`` tag is the same commit as ``core_v0.17.0rc0`` and
its ``package_info`` reports ``0.17.0rc0`` (PyPI also ships a 0.17.0rc0
built from it). Under PEP 440 that version satisfies neither ``<0.17`` nor
``>=0.17``, so a ``0.17`` boundary would leave it with no variant at all.
Development builds before rc0 (``0.17.0rc0.devN``) are unverified and fall
on the pre-0.17 side. Caps of *removed* targets (grouped_gemm_util,
legacy fused_kernels, the forked bucket writer) stay ``<0.17``: rc0
already lacks those targets and ``<0.17`` excludes it.

Patches whose target lives in ``transformer_engine.*`` (not Megatron code)
use the Megatron lines where their Megatron-side consumers exist (verified
through core_v0.19.0) as their Megatron envelope.
"""

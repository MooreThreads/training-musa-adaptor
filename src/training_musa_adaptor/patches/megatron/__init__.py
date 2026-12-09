"""Megatron (megatron-core) patch suite.

Every patch in this package declares a ``megatron-core`` version gate next
to any dependency-specific gate (e.g. ``transformer_engine``).  The ranges
are calibrated against the upstream NVIDIA/Megatron-LM release branches in
the reference checkout and the ``core_v0.20.0`` and ``core_v0.20.1`` sources.
The original adaptation base is ``core_v0.16.1``.

- the lower bound is the first release whose target contract (the module,
  attribute, signature or config field the wrapper codes against) exists.
  The engine reports an unresolvable target as ``failed``, not ``skipped``,
  so the gate must guarantee resolvability inside the declared range;
- the upper bound records a removal, an incompatible call contract or the
  end of the source-audited range for that particular patch. Core 0.20 adds
  variants for the MoE inverse permutation map, rotary arguments, the TE
  attention inner forward and FSDP gradient prescaling. The patch ledger
  describes the device paths exercised for each change.

Where an interface change is visible at a release boundary, the adaptation
is split into a separate variant patch (own id, own gate) instead of
widening one wrapper's signature -- each patch stays simple and reviewable:

- ``megatron.moe.permutation.unfused-musa.core17`` (>=0.17.0rc0,<0.20) vs
  ``...unfused-musa.core20`` (>=0.20,<0.21): permute/unpermute gain
  ``tokens_per_expert``/``align_size``/``pad_offsets`` in core_v0.17.0 and
  ``return_batch_invariant_inverse_map`` in core_v0.20.0;
- ``megatron.embeddings.fused-rope-thd.apex.core17`` (>=0.17.0rc0,<0.21):
  the dispatcher passes ``interleaved=`` to the thd kernel from
  core_v0.17.0; the call contract is unchanged through core_v0.20.1, so no
  0.20 variant is needed.

Variant boundaries at 0.17 are written ``0.17.0rc0``, not ``0.17``: the
upstream ``core_v0.17.0`` tag is the same commit as ``core_v0.17.0rc0`` and
its ``package_info`` reports ``0.17.0rc0`` (PyPI also ships a 0.17.0rc0
built from it). Under PEP 440 that version satisfies neither ``<0.17`` nor
``>=0.17``, so a ``0.17`` boundary would leave it with no variant at all.
Development builds before rc0 (``0.17.0rc0.devN``) are unverified and
covered by no variant: the pre-0.17 variants are retired.

Patches targeting ``transformer_engine.*`` also gate the Megatron releases
whose consumers were checked for that patch.
"""

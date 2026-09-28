"""Megatron-Bridge (NVIDIA-NeMo/Megatron-Bridge) patch suite.

Megatron-Bridge and mcore-bridge are different projects; this package only
targets ``megatron.bridge.*``.  Bridge is usually put on ``PYTHONPATH`` without
distribution metadata, so its ``megatron-bridge`` version gate stays
undecided there; patches that carry a rewritten upstream body additionally
compare that body's source digest and decline on drift.
"""

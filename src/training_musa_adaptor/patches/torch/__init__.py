"""Torch runtime adaptations, registered explicitly by patches.__init__.

The ``torch_ops`` suite owns operator, checkpoint, FX, distributed and Triton
integration patches here. Sort hooks belong to ``platform`` because they run
at the early device-compatibility boundary. Directory layout does not change
suite selection or the global order of wrappers and hooks.
"""

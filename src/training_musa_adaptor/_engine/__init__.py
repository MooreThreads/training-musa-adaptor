"""Framework-independent patch lifecycle and authoring types.

The package root re-exports AttrPatch, HookPatch and AppliedPatch for authors.
Configuration, import watching and binding ownership stay internal here.
"""

from .patch import AppliedPatch, AttrPatch, HookPatch, Patch
from .registry import Engine

__all__ = ["AppliedPatch", "AttrPatch", "Engine", "HookPatch", "Patch"]

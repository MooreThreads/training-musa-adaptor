"""Accept exactly representable integer mean/std values at the image API."""

from __future__ import annotations

import functools
import inspect
from typing import Any

from ..._engine import AttrPatch

# HF targets/callers match v5.16.1; public Torch operations and unchanged
# DeepSpeed partitioner re-audited on the 2.9.0.post1 image. <2.9.1 remains
# a conservative review boundary; see IMAGE_VERSION_GATE_AUDIT_2026-10-19.md.


def _float_values(value):
    if type(value) is int and abs(value) <= 2**53:
        return float(value)
    if type(value) in (list, tuple) and any(type(x) is int for x in value):
        if all(
            type(x) is float or (type(x) is int and abs(x) <= 2**53) for x in value
        ):
            return type(value)(float(x) for x in value)
    return value


def replace_preprocess(original: Any) -> Any:
    if (
        not inspect.isfunction(original)
        or inspect.unwrap(original) is not original
        or original.__module__ != "transformers.image_processing_utils"
        or original.__qualname__ != "BaseImageProcessor.preprocess"
    ):
        return None
    namespace = original.__globals__
    schema = namespace.get("ImagesKwargs")
    if schema is None:
        return None

    @functools.wraps(original)
    def preprocess(self, images, *args, **kwargs):
        if getattr(self, "valid_kwargs", None) is schema:
            for name in ("image_mean", "image_std"):
                if name in kwargs:
                    kwargs[name] = _float_values(kwargs[name])
        return original(self, images, *args, **kwargs)

    return preprocess


PATCHES = (
    AttrPatch(
        id="transformers.images.integer-normalization-values",
        target="transformers.image_processing_utils:BaseImageProcessor.preprocess",
        replace=replace_preprocess,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
        ),
        rationale="Strict ImagesKwargs validation rejects ordinary image_mean=[0,0,0] and image_std=[1,1,1] before image processing.",
        strategy="For the unwrapped native BaseImageProcessor method and native ImagesKwargs schema only, convert plain exactly representable integer mean/std scalars or homogeneous numeric list/tuple values to floats before captured preprocessing. Preserve caller containers, float-only identity, bool/invalid values, other fields, custom schemas, validation and all native errors; the 5.18.0 image_like_kwargs parameter is forwarded untouched because only the top-level kwargs are typed-validated. Never relax global dataclass validation.",
        upstream="HF5.15.1/5.16.1/5.17.0/5.18.0/5.19.0 BaseImageProcessor.preprocess and ImagesKwargs validation boundary audited; 5.18.0 adds the image_like_kwargs mapping that is merged after validate_typed_dict and therefore never reaches the strict check; standard normalization arithmetic consumes floating mean/std.",
        remove_when="Remove when native image preprocessing accepts these integer-valued normalization parameters while preserving invalid/custom-schema validation and recorded output parity.",
    ),
)

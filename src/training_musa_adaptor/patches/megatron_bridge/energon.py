"""Energon data-side replacements for Megatron-Bridge 0.4.2.

``EnergonProvider`` gains an optional test loader (8956c74e), and the ChatML
decoder accepts image/video payloads stored as paths (497a4ff6): upstream
``videohandler`` expects every ``jpgs``/``mp4s``/``videos`` field to be a
pickled list of encoded image bytes, so preparing a WebDataset copies all
images into the shards. The MUSA 0.4.1 line let the pickled entries also be
paths, relative ones resolved against a ``vision_root`` given in the dataset's
``.nv-meta/dataset.yaml`` (or the working directory), falling back to members
of a ``*.zip`` in a parent directory (LLaVA-Pretrain ships ``images.zip``).
Byte payloads decode exactly as upstream.
"""

from __future__ import annotations

import functools
import re
import sys
import zipfile
from pathlib import Path

from ..._engine import AttrPatch

UTILS = "megatron.bridge.data.energon.task_encoder_utils"


def video_handler_with_paths(original):
    """``videohandler`` subclass accepting path payloads and ``vision_root``."""

    class videohandler(original):  # noqa: N801 - upstream class name
        def __init__(self, imagespec, *, vision_root: str | None = None):
            super().__init__(imagespec)
            self.vision_root = Path(vision_root).expanduser() if vision_root else None
            self._zip_readers: dict[Path, zipfile.ZipFile] = {}

        def __getstate__(self):
            # Open zip readers are per process; loader workers reopen lazily.
            state = dict(self.__dict__)
            state["_zip_readers"] = {}
            return state

        def _zip_reader(self, zip_path: Path) -> zipfile.ZipFile:
            reader = self._zip_readers.get(zip_path)
            if reader is None:
                reader = zipfile.ZipFile(zip_path)
                self._zip_readers[zip_path] = reader
            return reader

        def _read_from_nearby_zip(self, path: Path) -> bytes:
            for parent in path.parents:
                if not parent.exists():
                    continue
                member = path.relative_to(parent).as_posix()
                for zip_path in sorted(parent.glob("*.zip")):
                    try:
                        return self._zip_reader(zip_path).read(member)
                    except KeyError:
                        continue
            raise FileNotFoundError(path)

        def _load(self, item):
            if not isinstance(item, str):
                return item
            path = Path(item).expanduser()
            if not path.is_absolute():
                path = (self.vision_root or Path.cwd()) / item.lstrip("./")
            if path.exists():
                return path.read_bytes()
            return self._read_from_nearby_zip(path)

        def __call__(self, key, data):
            """Decode pickled image/video payloads (bytes or paths) into image tensors."""
            extension = re.sub(r".*[.]", "", key).lower()
            if extension not in self.extensions:
                return None
            payload = module(UTILS).safe_pickle_loads(data)
            image_key = self.extensions_mapping[extension]
            if extension == "jpgs":
                return [
                    self.image_handler(image_key, self._load(item)) for item in payload
                ]
            decoded = []
            for video in payload:
                frames = [video] if isinstance(video, (str, bytes)) else video
                decoded.append(
                    [self.image_handler(image_key, self._load(f)) for f in frames]
                )
            return decoded

    videohandler.__module__ = original.__module__
    videohandler.__qualname__ = original.__qualname__
    videohandler.__doc__ = original.__doc__
    return videohandler


def wrap_chatml_init(original):
    """``ChatMLWebdataset(..., vision_root=...)``: hand the root to its video handler."""

    @functools.wraps(original)
    def __init__(
        self,
        path,
        *,
        auto_decode=True,
        image_decode_spec=None,
        vision_root: str | None = None,
        **kwargs,
    ):
        original(
            self,
            path,
            auto_decode=auto_decode,
            image_decode_spec=image_decode_spec,
            **kwargs,
        )
        if vision_root is None:
            return
        handler_cls = module(UTILS).videohandler
        handlers = getattr(getattr(self, "_decoder", None), "handlers", None) or []
        matched = [
            h
            for h in handlers
            if isinstance(h, handler_cls) and hasattr(h, "vision_root")
        ]
        if not matched:
            raise ValueError(
                "vision_root was given but ChatMLWebdataset installed no path-aware video "
                "handler (auto_decode=False or the videohandler patch is disabled)"
            )
        for handler in matched:
            handler.vision_root = Path(vision_root).expanduser()

    return __init__


def module(name: str):
    """An already-imported upstream module, looked up at call time so later
    rebinding of its globals is honoured exactly as the original body would."""
    return sys.modules[name]


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

#: chatml.webdataset helpers are source-verified byte-identical across
#: Megatron-Bridge 0.4.2-0.7.1; <0.8 is a conservative re-check bound
#: (no 0.8 release exists yet).
_BRIDGE_STABLE_GATES = ("megatron-bridge >=0.4.2,<0.8",)
_UTILS = UTILS
_VIDEO_HANDLER_ID = "megatron.bridge.energon.chatml.path-payloads"


def _video_handler(current):
    return video_handler_with_paths(current)


def _chatml_init(current):
    return wrap_chatml_init(current)


PATCHES = (
    AttrPatch(
        id=_VIDEO_HANDLER_ID,
        target=f"{_UTILS}:videohandler",
        replace=_video_handler,
        version_gates=_BRIDGE_STABLE_GATES,
        rationale=(
            "The energon ChatML decoder only accepts pickled image bytes in jpgs/mp4s/"
            "videos fields, so preparing a WebDataset copies every image into the "
            "shards (LLaVA-Pretrain: 558k images). The MUSA 0.4.1 line stored paths "
            "instead and resolved them at decode time (497a4ff6)."
        ),
        strategy=(
            "Subclass keeping the upstream name: entries that are str paths are read "
            "from disk (relative to vision_root, else the working directory) or, if "
            "absent, from a member of a *.zip in a parent directory; bytes decode as "
            "upstream. A video entry that is a single path/bytes is one frame. Zip "
            "readers are per process and dropped on pickling."
        ),
        upstream="Megatron-Bridge 0.4.2/0.6.2 data/energon/task_encoder_utils.py:videohandler",
        remove_when="Remove when upstream decodes path payloads in ChatML shards.",
    ),
    AttrPatch(
        id="megatron.bridge.energon.chatml.vision-root",
        target=f"{_UTILS}:ChatMLWebdataset.__init__",
        replace=_chatml_init,
        requires=(_VIDEO_HANDLER_ID,),
        version_gates=_BRIDGE_STABLE_GATES,
        rationale=(
            "Relative path payloads need a root, which the dataset's "
            ".nv-meta/dataset.yaml passes to ChatMLWebdataset as vision_root; the "
            "upstream constructor forwards unknown keywords to energon and fails "
            "(497a4ff6)."
        ),
        strategy=(
            "Wrapper: accept vision_root, run the upstream constructor, then hand the "
            "root to the installed path-aware video handler. Without vision_root the "
            "call is upstream's; with it but no such handler (auto_decode=False) it "
            "raises instead of silently ignoring the root. Requires the handler patch."
        ),
        upstream=(
            "Megatron-Bridge 0.4.2/0.6.2 data/energon/task_encoder_utils.py:"
            "ChatMLWebdataset.__init__ (0.6.2 changed the body, not the signature or "
            "the _decoder.handlers this wrapper reads)"
        ),
        remove_when="Remove together with megatron.bridge.energon.chatml.path-payloads.",
    ),
)

"""Logging for the retained experiment modules and machine-readable markers."""

import logging

_LOGGER = logging.getLogger("vit_bubble")


def emit(*values: object, sep: str = " ", flush: bool = False) -> None:
    """Log one original marker message without changing its field order."""
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(message)s")
    _LOGGER.info(sep.join(str(value) for value in values))

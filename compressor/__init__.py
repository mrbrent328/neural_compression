"""Compressors package for context‑aware data compression.

This module exposes the high‑level API and CLI entry point used by the
``compressor`` command line tool.  The actual implementation lives in
submodules such as :mod:`compressor.model`, :mod:`compressor.trainer`,
and :mod:`compressor.extract`.  Importing ``compressor`` gives access to the
public classes and functions.

Example:
    >>> from compressor import AutoEncoder
    >>> model = AutoEncoder(latent_dim=2)
"""

from .model import AutoEncoder
from .trainer import Trainer
from .extract import StructureExtractor
from .cli import main as cli_main  # used by python -m compressor

__all__ = [
    "AutoEncoder",
    "Trainer",
    "StructureExtractor",
    "cli_main",
]
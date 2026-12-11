"""Persistent-Structure LM (PS-LM): latent/shared-constructor language model.

Public surface: config presets, model, trainer, interaction (generate/chat),
evaluation, checkpoint export/materialisation, and honest accounting vs
Qwen3.5-9B. See docs/PSLM_9B_DESIGN.md for the design + evidence.
"""
from .config import PSLMConfig, get_preset
from .model import PSLM

__all__ = ["PSLMConfig", "PSLM", "get_preset"]
__version__ = "0.1.0"

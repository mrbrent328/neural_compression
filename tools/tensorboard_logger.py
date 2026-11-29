#!/usr/bin/env python3
"""Optional, low-overhead TensorBoard instrumentation for PyTorch experiments.

The logger is deliberately observational: it never changes model outputs,
losses, gradients, optimizer state, or checkpoint contents.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional

import torch
from torch import nn


class TensorBoardLogger:
    """Log training scalars and inspectable internal state without owning training."""

    def __init__(
        self,
        log_dir: str | Path,
        model: nn.Module,
        *,
        histogram_every: int = 100,
        purge_step: Optional[int] = None,
        sample_limit: int = 8192,
    ) -> None:
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as exc:
            raise RuntimeError(
                "TensorBoard logging requires the optional 'tensorboard' package. "
                "Install it with: python -m pip install tensorboard"
            ) from exc

        if histogram_every < 1:
            raise ValueError("histogram_every must be >= 1")
        self.writer = SummaryWriter(
            log_dir=str(log_dir),
            purge_step=purge_step,
            flush_secs=30,
        )
        self.model = model
        self.histogram_every = int(histogram_every)
        self.sample_limit = int(sample_limit)
        self._latest_activations: dict[str, torch.Tensor] = {}
        self._hooks = []
        self._attach_constructor_hooks()

    def _attach_constructor_hooks(self) -> None:
        """Capture only the latest detached row/column constructor outputs."""
        constructor = getattr(self.model, "constructor", None)
        if constructor is None:
            return
        for name in ("row_net", "col_net"):
            module = getattr(constructor, name, None)
            if module is None:
                continue

            def capture(_module, _inputs, output, tag=name):
                if isinstance(output, (tuple, list)):
                    output = output[0]
                if isinstance(output, torch.Tensor):
                    # Detach immediately: never retain an autograd graph.
                    self._latest_activations[tag] = output.detach()

            self._hooks.append(module.register_forward_hook(capture))

    @staticmethod
    def _group_name(parameter_name: str) -> str:
        name = parameter_name.lower()
        if "constructor" in name:
            return "constructor"
        if name.endswith(".z") or name.endswith(".log_gain"):
            return "latent_codes"
        if ".attn." in name or "attention" in name:
            return "attention"
        return "other"

    def add_text(self, tag: str, text: str, step: int = 0) -> None:
        self.writer.add_text(tag, text, global_step=step)

    def log_scalars(self, step: int, scalars: Mapping[str, float | int]) -> None:
        for tag, value in scalars.items():
            self.writer.add_scalar(tag, float(value), step)

    def _log_gradient_norms(self, step: int) -> None:
        # Accumulate on-device and synchronize only once per group. Calling
        # .item() for every parameter would stall the GPU on large models.
        squared: dict[str, torch.Tensor] = {}
        for name, parameter in self.model.named_parameters():
            grad = parameter.grad
            if grad is None:
                continue
            group = self._group_name(name)
            value = grad.detach().float().pow(2).sum()
            squared[group] = value if group not in squared else squared[group] + value
        for group, total in squared.items():
            self.writer.add_scalar(
                f"gradients/{group}_global_l2", float(total.sqrt().item()), step
            )

    def _log_latents(self, step: int) -> None:
        latent_values = []
        for name, parameter in self.model.named_parameters():
            if name.endswith(".z"):
                value = parameter.detach().float().reshape(-1)
                latent_values.append(value)
                self.writer.add_scalar(
                    f"latents/{name.replace('.', '/')}_l2",
                    float(value.norm(2).item()),
                    step,
                )
            elif name.endswith(".log_gain"):
                self.writer.add_scalar(
                    f"latents/{name.replace('.', '/')}",
                    float(parameter.detach().float().item()),
                    step,
                )
        if latent_values:
            self.writer.add_histogram(
                "latents/all_codes", torch.cat(latent_values).cpu(), step
            )

    def _log_histograms(self, step: int) -> None:
        for name, parameter in self.model.named_parameters():
            if self._group_name(name) not in {"constructor", "latent_codes"}:
                continue
            self.writer.add_histogram(
                f"parameters/{name.replace('.', '/')}",
                parameter.detach().float().cpu(),
                step,
            )
            if parameter.grad is not None and self._group_name(name) == "constructor":
                self.writer.add_histogram(
                    f"gradients/{name.replace('.', '/')}",
                    parameter.grad.detach().float().cpu(),
                    step,
                )

        for name, activation in self._latest_activations.items():
            sample = activation.reshape(-1)[: self.sample_limit].float().cpu()
            if sample.numel():
                self.writer.add_histogram(f"constructor_activations/{name}", sample, step)
                self.writer.add_scalar(
                    f"constructor_activations/{name}_mean", sample.mean().item(), step
                )
                self.writer.add_scalar(
                    f"constructor_activations/{name}_std", sample.std(unbiased=False).item(), step
                )

    def log_step(self, step: int, scalars: Mapping[str, float | int]) -> None:
        """Log routine scalars and periodic gradient/latent diagnostics."""
        self.log_scalars(step, scalars)
        self._log_gradient_norms(step)
        self._log_latents(step)
        if step % self.histogram_every == 0:
            self._log_histograms(step)
        self.writer.flush()

    def close(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        self.writer.close()

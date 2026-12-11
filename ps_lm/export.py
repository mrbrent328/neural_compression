"""Checkpoint save/load + dense materialisation export.

`materialize` turns a latent/lowrank model into a dense-equivalent model
(same shell, SwiGLU weights = generated L@R * gain). Serving the exported
model costs ordinary dense matmuls and needs no constructor at runtime —
this is the deployment path if the latent hypothesis wins on quality per
persistent parameter but loses on per-token generation cost.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import torch

from .config import PSLMConfig
from .model import PSLM


def save_checkpoint(model: PSLM, path: str | Path, extra: dict | None = None) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {"config": model.cfg.to_dict(), "state_dict": model.state_dict(),
               "extra": extra or {}}
    torch.save(payload, p)
    return p


def load_model(path: str | Path, device: str = "cpu", dtype=None) -> PSLM:
    """Accepts both export checkpoints ({config,state_dict}) and trainer
    checkpoints ({config,model,optimizer,...}) from train.latest/best.pt."""
    payload = torch.load(path, map_location=device, weights_only=False)
    cfg = PSLMConfig.from_dict(payload["config"])
    model = PSLM(cfg)
    model.load_state_dict(payload.get("state_dict", payload.get("model")))
    model.to(device)
    if dtype is not None:
        model.to(dtype)
    model.eval()
    model.clear_factor_cache()
    return model


@torch.no_grad()
def materialize_dense(model: PSLM) -> PSLM:
    """Return a new dense-mode PSLM with identical shell + generated weights."""
    cfg = PSLMConfig.from_dict(model.cfg.to_dict())
    cfg.mode = "dense"
    dense = PSLM(cfg)
    sd = model.materialize_dense_state()
    missing, unexpected = dense.load_state_dict(sd, strict=False)
    # strict=False only tolerates constructor-side extras (already filtered);
    # anything missing in the dense shell is a real bug.
    bad_missing = [m for m in missing if "constructor" not in m]
    if bad_missing or unexpected:
        raise RuntimeError(f"materialisation mismatch missing={bad_missing} unexpected={unexpected}")
    dense.eval()
    return dense


def export_materialized(model: PSLM, out_dir: str | Path) -> dict:
    dense = materialize_dense(model)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = save_checkpoint(dense, out / "materialized.pt",
                           extra={"exported_from_mode": model.cfg.mode,
                                  "note": "dense-equivalent export; logits match source within fp tolerance"})
    meta = {"config": dense.cfg.to_dict(), "source_mode": model.cfg.mode,
            "checkpoint": str(path)}
    (out / "config.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta

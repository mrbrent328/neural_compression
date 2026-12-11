"""`python -m ps_lm ...` command line: info / doctor / train / eval /
generate / chat / export. All commands work offline; nothing downloads."""
from __future__ import annotations

import argparse
import json
import platform
import sys

import torch


def _cmd_info(a) -> int:
    from .accounting import compare_to_qwen, find_persistent_9b
    from .config import get_preset

    cfg = get_preset(a.preset, a.mode)
    print(json.dumps(compare_to_qwen(cfg), indent=2))
    if a.show_persistent_search:
        print("\nClosest *persistent*-9B latent geometries (for contrast):")
        for r in find_persistent_9b(9.0):
            print(f"  d={r['d_model']} L={r['n_layers']}: persistent {r['persistent_B']}B, "
                  f"dense-equiv {r['dense_equiv_B']}B")
    return 0


def _cmd_doctor(a) -> int:
    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_devices": torch.cuda.device_count(),
    }
    for mod in ("transformers", "tokenizers", "numpy"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "present")
        except Exception as e:
            info[mod] = f"missing ({e})"
    print(json.dumps(info, indent=2))
    if not torch.cuda.is_available():
        print("note: CPU-only environment — 9B-scale runs need a GPU cluster; "
              "tiny/research_small pilots run on CPU.")
    return 0


def _load(a):
    from .export import load_model
    from .tokenizer import load_tokenizer

    model = load_model(a.checkpoint, device=a.device)
    tok = load_tokenizer(a.tokenizer)
    if tok.vocab_size != model.cfg.vocab_size and not a.allow_vocab_mismatch:
        raise SystemExit(f"tokenizer vocab {tok.vocab_size} != checkpoint vocab "
                         f"{model.cfg.vocab_size}; pass --tokenizer <tokenizer.json> or --allow-vocab-mismatch")
    return model, tok


def _cmd_generate(a) -> int:
    from .generate import SamplerConfig, generate_text

    model, tok = _load(a)
    sampler = SamplerConfig(greedy=a.greedy, temperature=a.temperature, top_p=a.top_p, top_k=a.top_k)
    text = generate_text(model, tok, a.prompt, a.max_new_tokens, sampler, a.device, a.seed)
    print(text)
    return 0


def _cmd_chat(a) -> int:
    from .generate import ChatSession, SamplerConfig

    model, tok = _load(a)
    sampler = SamplerConfig(greedy=a.greedy, temperature=a.temperature, top_p=a.top_p)
    chat = ChatSession(model, tok, device=a.device, sampler=sampler,
                       max_new_tokens=a.max_new_tokens)
    if not sys.stdin.isatty():  # piped: read lines until EOF (testable)
        text = sys.stdin.read().strip()
        if text:
            print(chat.reply(text))
        return 0
    print("PS-LM chat — ctrl-D to exit")
    while True:
        try:
            line = input("you> ")
        except EOFError:
            break
        if line.strip():
            print("pslm>", chat.reply(line))
    return 0


def _cmd_eval(a) -> int:
    from .data import TokenArray
    from .eval import evaluate_multiple_choice, evaluate_perplexity

    model, tok = _load(a)
    out = {}
    if a.data:
        toks = TokenArray.from_bin(a.data)
        out["perplexity"] = evaluate_perplexity(model, toks, context=min(a.context, model.cfg.context),
                                                stride=a.stride, batch_size=a.batch_size, device=a.device)
    if a.mc_jsonl:
        out["multiple_choice"] = evaluate_multiple_choice(model, tok, a.mc_jsonl, a.device)
    print(json.dumps(out, indent=2))
    return 0


def _cmd_export(a) -> int:
    from .export import export_materialized, load_model

    model = load_model(a.checkpoint, device="cpu")
    meta = export_materialized(model, a.out)
    print(json.dumps(meta, indent=2))
    return 0


def _cmd_train(a) -> int:
    from .train import TrainConfig, train

    fields = TrainConfig.__dataclass_fields__  # type: ignore[attr-defined]
    tc = TrainConfig(**{k: getattr(a, k, fields[k].default) for k in fields})
    summary = train(tc)
    print(json.dumps({k: summary[k] for k in ("output_dir", "best_val", "smoke")}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ps_lm", description="Persistent-Structure LM")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("info", help="parameter/FLOP accounting vs Qwen3.5-9B")
    pi.add_argument("--preset", default="ps9b_equiv")
    pi.add_argument("--mode", choices=("dense", "lowrank", "latent"), default="latent")
    pi.add_argument("--show-persistent-search", action="store_true")
    pi.set_defaults(func=_cmd_info)

    pd = sub.add_parser("doctor", help="environment check")
    pd.set_defaults(func=_cmd_doctor)

    pt = sub.add_parser("train", help="matched trainer; e.g. train --smoke --mode latent")
    pt.add_argument("--preset", default="tiny")
    pt.add_argument("--mode", choices=("dense", "lowrank", "latent"), default="latent")
    pt.add_argument("--data-dir", default=None)
    pt.add_argument("--text-file", default=None)
    pt.add_argument("--tokenizer", default="byte")
    pt.add_argument("--output-dir", default="runs/ps_lm")
    pt.add_argument("--steps", type=int, default=200)
    pt.add_argument("--batch-size", type=int, default=8)
    pt.add_argument("--grad-accum", type=int, default=1)
    pt.add_argument("--context", type=int, default=None)
    pt.add_argument("--lr", type=float, default=3e-4)
    pt.add_argument("--warmup-steps", type=int, default=20)
    pt.add_argument("--schedule", choices=("cosine", "cosine_restart"), default="cosine")
    pt.add_argument("--weight-decay", type=float, default=0.1)
    pt.add_argument("--constructor-lr-mult", type=float, default=1.0)
    pt.add_argument("--seed", type=int, default=1337)
    pt.add_argument("--eval-every", type=int, default=50)
    pt.add_argument("--log-every", type=int, default=10)
    pt.add_argument("--eval-batches", type=int, default=8)
    pt.add_argument("--device", default="auto")
    pt.add_argument("--bf16", action="store_true")
    pt.add_argument("--mtp-weight", type=float, default=0.3)
    pt.add_argument("--resume", default=None)
    pt.add_argument("--smoke", action="store_true", help="2-step plumbing test (NOT capability training)")
    pt.set_defaults(func=_cmd_train)

    for name, fn in (("generate", _cmd_generate), ("chat", _cmd_chat)):
        pc = sub.add_parser(name)
        pc.add_argument("--checkpoint", required=True)
        pc.add_argument("--tokenizer", default="byte")
        pc.add_argument("--device", default="cpu")
        pc.add_argument("--allow-vocab-mismatch", action="store_true")
        pc.add_argument("--temperature", type=float, default=0.8)
        pc.add_argument("--top-p", type=float, default=0.0)
        pc.add_argument("--top-k", type=int, default=0)
        pc.add_argument("--greedy", action="store_true")
        pc.add_argument("--seed", type=int, default=0)
        if name == "generate":
            pc.add_argument("--prompt", default="The ")
            pc.add_argument("--max-new-tokens", type=int, default=32)
        else:
            pc.add_argument("--max-new-tokens", type=int, default=64)
        pc.set_defaults(func=fn)

    pe = sub.add_parser("eval")
    pe.add_argument("--checkpoint", required=True)
    pe.add_argument("--tokenizer", default="byte")
    pe.add_argument("--device", default="cpu")
    pe.add_argument("--allow-vocab-mismatch", action="store_true")
    pe.add_argument("--data", default=None, help="uint32 .bin token file")
    pe.add_argument("--mc-jsonl", default=None)
    pe.add_argument("--context", type=int, default=512)
    pe.add_argument("--stride", type=int, default=128)
    pe.add_argument("--batch-size", type=int, default=4)
    pe.set_defaults(func=_cmd_eval)

    px = sub.add_parser("export", help="materialise dense-equivalent checkpoint")
    px.add_argument("--checkpoint", required=True)
    px.add_argument("--out", required=True)
    px.set_defaults(func=_cmd_export)
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    return int(a.func(a))


if __name__ == "__main__":
    raise SystemExit(main())

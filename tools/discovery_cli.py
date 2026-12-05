#!/usr/bin/env python3
"""Read-only LM Studio tool-calling harness for Neural Compression discovery.

Python 3.10+, standard library only. The model can list, search, and read
files beneath --root. It cannot execute commands or modify the project tree.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fnmatch
import json
import os
from pathlib import Path
import sys
import urllib.error
import urllib.request

DEFAULT_URL = "http://localhost:1234/v1"
IGNORES = {".git", ".venv", "venv", "__pycache__", "node_modules", ".pytest_cache"}
MAX_FILE_BYTES = 120_000


def iter_files(folder, max_depth=None):
    """Walk without descending into caches, hidden repo metadata, or symlinks."""
    for current, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs
                         if d not in IGNORES and not (Path(current) / d).is_symlink())
        depth = len(Path(current).relative_to(folder).parts)
        if max_depth is not None and depth >= max_depth:
            dirs[:] = []
        for name in sorted(files):
            path = Path(current) / name
            if not path.is_symlink():
                yield path

SYSTEM = """You are a research-archaeology assistant for Neural Compression.
Reconstruct how historical experiments were actually run, their repeatable
steps, controls, measurements, and governing documents. This is READ-ONLY.

Rules:
- Inspect evidence; do not assume filenames or procedures.
- Cite every factual claim with repository-relative paths and line numbers.
- Label evidence VERIFIED (direct code/output), CORROBORATED, REPORTED
  (documentation/conversation only), INFERRED, or UNKNOWN.
- A run instruction is not proof a run occurred. A planning note is not a result.
- Separate canonical project workflow from individual experiment protocols.
- Distinguish shared practices from family-specific methods.
- Preserve negative results, limitations, and missing artifacts.
- Never invent commands, seeds, splits, measurements, or results.
- Do not propose experiments, execute code, or change research direction.

Deliver: (1) recurring procedure in order; (2) actual protocols by experiment
family; (3) governing/recording documents; (4) controls, validation, metrics,
outputs and failure checks; (5) gaps/confidence; (6) a reusable discovery
checklist. Be concise and evidence-led, not merely fluent.
"""


def tool(name, description, properties, required):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties,
                       "required": required, "additionalProperties": False}}}


TOOLS = [
    tool("list_files", "List files beneath a relative directory. Use glob pattern and bounded depth.", {
        "directory": {"type": "string"}, "pattern": {"type": "string"},
        "max_depth": {"type": "integer"}}, ["directory"]),
    tool("read_file", "Read a UTF-8 text file; optional 1-based line range.", {
        "path": {"type": "string"}, "start_line": {"type": "integer"},
        "end_line": {"type": "integer"}}, ["path"]),
    tool("search_text", "Search literal case-insensitive text; returns paths and line numbers.", {
        "query": {"type": "string"}, "directory": {"type": "string"},
        "file_pattern": {"type": "string"}}, ["query"]),
]


class Harness:
    def __init__(self, root, base_url, model, timeout=180):
        self.root = Path(root).resolve()
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.trace = []

    def api(self, endpoint, payload=None):
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(self.base_url + endpoint, data=data,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(f"LM Studio API unavailable: {exc}") from exc

    def path(self, value):
        lexical = self.root / value
        try:
            lexical.relative_to(self.root)
        except ValueError:
            raise ValueError("Path escapes the permitted project root")
        current = self.root
        for part in Path(value).parts:
            if part in ("", "."):
                continue
            current = current / part
            if current.is_symlink():
                raise ValueError("Symlinks are not readable")
        candidate = lexical.resolve()
        try:
            candidate.relative_to(self.root)
        except ValueError:
            raise ValueError("Path escapes the permitted project root")
        return candidate

    def call_tool(self, name, args):
        if name == "list_files":
            folder = self.path(args.get("directory", "."))
            if not folder.is_dir():
                return {"error": "Not a directory"}
            pattern = args.get("pattern", "*")
            depth = max(0, min(int(args.get("max_depth", 4)), 8))
            found = []
            for p in iter_files(folder, max_depth=depth):
                if fnmatch.fnmatch(p.name, pattern):
                    found.append(str(p.relative_to(self.root)))
                if len(found) == 500:
                    break
            return {"files": found, "limit_reached": len(found) == 500}

        if name == "read_file":
            p = self.path(args["path"])
            if not p.is_file():
                return {"error": "File not found"}
            if p.stat().st_size > MAX_FILE_BYTES:
                return {"error": f"File exceeds {MAX_FILE_BYTES} bytes; use a line range or search_text"}
            try:
                lines = p.read_text(encoding="utf-8").splitlines()
            except UnicodeDecodeError:
                return {"error": "Not a UTF-8 text file"}
            start = max(1, int(args.get("start_line", 1)))
            end = min(len(lines), int(args.get("end_line", len(lines))))
            if end < start:
                return {"error": "end_line must be >= start_line"}
            return {"path": str(p.relative_to(self.root)), "total_lines": len(lines),
                    "content": "\n".join(f"{i}: {lines[i-1]}" for i in range(start, end + 1))}

        if name == "search_text":
            query = args["query"].casefold()
            folder = self.path(args.get("directory", "."))
            pattern = args.get("file_pattern", "*")
            matches = []
            for p in iter_files(folder):
                if not fnmatch.fnmatch(p.name, pattern):
                    continue
                try:
                    if p.stat().st_size > MAX_FILE_BYTES:
                        continue
                    lines = p.read_text(encoding="utf-8").splitlines()
                except (OSError, UnicodeDecodeError):
                    continue
                for number, line in enumerate(lines, 1):
                    if query in line.casefold():
                        matches.append({"path": str(p.relative_to(self.root)),
                                        "line": number, "text": line[:500]})
                        if len(matches) == 100:
                            return {"matches": matches, "limit_reached": True}
            return {"matches": matches, "limit_reached": False}
        return {"error": f"Unknown tool: {name}"}

    def run(self, task, max_steps, output):
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": task}]
        final = ""
        for step in range(1, max_steps + 1):
            result = self.api("/chat/completions", {
                "model": self.model, "messages": messages, "tools": TOOLS,
                "tool_choice": "auto", "temperature": 0.1, "stream": False})
            msg = result["choices"][0]["message"]
            messages.append(msg)
            calls = msg.get("tool_calls") or []
            if not calls:
                final = msg.get("content") or ""
                if final:
                    break
                continue
            for call in calls:
                fn = call["function"]
                args = {}
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                    data = self.call_tool(fn["name"], args)
                except Exception as exc:
                    data = {"error": str(exc)}
                self.trace.append({"step": step, "tool": fn["name"],
                                   "arguments": args, "result": data})
                messages.append({"role": "tool", "tool_call_id": call["id"],
                                 "content": json.dumps(data, ensure_ascii=False)})
        if not final:
            messages.append({"role": "user", "content":
                "Tool budget reached. Give your evidence-cited report now; mark uninspected details UNKNOWN."})
            result = self.api("/chat/completions", {
                "model": self.model, "messages": messages, "temperature": 0.1,
                "stream": False})
            final = result["choices"][0]["message"].get("content") or "No report returned."

        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        stamp = dt.datetime.now().astimezone().isoformat(timespec="seconds")
        (output / "discovery_report.md").write_text(
            f"# Discovery Report\n\nGenerated: {stamp}\nModel: `{self.model}`\n"
            f"Project: `{self.root}`\n\n{final}\n", encoding="utf-8")
        (output / "discovery_trace.json").write_text(json.dumps({
            "generated_at": stamp, "model": self.model, "root": str(self.root),
            "trace": self.trace}, indent=2, ensure_ascii=False), encoding="utf-8")
        return final


def main():
    parser = argparse.ArgumentParser(description="Read-only local-model project discovery")
    parser.add_argument("--root", default=".", help="Local project clone")
    parser.add_argument("--base-url", default=os.getenv("LM_STUDIO_BASE_URL", DEFAULT_URL))
    parser.add_argument("--model", default=os.getenv("LM_STUDIO_MODEL"))
    parser.add_argument("--task", default=(
        "Reconstruct the Neural Compression experimental workflow and how historical "
        "tests were actually run. Start with PROJECT_WORKFLOW.md, the latest handoff "
        "and research log; inspect representative scripts, READMEs, configs and results. "
        "Focus on recurring steps and the documents used to follow them. Cite evidence "
        "and identify gaps. Do not propose a new experiment."))
    parser.add_argument("--output", default="discovery_runs/first_pass")
    parser.add_argument("--max-steps", type=int, default=24)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--list-models", action="store_true")
    args = parser.parse_args()
    if not Path(args.root).is_dir():
        parser.error(f"Project root does not exist: {args.root}")
    agent = Harness(args.root, args.base_url, args.model or "", args.timeout)
    try:
        models = agent.api("/models").get("data", [])
        ids = [m.get("id") for m in models if m.get("id")]
        if args.list_models:
            print("\n".join(ids) if ids else "No loaded models reported.")
            return 0
        if not ids:
            raise RuntimeError("No loaded model found. Load one in LM Studio first.")
        if not agent.model:
            agent.model = ids[0]
        elif agent.model not in ids:
            print(f"Warning: {agent.model!r} not listed by /v1/models; trying it.", file=sys.stderr)
        report = agent.run(args.task, max(1, min(args.max_steps, 100)), args.output)
        print(report)
        print(f"\nSaved report and trace under: {args.output}")
        return 0
    except (RuntimeError, KeyError, IndexError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

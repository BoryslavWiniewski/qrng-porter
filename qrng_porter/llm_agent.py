"""Local-LLM rewrite agent (Ollama).

For each file that uses classical RNG, a local model (default: qwen2.5-coder)
rewrites it to use the quantum_rng shim. The agent loop is:

    plan:     the libcst scanner tells the model exactly which RNG sites exist
    act:      the model returns the full rewritten file
    verify:   the result must (1) parse, (2) leave no classical RNG sites,
              (3) not touch unrelated code beyond a size tolerance
    retry:    on failure the errors are sent back to the model (max N tries)
    fallback: if the model never passes, the deterministic libcst rewrite is used

No cloud model is involved: all calls go to the Ollama server at OLLAMA_HOST
(default http://localhost:11434).
"""
from __future__ import annotations

import ast
import difflib
import os
import re
import textwrap
from dataclasses import dataclass

import requests

from . import rewrite

DEFAULT_MODEL = os.environ.get("QRNG_LLM_MODEL", "qwen2.5-coder")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
if not OLLAMA_HOST.startswith("http"):
    OLLAMA_HOST = "http://" + OLLAMA_HOST

SYSTEM_PROMPT = """You are a careful Python refactoring agent. You port code from classical
pseudo-random number generators to a quantum random source. You change ONLY
random-number-generation code and keep everything else byte-for-byte identical
(comments, formatting, names, logic).

The project contains a package `quantum_rng` with these drop-in replacements:

  Python stdlib `random`:
    import random                -> from quantum_rng import compat_random as random
    import random as r           -> from quantum_rng import compat_random as r
    from random import a, b      -> from quantum_rng.compat_random import a, b
  NumPy:
    np.random.<fn>(...)          -> _qnp_random.<fn>(...)   and add at the top:
                                    from quantum_rng import np_random as _qnp_random
    from numpy.random import x   -> from quantum_rng.np_compat import x
    import numpy.random as npr   -> from quantum_rng import np_random as npr
    np.random.default_rng(seed)  -> _qnp_random.default_rng(seed)

Keep `import numpy as np` (it is still used for non-random functions).
Keep seed calls; quantum_rng accepts and ignores them.
Do not add explanations inside the code.
Reply with the complete rewritten file in a single ```python code block and nothing else."""


@dataclass
class AgentResult:
    code: str
    changes: list[str]
    engine: str          # "ollama:<model>" or "libcst-fallback"
    attempts: int
    notes: list[str]


class OllamaClient:
    """Talks to Ollama over HTTP.

    OLLAMA_TRANSPORT=windows-curl lets code running in WSL reach an Ollama
    server on the Windows host (which only listens on 127.0.0.1) by calling
    Windows' curl.exe through WSL interop, so it can use the Windows GPU.
    """

    def __init__(self, model: str = DEFAULT_MODEL, host: str = OLLAMA_HOST, timeout: int = 900):
        self.model, self.host, self.timeout = model, host, timeout
        self.transport = os.environ.get("OLLAMA_TRANSPORT", "http")

    def _request(self, method: str, path: str, payload: dict | None = None, timeout: int = 30) -> dict:
        url = f"{self.host}{path}"
        if self.transport == "windows-curl":
            import json
            import subprocess
            cmd = ["curl.exe", "-s", "-f", "--max-time", str(timeout), "-X", method, url]
            if payload is not None:
                cmd += ["-H", "Content-Type: application/json", "--data-binary", "@-"]
            out = subprocess.run(cmd, input=json.dumps(payload) if payload else None,
                                 capture_output=True, text=True, encoding="utf-8")
            if out.returncode:
                raise requests.ConnectionError(f"curl.exe exit {out.returncode}: {out.stderr.strip()}")
            return json.loads(out.stdout)
        r = requests.request(method, url, json=payload, timeout=timeout)
        r.raise_for_status()
        return r.json()

    def check(self) -> None:
        try:
            tags = self._request("GET", "/api/tags", timeout=5)
        except (requests.RequestException, OSError) as e:
            raise RuntimeError(f"Ollama is not reachable at {self.host}. Start it with `ollama serve`.") from e
        names = sorted(m["name"] for m in tags.get("models", []))
        if self.model in names:
            return
        # accept a bare name ("qwen2.5-coder") for any installed tag ("qwen2.5-coder:14b")
        tagged = [n for n in names if n.split(":")[0] == self.model]
        if not tagged:
            raise RuntimeError(f"Model '{self.model}' not found in Ollama. Available: {names}")
        self.model = tagged[0]

    def chat(self, messages: list[dict]) -> str:
        data = self._request("POST", "/api/chat", timeout=self.timeout, payload={
            "model": self.model, "messages": messages, "stream": False,
            "options": {"temperature": 0, "num_ctx": int(os.environ.get("QRNG_LLM_CTX", "8192"))},
        })
        return data["message"]["content"]


def _extract_code(reply: str) -> str | None:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", reply, flags=re.S)
    if blocks:
        return max(blocks, key=len)
    return reply if "import" in reply else None


def _verify(original: str, candidate: str) -> list[str]:
    problems = []
    try:
        ast.parse(candidate)
    except SyntaxError as e:
        return [f"SyntaxError at line {e.lineno}: {e.msg}"]
    _, remaining = rewrite.rewrite_source(candidate)
    if remaining:
        problems.append("Classical RNG still present: " + "; ".join(sorted(set(remaining))))
    # guard against the model rewriting/deleting unrelated code
    removed = [l for l in difflib.ndiff(original.splitlines(), candidate.splitlines())
               if l.startswith("- ") and "random" not in l and l[2:].strip()]
    if len(removed) > max(3, len(original.splitlines()) // 20):
        problems.append(f"{len(removed)} lines unrelated to RNG were changed or deleted; "
                        "only change random-number code. Examples: " + " | ".join(l[2:].strip()[:60] for l in removed[:3]))
    if "_qnp_random" in candidate and "import np_random as _qnp_random" not in candidate:
        problems.append("Uses _qnp_random but is missing `from quantum_rng import np_random as _qnp_random`.")
    return problems


WHOLE_FILE_LIMIT = int(os.environ.get("QRNG_LLM_WHOLE_FILE_CHARS", "6000"))

CHUNK_PROMPT = """You are a careful Python refactoring agent. You will get ONE function or method
from a larger file. In that file NumPy is imported as: {aliases}.

Rewrite ONLY random-number code inside it:
  <numpy alias>.random.<name>(...)   ->  _qnp_random.<name>(...)
  e.g. np.random.normal(0, 1, n)     ->  _qnp_random.normal(0, 1, n)
(`_qnp_random` is a quantum drop-in for numpy.random, imported at the top of the file.)
Calls on Python's `random` module stay exactly as they are (its import is swapped elsewhere).

Keep every other character the same: names, comments, docstrings, blank lines, logic.
Reply with the complete function in a single ```python code block and nothing else."""


def _function_chunks(code: str):
    """(start, end) 1-based line ranges of top-level functions and class methods."""
    tree = ast.parse(code)
    out = []

    def add(fn):
        start = min([fn.lineno] + [d.lineno for d in fn.decorator_list])
        out.append((start, fn.end_lineno))

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            add(node)
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    add(sub)
    return out


def _verify_chunk(original: str, candidate: str, aliases: set[str]) -> list[str]:
    try:
        ast.parse(candidate)
    except SyntaxError as e:
        return [f"SyntaxError at line {e.lineno}: {e.msg}"]
    problems = []
    left = rewrite.sites_in_snippet(candidate, aliases)
    if left:
        problems.append("Classical RNG still present: " + "; ".join(sorted(set(left))))
    changed = [l for l in difflib.ndiff(original.splitlines(), candidate.splitlines())
               if l[:2] in ("- ", "+ ") and "random" not in l and l[2:].strip()]
    if changed:
        problems.append(f"{len(changed)} lines unrelated to random numbers were changed, e.g. "
                        + " | ".join(l[2:].strip()[:60] for l in changed[:3]) + ". Change only the RNG calls.")
    return problems


def _rewrite_chunked(code: str, client: OllamaClient, max_attempts: int, path: str) -> AgentResult:
    aliases = rewrite.numpy_aliases(code)
    lines = code.splitlines(keepends=True)
    notes, model_chunks, fallback_chunks = [], 0, 0
    for start, end in reversed(_function_chunks(code)):  # bottom-up keeps line numbers valid
        original = textwrap.dedent("".join(lines[start - 1:end]))
        indent = re.match(r"[ \t]*", lines[start - 1]).group(0)
        sites = rewrite.sites_in_snippet(original, aliases)
        if not sites:
            continue
        name = re.search(r"def\s+(\w+)", original).group(1)
        messages = [{"role": "system", "content": CHUNK_PROMPT.format(aliases=", ".join(sorted(aliases)) or "(not imported)")},
                    {"role": "user", "content": f"File: {path}\nFunction: {name}\nRNG sites:\n- " + "\n- ".join(sites)
                                                + f"\n\n```python\n{original}```"}]
        new = None
        for attempt in range(1, max_attempts + 1):
            reply = client.chat(messages)
            cand = _extract_code(reply)
            cand = textwrap.dedent(cand) if cand else None
            problems = ["No ```python code block in reply."] if cand is None else _verify_chunk(original, cand, aliases)
            if not problems:
                new = cand
                break
            notes.append(f"{name} attempt {attempt}: " + " / ".join(problems))
            messages += [{"role": "assistant", "content": reply},
                         {"role": "user", "content": "That failed verification:\n- " + "\n- ".join(problems)
                                                     + "\nFix it and reply with the full function again."}]
        if new is None:
            fallback_chunks += 1
            notes.append(f"{name}: model never passed; libcst handles it")
            continue
        model_chunks += 1
        if not new.endswith("\n"):
            new += "\n"
        lines[start - 1:end] = [indent + l if l.strip() else l for l in new.splitlines(keepends=True)]
    # imports, the _qnp_random import line and module-level calls: deterministic pass
    final, _ = rewrite.rewrite_source("".join(lines))
    final = rewrite.ensure_qnp_import(final)
    _, all_sites = rewrite.rewrite_source(code)
    engine = f"ollama:{client.model} ({model_chunks} functions)" + (
        f" + libcst ({fallback_chunks} functions)" if fallback_chunks else "") + " + libcst imports"
    return AgentResult(final, all_sites, engine, model_chunks + fallback_chunks, notes)


def rewrite_file(code: str, client: OllamaClient, max_attempts: int = 3, path: str = "") -> AgentResult:
    """Small files: the model rewrites the whole file. Large files: function by function."""
    if len(code) > WHOLE_FILE_LIMIT:
        return _rewrite_chunked(code, client, max_attempts, path)
    _, sites = rewrite.rewrite_source(code)
    notes: list[str] = []
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"File: {path}\nRNG sites found by the scanner:\n- " + "\n- ".join(sites)
                                    + f"\n\nRewrite this file:\n```python\n{code}```"},
    ]
    for attempt in range(1, max_attempts + 1):
        reply = client.chat(messages)
        candidate = _extract_code(reply)
        problems = ["No ```python code block in reply."] if candidate is None else _verify(code, candidate)
        if not problems:
            if not candidate.endswith("\n") and code.endswith("\n"):
                candidate += "\n"
            return AgentResult(candidate, sites, f"ollama:{client.model}", attempt, notes)
        notes.append(f"attempt {attempt}: " + " / ".join(problems))
        messages += [{"role": "assistant", "content": reply},
                     {"role": "user", "content": "Your rewrite failed verification:\n- " + "\n- ".join(problems)
                                                 + "\nFix these and reply with the full file again."}]
    fixed, changes = rewrite.rewrite_source(code)
    notes.append("model output never passed verification; used deterministic libcst rewrite")
    return AgentResult(fixed, changes, "libcst-fallback", max_attempts, notes)

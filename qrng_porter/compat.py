"""Static check of a ported project. Never imports or runs the project's code.

For every ported file:
  1. it must still compile (compile() only, no execution)
  2. every function it calls on quantum_rng must exist in the library:
       native  - implemented directly from quantum bits
       hybrid  - NumPy method served by PCG64 seeded from quantum bits
       missing - would raise AttributeError at runtime (needs a manual fix)
"""
from __future__ import annotations

import ast
import random as _stdrandom
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import rewrite


def _public(obj) -> set[str]:
    return {n for n in dir(obj) if not n.startswith("_")}


def _library_api():
    # Import the trusted library only (not the ported project). Uses classes, not
    # instances, so no quantum bits are requested.
    import quantum_rng
    from quantum_rng import compat_random
    legacy = _public(type(quantum_rng.np_random))
    gen_native = _public(quantum_rng.QuantumGenerator)
    hybrid = _public(np.random.Generator)
    stdlib = _public(compat_random) & (_public(_stdrandom) | {"Random"})
    return {"legacy": legacy, "generator": gen_native, "hybrid": hybrid, "stdlib": stdlib}


@dataclass
class CompatReport:
    path: Path
    compile_error: str = ""
    native: set[str] = field(default_factory=set)
    hybrid: set[str] = field(default_factory=set)
    missing: set[str] = field(default_factory=set)

    @property
    def ok(self) -> bool:
        return not self.compile_error and not self.missing


class _Checker(ast.NodeVisitor):
    def __init__(self, api, report: CompatReport):
        self.api, self.r = api, report
        self.kind: dict[str, str] = {}      # local name -> "legacy" | "generator" | "stdlib"

    def _classify(self, kind: str, attr: str):
        if kind == "stdlib":
            (self.r.native if attr in self.api["stdlib"] else self.r.missing).add(f"random.{attr}")
            return
        native = self.api["legacy"] if kind == "legacy" else self.api["generator"]
        label = f"np.random.{attr}" if kind == "legacy" else f"Generator.{attr}"
        if attr in native:
            self.r.native.add(label)
        elif attr in self.api["hybrid"]:
            self.r.hybrid.add(label)
        else:
            self.r.missing.add(label)

    def visit_ImportFrom(self, node: ast.ImportFrom):
        mod = node.module or ""
        for a in node.names:
            local = a.asname or a.name
            if mod == "quantum_rng":
                if a.name == "compat_random":
                    self.kind[local] = "stdlib"
                elif a.name == "np_random":
                    self.kind[local] = "legacy"
                elif a.name == "default_rng":
                    self.kind[local] = "rng_factory"
            elif mod == "quantum_rng.compat_random":
                self._classify("stdlib", a.name)
            elif mod == "quantum_rng.np_compat":
                if a.name == "default_rng":
                    self.kind[local] = "rng_factory"
                elif a.name != "Generator":
                    self._classify("legacy", a.name)

    def visit_Assign(self, node: ast.Assign):
        # rng = <quantum>.default_rng(...) / default_rng(...) / RandomState(...)
        call = node.value
        if isinstance(call, ast.Call):
            f = call.func
            made = None
            if isinstance(f, ast.Name) and self.kind.get(f.id) == "rng_factory":
                made = "generator"
            elif isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and self.kind.get(f.value.id) == "legacy":
                made = {"default_rng": "generator", "Generator": "generator", "RandomState": "legacy"}.get(f.attr)
            if made:
                for t in node.targets:
                    name = t.attr if isinstance(t, ast.Attribute) else getattr(t, "id", None)
                    if name:
                        self.kind[name] = made
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute):
        base = node.value
        name = base.id if isinstance(base, ast.Name) else (base.attr if isinstance(base, ast.Attribute)
                                                           and isinstance(base.value, ast.Name)
                                                           and base.value.id == "self" else None)
        kind = self.kind.get(name or "")
        if kind in ("legacy", "generator", "stdlib"):
            self._classify(kind, node.attr)
        self.generic_visit(node)


def check_file(path: Path, api=None) -> CompatReport:
    api = api or _library_api()
    r = CompatReport(path)
    src = path.read_text(encoding="utf-8")
    try:
        compile(src, str(path), "exec", dont_inherit=True)
        tree = ast.parse(src)
    except SyntaxError as e:
        r.compile_error = f"line {e.lineno}: {e.msg}"
        return r
    _Checker(api, r).visit(tree)
    return r


def check_tree(root: Path, files: list[Path] | None = None) -> list[CompatReport]:
    api = _library_api()
    targets = files if files is not None else list(rewrite.iter_python_files(root))
    return [check_file(p, api) for p in targets]


def format_reports(reports: list[CompatReport], root: Path) -> str:
    lines = []
    for r in reports:
        rel = r.path.relative_to(root).as_posix()
        if r.compile_error:
            lines.append(f"- `{rel}`: DOES NOT COMPILE ({r.compile_error})")
            continue
        parts = []
        seeds = {n for n in r.native if n.rsplit(".", 1)[-1] in ("seed", "RandomState", "default_rng", "Random")}
        quantum = r.native - seeds
        if quantum:
            parts.append("quantum: " + ", ".join(f"`{n}`" for n in sorted(quantum)))
        if seeds:
            parts.append("seed/constructor calls kept, seeds ignored: " + ", ".join(f"`{n}`" for n in sorted(seeds)))
        if r.hybrid:
            parts.append("quantum-seeded PCG64: " + ", ".join(f"`{n}`" for n in sorted(r.hybrid)))
        if r.missing:
            parts.append("**unsupported, needs manual fix**: " + ", ".join(f"`{n}`" for n in sorted(r.missing)))
        lines.append(f"- `{rel}`: " + ("; ".join(parts) or "compiles"))
    return "\n".join(lines)

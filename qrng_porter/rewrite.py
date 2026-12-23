"""Find and rewrite classical RNG usage in Python source (via libcst,
which preserves comments and formatting).

Handled:
  import random [as r]                 -> from quantum_rng import compat_random as random
  from random import a, b              -> from quantum_rng.compat_random import a, b
  import numpy.random [as npr]         -> from quantum_rng import np_random as npr
  from numpy import random [as r]      -> from quantum_rng import np_random as random
  from numpy.random import x, y        -> from quantum_rng.np_compat import x, y
  np.random.<anything>                 -> _qnp_random.<anything>
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import libcst as cst
import libcst.matchers as m

QNP = "_qnp_random"
SKIP_DIRS = {".git", "venv", ".venv", "env", "node_modules", "build", "dist", "site-packages", "quantum_rng", "__pycache__"}


@dataclass
class FileReport:
    path: Path
    changes: list[str] = field(default_factory=list)


def _dotted(node) -> str:
    if isinstance(node, cst.Name):
        return node.value
    if isinstance(node, cst.Attribute):
        return f"{_dotted(node.value)}.{node.attr.value}"
    return ""


def _parse_stmt(code: str) -> cst.SimpleStatementLine:
    return cst.parse_statement(code)


class _NumpyAliases(cst.CSTVisitor):
    def __init__(self):
        self.aliases: set[str] = set()

    def visit_Import(self, node: cst.Import):
        for alias in node.names:
            if _dotted(alias.name) == "numpy":
                self.aliases.add(alias.asname.name.value if alias.asname else "numpy")
            elif _dotted(alias.name) == "numpy.random" and not alias.asname:
                self.aliases.add("numpy")


class RNGRewriter(cst.CSTTransformer):
    def __init__(self, numpy_aliases: set[str]):
        self.np = numpy_aliases
        self.changes: list[str] = []
        self.need_qnp_import = False

    # ---- import statements -------------------------------------------------
    def leave_SimpleStatementLine(self, original, updated):
        if len(updated.body) != 1:
            return updated
        stmt = updated.body[0]
        new = None
        if isinstance(stmt, cst.Import):
            new = self._rewrite_import(stmt)
        elif isinstance(stmt, cst.ImportFrom):
            new = self._rewrite_import_from(stmt)
        if new is None:
            return updated
        return cst.FlattenSentinel([s.with_changes(leading_lines=updated.leading_lines if i == 0 else ())
                                    for i, s in enumerate(new)])

    def _rewrite_import(self, stmt: cst.Import):
        out, kept = [], []
        for alias in stmt.names:
            name = _dotted(alias.name)
            local = alias.asname.name.value if alias.asname else None
            if name == "random":
                out.append(_parse_stmt(f"from quantum_rng import compat_random as {local or 'random'}"))
                self.changes.append(f"import random -> quantum compat_random")
            elif name == "numpy.random" and local:
                out.append(_parse_stmt(f"from quantum_rng import np_random as {local}"))
                self.changes.append(f"import numpy.random as {local} -> quantum np_random")
            else:
                kept.append(alias.with_changes(comma=cst.MaybeSentinel.DEFAULT))
        if not out:
            return None
        if kept:
            out.insert(0, cst.SimpleStatementLine([stmt.with_changes(names=kept)]))
        return out

    def _rewrite_import_from(self, stmt: cst.ImportFrom):
        if stmt.relative or stmt.module is None:
            return None
        mod = _dotted(stmt.module)
        names = stmt.names
        if mod == "random":
            self.changes.append("from random import ... -> quantum compat_random")
            return [cst.SimpleStatementLine([stmt.with_changes(module=cst.parse_expression("quantum_rng.compat_random"))])]
        if mod == "numpy.random":
            self.changes.append("from numpy.random import ... -> quantum np_compat")
            return [cst.SimpleStatementLine([stmt.with_changes(module=cst.parse_expression("quantum_rng.np_compat"))])]
        if mod == "numpy" and not isinstance(names, cst.ImportStar):
            rnd = [a for a in names if _dotted(a.name) == "random"]
            if not rnd:
                return None
            rest = [a.with_changes(comma=cst.MaybeSentinel.DEFAULT) for a in names if _dotted(a.name) != "random"]
            local = rnd[0].asname.name.value if rnd[0].asname else "random"
            out = [_parse_stmt(f"from quantum_rng import np_random as {local}")]
            if rest:
                out.insert(0, cst.SimpleStatementLine([stmt.with_changes(names=rest)]))
            self.changes.append("from numpy import random -> quantum np_random")
            return out
        return None

    # ---- np.random.<x> ---------------------------------------------------------
    _import_depth = 0

    def visit_Import(self, node):
        self._import_depth += 1

    def leave_Import(self, original, updated):
        self._import_depth -= 1
        return updated

    def visit_ImportFrom(self, node):
        self._import_depth += 1

    def leave_ImportFrom(self, original, updated):
        self._import_depth -= 1
        return updated

    def leave_Attribute(self, original, updated):
        if self._import_depth:
            return updated
        if (m.matches(updated, m.Attribute(attr=m.Name("random")))
                and isinstance(updated.value, (cst.Name, cst.Attribute))
                and _dotted(updated.value) in self.np):
            self.need_qnp_import = True
            self.changes.append(f"{_dotted(updated)} -> {QNP}")
            return cst.Name(QNP)
        return updated

    # ---- add import at top -------------------------------------------------------
    def leave_Module(self, original, updated):
        if not self.need_qnp_import:
            return updated
        body = list(updated.body)
        i = 0
        # keep module docstring and __future__ imports first
        while i < len(body) and isinstance(body[i], cst.SimpleStatementLine) and (
            m.matches(body[i].body[0], m.Expr(m.SimpleString() | m.ConcatenatedString()))
            or m.matches(body[i].body[0], m.ImportFrom(module=m.Name("__future__")))):
            i += 1
        body.insert(i, _parse_stmt(f"from quantum_rng import np_random as {QNP}"))
        return updated.with_changes(body=body)


def numpy_aliases(code: str) -> set[str]:
    v = _NumpyAliases()
    cst.parse_module(code).visit(v)
    return v.aliases


def sites_in_snippet(snippet: str, aliases: set[str]) -> list[str]:
    """RNG sites in a code fragment (e.g. one function), given the file's numpy aliases."""
    rw = RNGRewriter(aliases)
    cst.parse_module(snippet).visit(rw)
    return rw.changes


def changed_functions(original: str, new: str) -> list[str]:
    """Qualified names of functions/methods whose source differs between two versions."""
    import ast

    def collect(code):
        out = {}
        tree = ast.parse(code)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out[node.name] = ast.get_source_segment(code, node)
            elif isinstance(node, ast.ClassDef):
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        out[f"{node.name}.{sub.name}"] = ast.get_source_segment(code, sub)
        return out

    def top_level(code):
        defs = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        return [ast.dump(s) for s in ast.parse(code).body if not isinstance(s, defs)]

    a, b = collect(original), collect(new)
    names = [n for n in a if n in b and a[n] != b[n]]
    if top_level(original) != top_level(new):
        names.insert(0, "(module level: imports / top-level code)")
    return names


def ensure_qnp_import(code: str) -> str:
    """Add `from quantum_rng import np_random as _qnp_random` if the code uses it but lacks the import."""
    if QNP not in code or f"import np_random as {QNP}" in code:
        return code
    rw = RNGRewriter(set())
    rw.need_qnp_import = True
    return cst.parse_module(code).visit(rw).code


def rewrite_source(code: str) -> tuple[str, list[str]]:
    tree = cst.parse_module(code)
    aliases = _NumpyAliases()
    tree.visit(aliases)
    rw = RNGRewriter(aliases.aliases)
    new = tree.visit(rw)
    return new.code, rw.changes


def iter_python_files(root: Path):
    for p in root.rglob("*.py"):
        if not any(part in SKIP_DIRS for part in p.relative_to(root).parts):
            yield p


def scan(root: Path) -> list[FileReport]:
    """Dry run: which files would change and how."""
    reports = []
    for path in iter_python_files(root):
        try:
            _, changes = rewrite_source(path.read_text(encoding="utf-8"))
        except (cst.ParserSyntaxError, UnicodeDecodeError):
            continue
        if changes:
            reports.append(FileReport(path, changes))
    return reports


def apply(root: Path) -> list[FileReport]:
    reports = []
    for path in iter_python_files(root):
        try:
            code = path.read_text(encoding="utf-8")
            new, changes = rewrite_source(code)
        except (cst.ParserSyntaxError, UnicodeDecodeError) as e:
            print(f"  skip {path}: {type(e).__name__}")
            continue
        if changes:
            path.write_text(new, encoding="utf-8")
            reports.append(FileReport(path, changes))
    return reports

"""qrng-porter: find Monte Carlo repos and port them to quantum RNG.

    python -m qrng_porter search [--scan] [--limit N] [--allow-copyleft]
    python -m qrng_porter port <owner/repo> [--out DIR] [--license KEY]
    python -m qrng_porter port-local <path>     # rewrite a local checkout in place
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import requests

from . import compat, github_search, llm_agent, rewrite
from .attribution import write_attribution

# Where ported repos install the quantum_rng library from. Set QRNG_PKG_SPEC to
# your published repo, e.g. "quantum-rng @ git+https://github.com/<you>/quantum-rng"
QRNG_PKG_SPEC = os.environ.get("QRNG_PKG_SPEC", "quantum-rng @ git+https://github.com/YOUR_USERNAME/quantum-rng")
VENDOR_REQS = ["qiskit>=1.2", "qiskit-ibm-runtime>=0.30", "numpy"]


def _library_url(spec: str) -> str:
    url = spec.split("@", 1)[-1].strip().removeprefix("git+").removesuffix(".git")
    return url if url.startswith("http") else "https://pypi.org/project/quantum-rng/"


def _add_requirements(repo: Path, lines: list[str]) -> None:
    req = repo / "requirements.txt"
    existing = req.read_text(encoding="utf-8") if req.exists() else ""
    extra = [l for l in lines if re.split(r"[ @><=\[]", l, 1)[0] not in existing]
    if extra:
        req.write_text(existing.rstrip("\n") + ("\n" if existing else "") + "\n".join(extra) + "\n", encoding="utf-8")


def _install_shim(repo: Path, mode: str, spec: str) -> None:
    if mode == "vendor":
        import quantum_rng
        shutil.copytree(Path(quantum_rng.__file__).parent, repo / "quantum_rng", dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__"))
        _add_requirements(repo, VENDOR_REQS)
    else:
        if "YOUR_USERNAME" in spec:
            print("  WARNING: QRNG_PKG_SPEC still points at YOUR_USERNAME; set it to your published quantum-rng repo.")
        _add_requirements(repo, [spec])


def _git(*args, cwd=None):
    subprocess.run(["git", *args], cwd=cwd, check=True)


def _repo_meta(full_name: str) -> dict:
    r = requests.get(f"{github_search.API}/repos/{full_name}", headers=github_search._headers(), timeout=30)
    r.raise_for_status()
    return r.json()


def cmd_search(a):
    cands = github_search.search(limit=a.limit, min_stars=a.min_stars, allow_copyleft=a.allow_copyleft)
    rows = []
    for c in cands:
        sites = nfiles = -1
        if a.scan:
            with tempfile.TemporaryDirectory() as tmp:
                try:
                    subprocess.run(["git", "clone", "--depth", "1", "-q", c.clone_url, tmp],
                                   check=True, timeout=90, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
                except (subprocess.SubprocessError, OSError):
                    print(f"  (clone failed: {c.full_name})", file=sys.stderr)
                    continue
                reports = rewrite.scan(Path(tmp))
                sites, nfiles = sum(len(r.changes) for r in reports), len(reports)
            if sites == 0:
                continue  # no Python RNG usage: nothing to port
            print(f"  scanned {c.full_name}: {sites} sites", file=sys.stderr, flush=True)
        rows.append((c, sites, nfiles))
    if a.scan:
        rows.sort(key=lambda r: -r[1])
    for c, sites, nfiles in rows:
        flag = " [copyleft]" if c.copyleft else ""
        hits = f"  rng sites: {sites:4d} in {nfiles} files" if a.scan else ""
        print(f"{c.stars:6d}*  {c.full_name:45s} {c.license:13s}{flag}{hits}")
        if c.description:
            print(f"         {c.description[:100]}")


def _apply_with_agent(repo: Path, reports, model: str):
    client = llm_agent.OllamaClient(model)
    client.check()
    log = []
    for r in reports:
        rel = r.path.relative_to(repo).as_posix()
        original = r.path.read_text(encoding="utf-8")
        print(f"  [agent:{client.model}] rewriting {rel} ({len(r.changes)} sites)...", flush=True)
        res = llm_agent.rewrite_file(original, client, path=rel)
        r.path.write_text(res.code, encoding="utf-8")
        r.changes = res.changes
        log.append(f"- `{rel}`: {res.engine}, {res.attempts} model call(s)"
                   + ("".join(f"\n  - {n}" for n in res.notes) if res.notes else ""))
        print(f"      -> {res.engine}, model calls={res.attempts}")
    return reports, "\n".join(log)


def _functions_changed_md(repo: Path, originals: dict[Path, str]) -> str:
    """Exact list of changed functions, computed from the code (never model-written)."""
    lines = []
    for path, before in originals.items():
        after = path.read_text(encoding="utf-8")
        if after == before:
            continue
        rel = path.relative_to(repo).as_posix()
        try:
            names = rewrite.changed_functions(before, after)
        except SyntaxError:
            names = []
        lines.append(f"- `{rel}`: " + (", ".join(f"`{n}`" for n in names) if names else "(changed)"))
    return "\n".join(lines)


def _port_tree(repo: Path, full_name: str, html_url: str, license_key: str,
               engine: str = "ollama", model: str = llm_agent.DEFAULT_MODEL,
               shim: str = "dependency", spec: str = QRNG_PKG_SPEC) -> bool:
    reports = rewrite.scan(repo)
    if not reports:
        print("No Python random / numpy.random usage found; nothing to port.")
        return False
    print(f"Porting {sum(len(r.changes) for r in reports)} RNG sites in {len(reports)} files (engine: {engine})...")
    originals = {r.path: r.path.read_text(encoding="utf-8") for r in reports}
    agent_log = ""
    if engine == "ollama":
        reports, agent_log = _apply_with_agent(repo, reports, model)
    else:
        reports = rewrite.apply(repo)
    summary = _functions_changed_md(repo, originals)
    _install_shim(repo, shim, spec)
    checks = compat.check_tree(repo, [r.path for r in reports])
    compat_md = compat.format_reports(checks, repo)
    print("Compatibility check (static, project code not executed):")
    print("  " + compat_md.replace("\n", "\n  "))
    bad = [c for c in checks if not c.ok]
    if bad:
        print(f"  !! {len(bad)} file(s) need a manual fix before publishing")
    write_attribution(repo, full_name, html_url, license_key, reports, repo, summary=summary, agent_log=agent_log,
                      library_url=_library_url(spec), vendored=shim == "vendor", compat_md=compat_md)
    for r in reports:
        print(f"  {r.path.relative_to(repo)}: {len(r.changes)} change(s)")
    return True


def cmd_port(a):
    full_name = a.repo.removeprefix("https://github.com/").removesuffix(".git").strip("/")
    meta = _repo_meta(full_name)
    lic = ((meta.get("license") or {}).get("key") or "").lower()
    allowed = github_search.PERMISSIVE | github_search.COPYLEFT
    if lic not in allowed:
        sys.exit(f"{full_name} has license '{lic or 'none'}': not safe to redistribute a modified copy. Skipping.")
    out = Path(a.out or Path.cwd() / "ports" / full_name.replace("/", "__"))
    if out.exists():
        sys.exit(f"{out} already exists")
    _git("clone", meta["clone_url"], str(out))  # full history keeps original authorship visible
    _git("checkout", "-b", a.branch, cwd=out)
    if not _port_tree(out, full_name, meta["html_url"], lic, a.engine, a.model, a.shim, a.qrng_spec):
        return
    _git("add", "-A", cwd=out)
    has_identity = all(subprocess.run(["git", "config", key], cwd=out, capture_output=True).stdout.strip()
                       for key in ("user.name", "user.email"))
    if has_identity:
        _git("commit", "-q", "-m", f"Replace classical RNG with IBM Quantum (Qiskit) random source\n\n"
             f"Ported from {meta['html_url']} ({lic}). See NOTICE-QUANTUM.md.", cwd=out)
        status = "committed"
    else:
        status = ("staged but NOT committed: git has no user.name/user.email here. Set them "
                  "(git config --global user.name/user.email) and run `git commit`")
    print(f"""
Done. Ported repo: {out}  (branch '{a.branch}', {status})

Review the diff, then test before publishing:
  cd "{out}"
  git diff origin/HEAD
  $env:QRNG_SOURCE="aer"; python <entry script or pytest>

Publish as a fork so GitHub shows the link to the original:
  1. Open {meta['html_url']} and click "Fork" (or: gh repo fork {full_name} --remote=false)
  2. git remote add mine https://github.com/<your-username>/{meta['name']}.git
  3. git push mine {a.branch}
""")


def cmd_port_local(a):
    root = Path(a.path).resolve()
    _port_tree(root, a.name or root.name, a.url or "", a.license or "", a.engine, a.model, a.shim, a.qrng_spec)


def main(argv=None):
    p = argparse.ArgumentParser(prog="qrng-porter")
    sub = p.add_subparsers(required=True)

    s = sub.add_parser("search", help="find candidate Monte Carlo repositories")
    s.add_argument("--limit", type=int, default=20)
    s.add_argument("--min-stars", type=int, default=5)
    s.add_argument("--allow-copyleft", action="store_true")
    s.add_argument("--scan", action="store_true", help="shallow-clone each result and count RNG call sites")
    s.set_defaults(func=cmd_search)

    pt = sub.add_parser("port", help="clone a GitHub repo and port it")
    pt.add_argument("repo", help="owner/name or GitHub URL")
    pt.add_argument("--out")
    pt.add_argument("--branch", default="quantum-rng")
    pt.set_defaults(func=cmd_port)

    pl = sub.add_parser("port-local", help="port an existing local checkout in place")
    pl.add_argument("path")
    pl.add_argument("--name")
    pl.add_argument("--url")
    pl.add_argument("--license")
    pl.set_defaults(func=cmd_port_local)

    for sp in (pt, pl):
        sp.add_argument("--engine", choices=["ollama", "libcst"], default="ollama",
                        help="ollama = local LLM agent (verified, with libcst fallback); libcst = deterministic only")
        sp.add_argument("--model", default=llm_agent.DEFAULT_MODEL, help="Ollama model name")
        sp.add_argument("--shim", choices=["dependency", "vendor"], default="dependency",
                        help="dependency = add quantum-rng to requirements (default); vendor = copy the package in")
        sp.add_argument("--qrng-spec", default=QRNG_PKG_SPEC,
                        help="pip requirement for your quantum-rng library (env QRNG_PKG_SPEC)")

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()

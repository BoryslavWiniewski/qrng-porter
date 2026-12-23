"""Credit the original authors in every ported repository."""
from __future__ import annotations

from datetime import date
from pathlib import Path

NOTICE = """# Quantum RNG port: notice

This repository is a **modified fork** of
[{full_name}]({html_url}), originally created by its authors and
contributors (see the git history and the original LICENSE).

**Original work:** © the original authors, licensed under `{license}`.
The original LICENSE file is kept unchanged in this repository.

**Modifications ({today}):** the classical pseudo-random number generators
(Python `random` / NumPy `np.random`) were replaced with
[quantum-rng]({library_url}), a separate library that draws random bits
from qubit measurements on IBM Quantum hardware via Qiskit. {library_where}
Only the RNG lines listed below were changed in this project. All other code,
ideas and results belong to the original authors.

## Files changed
{changes}

## Notes on behaviour
- Results are **not reproducible**: seeds are ignored, because quantum
  measurement outcomes can't be replayed.
- Random bits are cached in `~/.quantum_rng/pool.bin` so a single IBM
  Quantum job can feed many runs. Set `QRNG_SOURCE=aer` to use the local
  simulator for testing (which is *not* truly quantum random).
- A quantum source does not make Monte Carlo estimates more accurate. A good
  PRNG already passes statistical tests; this port is about the entropy
  source, not about convergence.
"""

BANNER = """> **Quantum RNG fork.** This is a modified version of [{full_name}]({html_url})
> that uses IBM Quantum hardware (Qiskit, via [quantum-rng]({library_url})) for random number generation.
> All credit for the original project goes to its authors. See
> [NOTICE-QUANTUM.md](NOTICE-QUANTUM.md) for what changed.

"""


def write_attribution(repo: Path, full_name: str, html_url: str, license_key: str, reports, root: Path,
                      summary: str = "", agent_log: str = "", library_url: str = "", vendored: bool = False,
                      compat_md: str = "") -> None:
    library_where = ("A copy is included in `quantum_rng/`." if vendored
                     else "It is installed from `requirements.txt`; the quantum circuit code lives in that library, not in this repo.")
    lines = []
    for r in reports:
        rel = r.path.relative_to(root).as_posix()
        uniq = sorted(set(r.changes))
        lines.append(f"- `{rel}`: " + "; ".join(f"`{c}`" for c in uniq))
    (repo / "NOTICE-QUANTUM.md").write_text(
        NOTICE.format(full_name=full_name, html_url=html_url, license=license_key.upper() if license_key else "see LICENSE",
                      today=date.today().isoformat(), library_url=library_url or "https://pypi.org/project/quantum-rng/",
                      library_where=library_where, changes="\n".join(lines) or "- (none)")
        + (f"\n## Random functions used\n{compat_md}\n" if compat_md else "")
        + (f"\n## Functions changed\n{summary}\n" if summary else "")
        + (f"\n## Rewrite agent log\n{agent_log}\n" if agent_log else ""),
        encoding="utf-8")

    add_readme_banner(repo, BANNER.format(full_name=full_name, html_url=html_url,
                                          library_url=library_url or "https://pypi.org/project/quantum-rng/"))


def add_readme_banner(repo: Path, banner: str) -> None:
    """Prepend the banner to the existing README (any case: README.md, readme.md, Readme.rst).
    Never creates a second README next to an existing one, since on case-insensitive
    filesystems (Windows, macOS) that would overwrite the original."""
    readmes = sorted(p for p in repo.iterdir() if p.is_file() and p.name.lower().startswith("readme"))
    readmes.sort(key=lambda p: (not p.name.lower().endswith(".md"), p.name))  # prefer markdown
    if readmes:
        readme = readmes[0]
        text = readme.read_text(encoding="utf-8", errors="replace")
        if "Quantum RNG fork" not in text:
            readme.write_text(banner + text, encoding="utf-8")
    else:
        (repo / "README.md").write_text(banner, encoding="utf-8")

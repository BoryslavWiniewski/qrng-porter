"""Find candidate repositories on GitHub.

Uses the REST search API. Set GITHUB_TOKEN (a classic or fine-grained token
with public read access) for higher rate limits.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass

import requests

API = "https://api.github.com"

# Licenses that allow modification + redistribution. Repos without a license
# are "all rights reserved" and are always skipped.
PERMISSIVE = {"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "isc", "unlicense", "mpl-2.0", "0bsd"}
COPYLEFT = {"gpl-2.0", "gpl-3.0", "lgpl-2.1", "lgpl-3.0", "agpl-3.0"}  # OK, but your fork must stay under the same license

# Topic and description searches aimed at actual simulations, not ML projects
# that only mention "Monte Carlo tree search".
DEFAULT_QUERIES = [
    "topic:monte-carlo-simulation language:Python",
    "topic:monte-carlo language:Python",
    '"monte carlo simulation" in:name,description language:Python',
    '"monte carlo" option pricing in:name,description language:Python',
    '"ising model" monte carlo language:Python',
    '"random walk" simulation in:name,description language:Python',
    "topic:stochastic-simulation language:Python",
]

# Repos whose name/description/topics match these are not RNG-driven simulations.
EXCLUDE = re.compile(
    r"tree.?search|mcts|alpha.?(zero|go)|muzero|reinforcement|\brl\b|deep.?q|llm|gpt|chatbot|"
    r"papers|awesome|tutorial|course|leetcode|interview|coding.?problems|dropout|bayesian.?neural|"
    r"\bmcp\b|observability|ai.?(coding.?)?agents?|plugins?\b|fantasy",
    re.I)


@dataclass
class Candidate:
    full_name: str
    html_url: str
    clone_url: str
    stars: int
    license: str
    description: str
    default_branch: str

    @property
    def copyleft(self) -> bool:
        return self.license in COPYLEFT


def _headers() -> dict:
    h = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    if os.environ.get("GITHUB_TOKEN"):
        h["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"
    return h


def _get(url: str, params: dict) -> dict:
    while True:
        r = requests.get(url, params=params, headers=_headers(), timeout=30)
        if r.status_code == 403 and r.headers.get("X-RateLimit-Remaining") == "0":
            wait = max(1, int(r.headers.get("X-RateLimit-Reset", time.time() + 60)) - int(time.time()))
            print(f"rate limited; sleeping {wait}s")
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r.json()


def search(queries: list[str] | None = None, min_stars: int = 10, max_stars: int = 3000,
           limit: int = 30, allow_copyleft: bool = False) -> list[Candidate]:
    seen: dict[str, Candidate] = {}
    for q in queries or DEFAULT_QUERIES:
        data = _get(f"{API}/search/repositories",
                    {"q": f"{q} stars:{min_stars}..{max_stars} archived:false", "sort": "stars", "per_page": 50})
        for item in data.get("items", []):
            lic = ((item.get("license") or {}).get("key") or "").lower()
            if lic not in PERMISSIVE and not (allow_copyleft and lic in COPYLEFT):
                continue
            if item["fork"] or item["full_name"] in seen:
                continue
            text = " ".join([item["name"], item.get("description") or "", " ".join(item.get("topics") or [])])
            if EXCLUDE.search(text):
                continue
            seen[item["full_name"]] = Candidate(
                full_name=item["full_name"], html_url=item["html_url"], clone_url=item["clone_url"],
                stars=item["stargazers_count"], license=lic, description=item.get("description") or "",
                default_branch=item.get("default_branch", "main"))
    return sorted(seen.values(), key=lambda c: -c.stars)[:limit]

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("QRNG_SOURCE", "aer")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qrng_porter.rewrite import rewrite_source  # noqa: E402


def test_rewrites_imports_and_np_random():
    src = "import os, random\nimport numpy as np\nx = np.random.rand(3)\nfrom numpy.random import default_rng\n"
    out, changes = rewrite_source(src)
    assert "import os\n" in out
    assert "from quantum_rng import compat_random as random" in out
    assert "_qnp_random.rand(3)" in out
    assert "from quantum_rng.np_compat import default_rng" in out
    assert "from quantum_rng import np_random as _qnp_random" in out
    assert len(changes) == 3


def test_leaves_unrelated_code_alone():
    src = "import numpy as np\nrandom = 5\nprint(np.mean([1]))\n"
    out, changes = rewrite_source(src)
    assert out == src and not changes


def test_import_numpy_random_statement_untouched():
    src = "import numpy.random\nimport numpy\nnumpy.random.seed(1)\n"
    out, _ = rewrite_source(src)
    assert out.startswith("from quantum_rng import np_random as _qnp_random\nimport numpy.random\n")
    assert "_qnp_random.seed(1)" in out


class _FakeClient:
    """Stands in for Ollama: first reply is bad, second is correct."""
    model = "fake"

    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0

    def chat(self, messages):
        self.calls += 1
        return self.replies.pop(0)


def test_agent_retries_then_succeeds():
    from qrng_porter import llm_agent
    src = "import random\n\ndef roll():\n    return random.randint(1, 6)\n"
    bad = "```python\nimport random\n\ndef roll():\n    return random.randint(1, 6)\n```"
    good = "```python\nfrom quantum_rng import compat_random as random\n\ndef roll():\n    return random.randint(1, 6)\n```"
    client = _FakeClient([bad, good])
    res = llm_agent.rewrite_file(src, client)
    assert res.engine == "ollama:fake" and res.attempts == 2 and client.calls == 2
    assert "compat_random" in res.code


def test_agent_rejects_unrelated_edits_and_falls_back():
    from qrng_porter import llm_agent
    src = "import random\n" + "".join(f"x{i} = {i}\n" for i in range(10)) + "y = random.random()\n"
    vandal = "```python\nfrom quantum_rng import compat_random as random\ny = random.random()\n```"
    res = llm_agent.rewrite_file(src, _FakeClient([vandal] * 3))
    assert res.engine == "libcst-fallback"
    assert "x9 = 9" in res.code and "compat_random" in res.code


def test_agent_chunked_mode_for_large_files():
    from qrng_porter import llm_agent
    filler = "".join(f"def f{i}(x):\n    # filler function {i}\n    return x * {i} + {i}\n\n\n" for i in range(150))
    src = ("import numpy as np\n\n\nclass Sim:\n    def run(self, n):\n        # draw samples\n"
           "        z = np.random.normal(0, 1, n)\n        return z.mean()\n\n\n" + filler)
    assert len(src) > llm_agent.WHOLE_FILE_LIMIT
    good = ("```python\ndef run(self, n):\n    # draw samples\n"
            "    z = _qnp_random.normal(0, 1, n)\n    return z.mean()\n```")
    client = _FakeClient([good])
    res = llm_agent.rewrite_file(src, client)
    assert client.calls == 1                                   # only the one function was sent
    assert "        z = _qnp_random.normal(0, 1, n)\n" in res.code  # re-indented into the class
    assert "from quantum_rng import np_random as _qnp_random" in res.code
    assert "def f149(x):" in res.code and "np.random" not in res.code
    assert res.engine.startswith("ollama:fake (1 functions)")


def test_banner_keeps_lowercase_readme(tmp_path):
    from qrng_porter.attribution import add_readme_banner
    original = "# Decay sim\n\n" + "important docs\n" * 200
    (tmp_path / "readme.md").write_text(original)
    add_readme_banner(tmp_path, "> banner\n\n")
    files = [p.name for p in tmp_path.iterdir()]
    assert files == ["readme.md"]                                  # no second README created
    assert (tmp_path / "readme.md").read_text() == "> banner\n\n" + original


def test_compat_check_classifies(tmp_path):
    from qrng_porter import compat
    f = tmp_path / "m.py"
    f.write_text(
        "from quantum_rng import np_random as _qnp_random\n"
        "from quantum_rng import compat_random as random\n"
        "rng = _qnp_random.default_rng(3)\n"
        "a = _qnp_random.rand(2)\n"          # native
        "b = rng.binomial(10, 0.5)\n"        # hybrid (Generator fallback)
        "c = _qnp_random.get_state()\n"      # missing
        "d = random.gauss(0, 1)\n")          # stdlib native
    r = compat.check_file(f)
    assert "np.random.rand" in r.native and "random.gauss" in r.native
    assert "Generator.binomial" in r.hybrid
    assert "np.random.get_state" in r.missing and not r.ok


def test_search_excludes_tree_search():
    from qrng_porter.github_search import EXCLUDE
    assert EXCLUDE.search("MuZero implementation") and EXCLUDE.search("Monte Carlo Tree Search for Go")
    assert not EXCLUDE.search("Monte Carlo simulation of radioactive decay")


SPEC = "quantum-rng @ git+https://github.com/tester/quantum-rng"


def _port(tmp_path, *extra):
    proj = tmp_path / "sample_mc"
    shutil.copytree(ROOT / "examples" / "sample_mc", proj)
    subprocess.run([sys.executable, "-m", "qrng_porter", "port-local", str(proj),
                    "--name", "someone/sample", "--url", "https://github.com/someone/sample", "--license", "mit",
                    "--engine", "libcst", "--qrng-spec", SPEC, *extra], cwd=ROOT, check=True)
    return proj


def test_vendor_mode_copies_package(tmp_path, monkeypatch):
    monkeypatch.setenv("QRNG_POOL", str(tmp_path / "pool.bin"))
    proj = _port(tmp_path, "--shim", "vendor")
    assert (proj / "quantum_rng" / "source.py").exists()
    assert "A copy is included" in (proj / "NOTICE-QUANTUM.md").read_text()


def test_end_to_end_port(tmp_path, monkeypatch):
    monkeypatch.setenv("QRNG_POOL", str(tmp_path / "pool.bin"))
    proj = _port(tmp_path)
    assert not (proj / "quantum_rng").exists()                       # not copied in
    assert SPEC in (proj / "requirements.txt").read_text()            # depended on instead
    notice = (proj / "NOTICE-QUANTUM.md").read_text()
    assert "someone/sample" in notice and "https://github.com/tester/quantum-rng" in notice
    assert "MIT" in notice
    assert "github.com/tester/quantum-rng" in (proj / "README.md").read_text()
    # runs against the installed library
    run = subprocess.run([sys.executable, "pi_estimate.py"], cwd=proj, capture_output=True, text=True,
                         env={**os.environ, "QRNG_SOURCE": "aer", "PYTHONWARNINGS": "ignore"})
    assert run.returncode == 0, run.stderr
    for line in run.stdout.splitlines():
        assert abs(float(line.split(":")[1]) - 3.14159) < 0.25

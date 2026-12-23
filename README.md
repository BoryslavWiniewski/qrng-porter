# qrng-porter

Finds open-source Python projects that use classical pseudo-random number
generation (Monte Carlo simulations, random walks, stochastic models) and
ports them to a **quantum random source**: Hadamard circuits measured on IBM
Quantum hardware through Qiskit. It credits the original authors automatically.

## Pipeline

1. **Search** (`qrng_porter/github_search.py`): GitHub repository search for
   Monte Carlo and stochastic projects. Keeps only repos whose license allows
   modification and redistribution (MIT, BSD, Apache, ISC, MPL, plus GPL-family
   with `--allow-copyleft`). Unlicensed repos are always skipped.
2. **Scan** (`qrng_porter/rewrite.py`): a libcst pass that finds `random` /
   `numpy.random` usage. `search --scan` ranks repos by RNG call sites.
3. **Rewrite agent** (`qrng_porter/llm_agent.py`): a **local Ollama model**
   (default `qwen2.5-coder`; no cloud LLM) rewrites each file. The scanner
   tells it exactly which RNG sites exist, and every reply is verified: it must
   parse, leave no classical RNG behind, and must not edit unrelated lines.
   Failures go back to the model to retry (up to 3 attempts). If it never
   passes, the deterministic libcst rewrite is used, so a bad model output can
   never land. Files over ~6 KB go function by function, so the model only
   sees the functions that contain random calls; imports are handled
   deterministically. Use `--engine libcst` to skip the LLM entirely.
4. **Compatibility check** (`qrng_porter/compat.py`): static, so the ported
   project's code is never executed. Every changed file must compile, and every
   random function it calls must exist in quantum-rng. Each one is labelled
   *quantum* (native), *quantum-seeded PCG64* (fallback), *seed ignored*, or
   *unsupported* (needs a manual fix). The result goes into the NOTICE.
5. **Depend + credit**: adds your separately published
   [quantum-rng](../quantum-rng/README.md) library to `requirements.txt`
   (`--shim vendor` copies it in instead). It writes `NOTICE-QUANTUM.md` and a
   README banner linking the original project and your library, and leaves
   the original LICENSE untouched. When IBM changes its API, you fix the
   library once and every port picks up the fix on its next install.
6. **Commit on a branch** (`quantum-rng`) on top of the full original history.
   If git has no `user.name`/`user.email`, the changes are staged but left
   uncommitted. Pushing to your fork is left to you.

## The quantum library

The circuit code, IBM connection and random-number functions live in the
separate **quantum-rng** project (`../quantum-rng`), published as its own
repository. Point the porter at it with:

```powershell
$env:QRNG_PKG_SPEC = "quantum-rng @ git+https://github.com/<you>/quantum-rng"
```

## Setup

```powershell
pip install -r requirements.txt
$env:GITHUB_TOKEN = "<github token>"          # higher search rate limits
$env:QISKIT_IBM_TOKEN = "<IBM Quantum API key>" # from quantum.cloud.ibm.com
$env:OLLAMA_HOST = "http://localhost:11434"     # optional; where Ollama listens
$env:QRNG_LLM_MODEL = "qwen2.5-coder"            # optional default model
```

## Usage

```powershell
ollama serve                                      # local model server (if not already running)
python -m qrng_porter search --scan --limit 15
python -m qrng_porter port owner/repo --model qwen2.5-coder
python -m qrng_porter port-local path/to/checkout --model coder14b-8k
$env:QRNG_SOURCE = "aer"; python -m pytest tests   # local simulator, no IBM time used
```

## Things to know before publishing

- **Credit and licensing:** publish as a GitHub fork, so GitHub shows "forked
  from", and keep the NOTICE file. Describe it as "a quantum-RNG port of X",
  not as your own original work. GPL projects must stay GPL.
- **Accuracy:** quantum randomness does not make Monte Carlo converge faster
  or more accurately than a good PRNG. The new part is the entropy source. A
  benchmark (runtime, statistical tests, result agreement) would make the
  project much more interesting.
- **Reproducibility:** seeds are ignored. Projects whose tests depend on
  seeded output will need those tests adjusted.
- **IBM quota:** the free Open plan has limited monthly QPU time. Large
  simulations can drain the pool quickly. Increase `shots`/`num_qubits` in
  `IBMQuantumSource`, or pre-fill the pool with one large job.
- **Python only** for now. C/C++/Julia/R projects aren't rewritten.

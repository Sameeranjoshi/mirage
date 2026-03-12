# Mirage: Build, Run, and Test Guide

This document describes how to build, run, and test the **Mirage Persistent Kernel (MPK)** project from source on the CHPC (or similar HPC) environment. The project is located under `amd-air/mirage/` and is cloned from [mirage-project/mirage](https://github.com/mirage-project/mirage) (branch `mpk`).

---

## 1. Prerequisites

- **CMake** ≥ 3.24  
- **Cython** ≥ 0.28  
- **CUDA** 11.0+ (for GPU backend; match your PyTorch CUDA build)  
- **Python** 3.10+ (3.11 recommended)  
- **Rust** (for `abstract_subexpr` and `formal_verifier`; `setup.py` can install via rustup if missing)  
- **cuDNN** 8.0+ (optional; set `USE_CUDNN` in `config.cmake` if needed)

### On CHPC (University of Utah)

Load a CUDA module and a supported Python before **running** (import/demos/tests). Use **CUDA 12.8.1** if your PyTorch is 2.8.x (PyPI default), so the loader finds `libnvJitLink`:

```bash
module load cuda/12.8.1    # required for PyTorch 2.8’s bundled CUDA libs (e.g. libnvJitLink)
module load python/3.11.3  # or python/3.12.12
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
```

For **building** only, `cuda/12.4.0` (or 12.8.1) is fine; for **running** `import mirage` and demos, the CUDA module must match the CUDA version PyTorch was built with (12.8 for PyTorch 2.8).

---

## 2. Project Layout

The Mirage tree under `mirage/` includes:

- **`python/`** — Python package `mirage` (API, Cython extensions)
- **`src/`** — C++/CUDA runtime and compiler sources
- **`include/`** — C++ headers
- **`deps/`** — Git submodules: CUTLASS, Z3, nlohmann/json
- **`demo/`** — Demo scripts (e.g. Qwen3 megakernel)
- **`tests/`** — CI tests, Python tests, runtime tests

---

## 3. Build from Source

All steps below assume you are in the **Mirage project root** (e.g. `.../amd-air/mirage`).

### 3.1 Submodules

If the repo was not cloned with `--recursive`, initialize and update submodules:

```bash
cd /path/to/amd-air/mirage
git submodule update --init --recursive
```

### 3.2 Python package (recommended)

This builds the C++/CUDA runtime, Rust libraries, and the Python package in one step:

```bash
cd /path/to/amd-air/mirage
module load cuda/12.4.0 python/3.11.3   # adjust as needed
export MIRAGE_HOME=$(pwd)

python3 -m pip install -e . -v
```

- Editable install: `mirage` is imported from the repo (no need to reinstall after code changes that don’t touch C++/Cython).
- First run can take a long time (Rust crates, CMake, CUDA compilation).
- If you use a virtualenv or conda env, activate it before `pip install`.

### 3.3 Optional: Standalone C++ library

To build only the C++/CMake part (e.g. for embedding without Python):

1. Build Z3 (in-tree):

   ```bash
   cd $MIRAGE_ROOT/deps/z3
   mkdir build && cd build
   cmake ..
   make -j
   ```

2. Set Z3 and build Mirage:

   ```bash
   export Z3_DIR=$MIRAGE_ROOT/deps/z3/build
   cd $MIRAGE_ROOT
   mkdir build && cd build
   cmake ..
   make -j
   make install   # optional; use -DCMAKE_INSTALL_PREFIX=... if needed
   ```

See `INSTALL.md` for more detail.

---

## 4. Verify Installation

After `pip install -e .`:

```bash
cd $MIRAGE_HOME
# Option A: source the helper script (sets CUDA 12.8.1 + LD_LIBRARY_PATH)
source env_mirage.sh
# Option B: set env manually
module load cuda/12.8.1 python/3.11.3
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}

python3 -c 'import mirage; print("Mirage OK, version:", getattr(mirage, "__version__", "?"))'
```

If you see `Mirage OK, version: ...`, the package is installed.  
**Note:** Use **cuda/12.8.1** (and the `LD_LIBRARY_PATH` line) so PyTorch 2.8 finds `libnvJitLink`. On login nodes without a GPU, import may still fail; run demos/tests on a **GPU node** with the same modules.

---

## 5. Running Demos

Demos expect a GPU and the same environment used to build (e.g. `cuda/12.4.0`, `python/3.11.3`). Run on a GPU node (e.g. via `srun` or an interactive GPU job).

### 5.1 Qwen3 demo (baseline and MPK)

From the repo root:

```bash
cd $MIRAGE_HOME
# Baseline (native Triton / FlashInfer)
python3 demo/qwen3/demo.py

# MPK megakernel
python3 demo/qwen3/demo.py --use-mirage

# With profiling (task timeline)
python3 demo/qwen3/demo.py --use-mirage --profiling
```

Other options (see `demo/qwen3/demo.py --help`): `--max-num-batched-tokens`, `--max-num-batched-requests`, `--spec-decode`, `--save-tokens`, etc.

### 5.2 Modal (cloud GPU)

To run the Qwen3 demo on Modal without local GPU:

```bash
pip install modal
modal setup
modal run demo/qwen3/demo_modal.py
```

---

## 6. Running Tests

### 6.1 Quick import check

```bash
python3 -c 'import mirage; print("OK")'
```

### 6.2 Python tensor-program tests (pytest)

Requires a working `import mirage` (and usually a GPU for full runtime behavior):

```bash
cd $MIRAGE_HOME
pytest tests/python/test_tensor_program.py -v
```

### 6.3 CI tests (Qwen2.5)

From repo root, with `MIRAGE_HOME` set and GPU available:

```bash
# Before/after style: baseline then optimized, compare latency and responses
bash tests/ci-tests/run_python_tests.sh before-installation
bash tests/ci-tests/run_python_tests.sh after-installation
```

### 6.4 Qwen3 CI (Torch baseline + MPK, then compare outputs)

```bash
cd $MIRAGE_HOME
python3 demo/qwen3/demo.py --save-tokens
python3 demo/qwen3/demo.py --use-mirage --save-tokens
pytest -q tests/ci-tests/test_inference_output.py
```

Or use the helper script:

```bash
bash tests/ci-tests/run_ci_tests_qwen3.sh
```

### 6.5 Runtime Python tests

Various runtime tests live under `tests/runtime_python/` (e.g. Hopper, Blackwell, attention, decoding). They are GPU- and architecture-dependent. Run from repo root, e.g.:

```bash
# Example: one runtime test (paths and names may vary)
python3 tests/runtime_python/test_argmax.py
```

Explore `tests/runtime_python/` and run the ones relevant to your GPU (Hopper, Blackwell, etc.).

---

## 7. Configuration

- **`config.cmake`** (repo root):  
  - `USE_CUDA ON/OFF` — use CUDA backend.  
  - `USE_NKI OFF` — non-CUDA backend.  
  - `USE_CUDNN`, `USE_FORMAL_VERIFIER`, `BUILD_CPP_EXAMPLES` — optional features.

- **Environment**
  - **`MIRAGE_HOME`**: Set to the Mirage repo root when running demos and tests (e.g. `export MIRAGE_HOME=$(pwd)` in the repo).
  - **`CUDA_HOME`**: Optional; build will try to infer from `nvcc` if not set.

---

## 8. Troubleshooting

| Issue | Suggestion |
|--------|------------|
| `import mirage` fails with `undefined symbol: __nvJitLinkCreate_12_8` or `libnvJitLink.so.12` | Your PyTorch (e.g. 2.8) was built for CUDA 12.8. Load **cuda/12.8.1** and set **`export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH`** so the system’s `libnvJitLink` is used. Then run `python3 -c 'import mirage'` again. |
| Other CUDA / lib errors when importing | Run on a GPU node with the same CUDA module; ensure PyTorch is built for that CUDA version (e.g. reinstall with `--index-url https://download.pytorch.org/whl/cu124` for CUDA 12.4). |
| Submodule / CMake errors | Run `git submodule update --init --recursive` and ensure CMake ≥ 3.24. |
| Rust build failures | Install Rust (e.g. `curl https://sh.rustup.rs -sSf \| sh`) or use a environment where `cargo` is available. Load `module load python/3.11.3` before building (PyO3 needs 3.7+). Or run `bash scripts/build_rust_libs.sh`. |
| `libabstract_subexpr.so` / `libformal_verifier.so` not found | Run `bash scripts/build_rust_libs.sh` (requires `cargo` and Python 3.11+). |
| `libz3.so.4.16` not found | Upgrade z3-solver: `pip install z3-solver==4.16.0.0`. The C++ build links against the z3 version present at install time. |
| Long build time | First build compiles Rust crates, Z3 (if used by CMake path), and all CUDA code; use `-j` for parallel make. |

---

## 9. References

- **Upstream**: [https://github.com/mirage-project/mirage](https://github.com/mirage-project/mirage) (branch `mpk`)
- **Docs**: [mirage-project.readthedocs.io](https://mirage-project.readthedocs.io/)
- **Install details**: `INSTALL.md` in this repo
- **Citation**: See `README.md` for OSDI’25 and MPK Arxiv references

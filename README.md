# amd-air

This workspace contains the **Mirage** project (Mirage Persistent Kernel / MPK) for compiling LLMs into a single megakernel.

## Location and build

- **Mirage source**: `mirage/` (clone of [mirage-project/mirage](https://github.com/mirage-project/mirage), branch `mpk`).
- **Build, run, and test**: See **[mirage/BUILD_AND_RUN.md](mirage/BUILD_AND_RUN.md)** for:
  - Prerequisites and environment (e.g. CHPC modules)
  - Build steps (`pip install -e .` from `mirage/`)
  - How to run demos (e.g. Qwen3) and tests

## Quick start (after build)

```bash
cd mirage
export MIRAGE_HOME=$(pwd)
module load cuda/12.4.0 python/3.11.3   # adjust to your cluster
python3 demo/qwen3/demo.py --use-mirage
```

Run on a **GPU node** for execution; the build itself only needs CUDA toolchain (e.g. on a login node).

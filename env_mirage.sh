# Source this before running Python/demos when using PyTorch 2.8 and CHPC modules.
# Fixes: ImportError ... undefined symbol: __nvJitLinkCreate_12_8 (libnvJitLink.so.12)
# Fixes: ImportError libz3.so.4.16: cannot open shared object file (z3-solver package lib path)
#
# Usage: source env_mirage.sh   (from this directory or set MIRAGE_HOME first)

export MIRAGE_HOME="${MIRAGE_HOME:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
module load cuda/12.8.1 python/3.11.3 2>/dev/null || true
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"

# Ensure the z3-solver package's lib (libz3.so.4.16) is on the loader path so "import z3" works.
Z3_LIB=$(python3 -c '
import importlib.util, os
spec = importlib.util.find_spec("z3")
if spec and spec.origin:
    lib_dir = os.path.join(os.path.dirname(spec.origin), "lib")
    if os.path.isdir(lib_dir):
        print(lib_dir)
' 2>/dev/null)
if [ -n "$Z3_LIB" ]; then
  export LD_LIBRARY_PATH="${Z3_LIB}:${LD_LIBRARY_PATH:-}"
fi

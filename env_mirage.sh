# Source this before running Python/demos when using PyTorch 2.8 and CHPC modules.
# Fixes: ImportError ... undefined symbol: __nvJitLinkCreate_12_8 (libnvJitLink.so.12)
#
# Usage: source env_mirage.sh   (from this directory or set MIRAGE_HOME first)

export MIRAGE_HOME="${MIRAGE_HOME:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
module load cuda/12.8.1 python/3.11.3 2>/dev/null || true
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"

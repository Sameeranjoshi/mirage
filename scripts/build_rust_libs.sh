#!/usr/bin/env bash
# Build the Rust libraries (abstract_subexpr, formal_verifier) required by mirage.
# Run this if "import mirage" fails with "libabstract_subexpr.so: No such file".
# Requires: cargo, Python 3.11+ (for PyO3 in Rust deps)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Load Python 3.11+ so PyO3 finds a compatible interpreter (avoids "Python 3.6" error)
module load python/3.11.3 2>/dev/null || true

echo "Building abstract_subexpr..."
(cd src/search/abstract_expr/abstract_subexpr && \
 cargo build --release --target-dir ../../../../../build/abstract_subexpr)

echo "Building formal_verifier..."
(cd src/search/verification/formal_verifier_equiv && \
 cargo build --release --target-dir ../../../../build/formal_verifier)

echo "Done. .so files:"
ls -la build/abstract_subexpr/release/libabstract_subexpr.so
ls -la build/formal_verifier/release/libformal_verifier.so

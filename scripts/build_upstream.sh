#!/usr/bin/env bash
# ==============================================================================
# Unmodified Quantum ESPRESSO 7.6 with its own GPU support
#
# The reference the benchmarks time next to Quantum-VYVANSE and the batched
# engine. Clones the qe-7.6 release and configures it like build_vyvanse.sh
# configures Quantum-VYVANSE, with no patch applied.
#
# Usage:
#   ./scripts/build_upstream.sh [--prefix /opt/qe-upstream] [--cuda-cc 90] [--jobs 16]
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$REPO_ROOT/scripts/qe_env.sh"

PREFIX="/opt/qe-upstream"
CUDA_CC="90"
# nproc counts the host's cores, and a container's memory limit does not grow with them
JOBS="$(( $(nproc 2>/dev/null || echo 8) < 16 ? $(nproc 2>/dev/null || echo 8) : 16 ))"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prefix)  PREFIX="$2"; shift 2 ;;
    --cuda-cc) CUDA_CC="$2"; shift 2 ;;
    --jobs|-j) JOBS="$2"; shift 2 ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

mkdir -p "$(dirname "$PREFIX")"
[[ -d "$PREFIX/.git" ]] || git clone --depth 1 --branch qe-7.6 https://gitlab.com/QEF/q-e.git "$PREFIX"
cd "$PREFIX"

FC=nvfortran F90=nvfortran CC=nvc CXX=nvc++ MPIF90=mpif90 \
./configure \
  --with-cuda="$CUDADIR" \
  --with-cuda-runtime="$(basename "$CUDADIR")" \
  --with-cuda-cc="$CUDA_CC" \
  --enable-openmp
OMP_NUM_THREADS=1 make -j"$JOBS" pw

echo "Built $PREFIX/bin/pw.x from $(git rev-parse --short HEAD)"

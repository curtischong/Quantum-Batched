#!/usr/bin/env bash
# ==============================================================================
# CPU pw.x that only sets structures up for the batched engine
#
# The batched engine starts many of these at once, each on its own core, so that
# setting up a batch of small structures does not wait on one pw.x. It never
# touches the GPU: it reads a deck, builds the starting state and writes it.
#
# Clones dm_qe@459623780 and applies the parts of
# patches/dm_qe_plus_wave6_unified.patch that the export daemon needs.
#
# Usage:
#   ./scripts/build_export_cpu.sh [--prefix /opt/qe-export-cpu] [--jobs 16]
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$REPO_ROOT/scripts/qe_env.sh"

PREFIX="/opt/qe-export-cpu"
# nproc counts the host's cores, and a container's memory limit does not grow with them
JOBS="$(( $(nproc 2>/dev/null || echo 8) < 16 ? $(nproc 2>/dev/null || echo 8) : 16 ))"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prefix)  PREFIX="$2"; shift 2 ;;
    --jobs|-j) JOBS="$2"; shift 2 ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

echo "=== [1/4] Fetching dm_qe@459623780 into $PREFIX ==="
mkdir -p "$(dirname "$PREFIX")"
if [[ ! -d "$PREFIX/.git" ]]; then
  git clone https://github.com/discovered-materials/dm_qe.git "$PREFIX"
  git -C "$PREFIX" checkout 459623780
fi
cd "$PREFIX"

echo "=== [2/4] Applying the export daemon ==="
if ! grep -q "qe_batch_export.o" PW/src/Makefile; then
  git apply \
    --include=PW/src/pwscf.f90 \
    --include=PW/src/symme.f90 \
    --include=PW/src/wfcinit.f90 \
    --include=Modules/funct.f90 \
    --include=Modules/read_pseudo.f90 \
    --include=Modules/random_numbers.f90 \
    --include=XClib/dft_setting_routines.f90 \
    --include=upflib/rhoat_mod.f90 \
    "$REPO_ROOT/patches/dm_qe_plus_wave6_unified.patch"
  sed -i -e 's/^PWLIBS += \\$/&\n  qe_batch_export.o \\/' -e '$a pwscf.o : qe_batch_export.o' PW/src/Makefile
fi
cp "$REPO_ROOT/patches/qe_batch_export.f90" PW/src/

echo "=== [3/4] Configuring a serial build with nvfortran ==="
FC=nvfortran F90=nvfortran F77=nvfortran CC=nvc CXX=nvc++ ./configure --disable-parallel --enable-openmp

python3 - "$PREFIX" "$NVHPC" <<'PYEOF'
import pathlib, re, sys

root = pathlib.Path(sys.argv[1])
nv_lib = f"{sys.argv[2]}/compilers/lib"
mi = root / "make.inc"
txt = mi.read_text()
txt = re.sub(r"^BLAS_LIBS\s*=.*$", f"BLAS_LIBS      = -L{nv_lib} -lblas", txt, count=1, flags=re.M)
txt = re.sub(r"^LAPACK_LIBS\s*=.*$", f"LAPACK_LIBS    = -L{nv_lib} -llapack -lblas", txt, count=1, flags=re.M)
mi.write_text(txt)

# Strip any unexpanded @...@ placeholders in make.depend files (seen in some QE trees)
for dep in root.rglob("make.depend"):
    dtxt = dep.read_text()
    if "@" in dtxt:
        dep.write_text(re.sub(r"@[^@\s]+@", "", dtxt))
PYEOF

echo "=== [4/4] Compiling pw.x ==="
make -j"$JOBS" pw

ls -lh "$PREFIX/bin/pw.x"

#!/usr/bin/env bash
# Download the PseudoDojo v0.4 scalar-relativistic PBE "standard" table (72 elements) and the
# 3+ f-in-core table for Ce-Yb into pseudos/pseudodojo_nc_sr_pbe_standard_04/.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$REPO_ROOT/pseudos/pseudodojo_nc_sr_pbe_standard_04"
URL="http://www.pseudo-dojo.org/pseudos"

# The standard table goes last: its Lu replaces the f-in-core one
for table in nc-sr-04-3plus_pbe_standard_upf nc-sr-04_pbe_standard_upf; do
    echo "[fetch_pseudodojo] $URL/$table.tgz -> $OUT"
    curl -fsSL "$URL/$table.tgz" | tar -xzf - -C "$OUT"
done
echo "[fetch_pseudodojo] $(ls "$OUT"/*.upf | wc -l) pseudopotentials in $OUT"

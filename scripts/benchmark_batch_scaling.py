#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""How batching scales: 1 to 64 different systems, Quantum Batched against Quantum-VYVANSE.

Every system in a family is a different crystal: its own strained cell (so its own plane waves, k-points
and FFT box) and, for silicon, its own atomic positions. A batch of N is the family's first N systems.

  warmup     load the GPU, untimed, before anything is measured
  baseline   Quantum-VYVANSE pw.x, each of the 64 systems in its own process (one pass)
  batched    one cold `run_systems` call per batch size, engine creation to results (one pass)
  report     speedup at each batch size, with and without the baseline's process startup

Results accumulate in results/vyvanse_batch_scaling.json, or the file given by --store.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from dataclasses import asdict
from pathlib import Path

from benchmark_22_systems import BIN_DIRS, Q_PSEUDO, REPO_ROOT, V_PSEUDO, run_one_process
from benchmark_batches import Workload, time_batched

from vyvanse_sim.tensor_batcher import TensorBatchedDFT
from vyvanse_sim.types import DFTSystem

STORE = REPO_ROOT / "results" / "vyvanse_batch_scaling.json"
WORK = REPO_ROOT / "work" / "bench_batch_scaling"
SIZES = (1, 4, 8, 16, 32, 64)
STRAIN = 0.04

A_SI = 10.26
FCC = [[-A_SI / 2, 0, A_SI / 2], [0, A_SI / 2, A_SI / 2], [-A_SI / 2, A_SI / 2, 0]]
A_FE = 5.42
BCC = [[A_FE / 2, A_FE / 2, A_FE / 2], [-A_FE / 2, A_FE / 2, A_FE / 2], [-A_FE / 2, -A_FE / 2, A_FE / 2]]
A_CO = 4.7375
HCP = [[A_CO, 0, 0], [-A_CO / 2, A_CO * 3**0.5 / 2, 0], [0, 0, A_CO * 1.622]]
SI_SITES = [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]
CO_SITES = [[1 / 3, 2 / 3, 0.25], [2 / 3, 1 / 3, 0.75]]

Matrix = list[list[float]]


def strains(n: int, seed: int) -> list[Matrix]:
    """The unstrained cell, then volumetric, tetragonal and general strains in turn."""
    rng = random.Random(seed)
    out: list[Matrix] = [[[0.0] * 3 for _ in range(3)]]
    while len(out) < n:
        e: Matrix = [[0.0] * 3 for _ in range(3)]
        if len(out) % 3 == 1:
            v = rng.uniform(-STRAIN, STRAIN)
            e = [[v * (p == q) for q in range(3)] for p in range(3)]
        elif len(out) % 3 == 2:
            e[2][2] = rng.uniform(-STRAIN, STRAIN)
        else:
            for p in range(3):
                for q in range(p, 3):
                    e[p][q] = e[q][p] = rng.uniform(-STRAIN, STRAIN)
        out.append(e)
    return out


def deck(pseudo_dir: Path, system: str, electrons: str, species: str, base: Matrix, strain: Matrix, sites: Matrix, kpoints: str) -> str:
    cell = [[sum(v[j] * ((i == j) + strain[j][i]) for j in range(3)) for i in range(3)] for v in base]
    symbol = species.split()[0]
    return (
        f"&CONTROL\n  calculation = 'scf', prefix = 'x', outdir = './out', pseudo_dir = '{pseudo_dir}', disk_io = 'none',\n/\n"
        f"&SYSTEM\n  ibrav = 0, nat = {len(sites)}, ntyp = 1, {system}\n/\n&ELECTRONS\n  {electrons}\n/\n"
        f"ATOMIC_SPECIES\n  {species}\nCELL_PARAMETERS bohr\n"
        + "\n".join("  " + " ".join(f"{x:.10f}" for x in v) for v in cell)
        + "\nATOMIC_POSITIONS crystal\n"
        + "\n".join(f"  {symbol} " + " ".join(f"{x:.10f}" for x in site) for site in sites)
        + f"\nK_POINTS automatic\n  {kpoints}\n"
    )


def build_families(n: int = max(SIZES)) -> list[tuple[str, str, list[DFTSystem]]]:
    """(key, label, systems) per family."""
    rng = random.Random(5)
    cells = strains(n, seed=11)
    moved = [[SI_SITES[0], [x + rng.uniform(-0.01, 0.01) for x in SI_SITES[1]]] for _ in cells]
    families = [
        (
            "si_nc_pbe", "Silicon, norm-conserving PBE", Q_PSEUDO,
            [deck(Q_PSEUDO, "ecutwfc = 40.0, ecutrho = 160.0,", "conv_thr = 1.0d-10, mixing_beta = 0.7,", "Si 28.0855 Si_r.upf", FCC, e, s, "4 4 4 0 0 0") for e, s in zip(cells, moved)],
        ),
        (
            "si_uspp_pbesol", "Silicon, ultrasoft PBEsol", Q_PSEUDO,
            [deck(Q_PSEUDO, "ecutwfc = 30.0, ecutrho = 240.0, occupations = 'fixed',", "conv_thr = 1.0d-10, mixing_beta = 0.7,", "Si 28.0855 Si.pbesol-n-rrkjus_psl.1.0.0.UPF", FCC, e, SI_SITES, "4 4 4 0 0 0") for e in cells],
        ),
        (
            "fe_lsda", "bcc iron, spin-polarized PBE", V_PSEUDO,
            [deck(V_PSEUDO, "ecutwfc = 60.0, ecutrho = 240.0, nspin = 2, starting_magnetization(1) = 0.4,\n  occupations = 'smearing', smearing = 'mv', degauss = 0.02,", "conv_thr = 1.0d-9, mixing_beta = 0.3,", "Fe 55.845 Fe.upf", BCC, e, [[0.0, 0.0, 0.0]], "6 6 6 0 0 0") for e in cells],
        ),
        (
            "co_soc", "hcp cobalt with spin-orbit", V_PSEUDO,
            [deck(V_PSEUDO, "ecutwfc = 50.0, ecutrho = 200.0, noncolin = .true., lspinorb = .true., starting_magnetization(1) = 0.25,\n  occupations = 'smearing', smearing = 'mv', degauss = 0.02, nosym = .true., noinv = .true.,", "conv_thr = 1.0d-9, mixing_beta = 0.3,", "Co 58.933 Co.upf", HCP, e, CO_SITES, "4 4 3 0 0 0") for e in cells],
        ),
    ]
    return [
        (key, label, [DFTSystem(name=f"{key}_{i:02d}", input_text=text, pseudo_dir=pseudo_dir) for i, text in enumerate(decks)])
        for key, label, pseudo_dir, decks in families
    ]


def warmup(seconds: float) -> None:
    systems = build_families()[0][2]
    t0 = time.perf_counter()
    with TensorBatchedDFT(0) as eng:
        while time.perf_counter() - t0 < seconds:
            eng.run_systems(systems)
    print(f"warmup: {time.perf_counter() - t0:.0f}s of batched silicon on GPU 0", flush=True)


def report(store: dict[str, object]) -> None:
    rows: list[dict[str, object]] = []
    for key, label, systems in build_families():
        passes = [p[key] for p in store["baseline"] if key in p]
        wall = [statistics.median(p[s.name]["wall_s"] for p in passes) for s in systems]
        internal = [statistics.median(p[s.name]["qe_wall_s"] for p in passes) for s in systems]
        for n in SIZES:
            calls = sorted(store["batched"][key][str(n)], key=lambda c: c["wall_s"])
            call = calls[len(calls) // 2]
            row = {
                "family": key, "label": label, "n_systems": n,
                "baseline_wall_s": round(sum(wall[:n]), 3), "baseline_internal_clock_s": round(sum(internal[:n]), 3),
                "batched_wall_s": call["wall_s"], "batched_wall_s_all_runs": [c["wall_s"] for c in calls],
                "batch_width": call["batch_width"], "batched_converged": call["n_converged"],
                "baseline_converged": sum(1 for s in systems[:n] if passes[0][s.name]["converged"]),
                "speedup": round(sum(wall[:n]) / call["wall_s"], 2),
                "speedup_without_baseline_startup": round(sum(internal[:n]) / call["wall_s"], 2),
                "max_abs_dE_ry": max(abs(e - passes[0][s.name]["energy_ry"]) for e, s in zip(call["energies_ry"], systems)),
            }
            rows.append(row)
            print(
                f"{label:<30s} N={n:<3d} one at a time {row['baseline_wall_s']:7.2f}s  batched {call['wall_s']:6.2f}s  {row['speedup']:5.2f}x "
                f"({row['speedup_without_baseline_startup']:.2f}x without startup)  B={call['batch_width']:<3d} ok {call['n_converged']}/{n}  "
                f"max|dE|={row['max_abs_dE_ry']:.1e} Ry"
            )
    store["scaling"] = rows
    store["n_baseline_passes"] = len(store["baseline"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("warmup", "baseline", "batched", "report"))
    ap.add_argument("--only", default="", help="comma-separated family keys")
    ap.add_argument("--seconds", type=float, default=90.0, help="warmup length")
    ap.add_argument("--store", type=Path, default=STORE, help="results file")
    args = ap.parse_args()

    only = set(filter(None, args.only.split(",")))
    families = [f for f in build_families() if not only or f[0] in only]
    store: dict[str, object] = json.loads(args.store.read_text()) if args.store.is_file() else {}

    def save() -> None:
        args.store.write_text(json.dumps(store, indent=2) + "\n")

    if args.mode == "warmup":
        warmup(args.seconds)
    elif args.mode == "report":
        report(store)
    elif args.mode == "baseline":
        this_pass: dict[str, dict[str, object]] = {}
        store.setdefault("baseline", []).append(this_pass)
        for key, label, systems in families:
            jobs = [run_one_process(s, BIN_DIRS["vyvanse"], WORK / key, 900.0) for s in systems]
            this_pass[key] = {j.name: asdict(j) for j in jobs}
            save()
            print(f"baseline: {label:<30s} {sum(j.wall_s for j in jobs):7.1f}s  converged {sum(j.converged for j in jobs)}/{len(jobs)}", flush=True)
    else:
        for key, label, systems in families:
            for n in SIZES:
                batch = systems[:n]
                call = time_batched(Workload(key, label, batch, lambda eng: eng.run_systems(batch)), WORK / "batched_cache")
                store.setdefault("batched", {}).setdefault(key, {}).setdefault(str(n), []).append(asdict(call))
                print(f"batched:  {label:<30s} N={n:<3d} {call.wall_s:7.2f}s  B={call.batch_width} converged {call.n_converged}/{n}", flush=True)
    save()


if __name__ == "__main__":
    main()

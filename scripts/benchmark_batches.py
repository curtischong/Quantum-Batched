#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Batching against Quantum-VYVANSE itself: five workloads, each many variants of one material.

  baseline   Quantum-VYVANSE pw.x / ph.x, every variant in its own process (none sampled or extrapolated)
  batched    one engine call per workload, timed cold from engine creation to results (template export included)
  report     speedups, with and without the baseline's process startup, and parity of every variant

Results accumulate in results/vyvanse_batches.json.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from benchmark_22_systems import BIN_DIRS, REPO_ROOT, geomean, run_one_process
from benchmark_tensor_batcher import (
    CO_SOC_TEXT, QE_PSEUDO, SI_HSE_SOC_TEXT, SI_NC_TEXT, SI_USPP_NOSYM_TEXT, SI_USPP_TEXT, VYV_PSEUDO,
    make_co_angles, make_si_disps,
)

from vyvanse_sim.tensor_batcher import TensorBatchedDFT
from vyvanse_sim.types import BatchSummary, DFTSystem

STORE = REPO_ROOT / "results" / "vyvanse_batches.json"
WORK = REPO_ROOT / "work" / "bench_batches"
Q_POINTS = [
    (0.0, 0.0, 0.0), (0.125, 0.0, 0.0), (0.25, 0.0, 0.0), (0.375, 0.0, 0.0),
    (0.5, 0.0, 0.0), (0.25, 0.25, 0.0), (0.5, 0.5, 0.0), (0.3, 0.2, 0.1),
]
PH_GROUND = "si_us_ground"


@dataclass
class Workload:
    key: str
    label: str
    variants: list[DFTSystem]
    run: Callable[[TensorBatchedDFT], BatchSummary]


@dataclass
class BatchedTiming:
    """One cold batched call for a whole workload."""

    wall_s: float
    engine_wall_s: float
    setup_s: float
    batch_width: int
    n_converged: int
    energies_ry: list[float | None]
    freqs_cm1: list[list[float] | None]
    eps_inf: list[float | None]


def _displaced(key: str, label: str, text: str, pseudo_dir: Path, disps: list[list[list[float]]], width: int) -> Workload:
    template = DFTSystem(name=key, input_text=text, pseudo_dir=pseudo_dir)
    variants = [
        DFTSystem(
            name=f"{key}_{i:03d}", pseudo_dir=pseudo_dir,
            input_text=text.replace("Si 0.25 0.25 0.25", f"Si {d[1][0]:.10f} {d[1][1]:.10f} {d[1][2]:.10f}"),
        )
        for i, d in enumerate(disps)
    ]
    return Workload(key, label, variants, lambda eng: eng.run_perturbed(template, tau_batch_alat=disps, batch_width=width))


def _angles(angles: list[tuple[float, float]], width: int) -> Workload:
    template = DFTSystem(name="co_soc", input_text=CO_SOC_TEXT, pseudo_dir=VYV_PSEUDO)
    variants = [
        DFTSystem(
            name=f"co_soc_{i:03d}", pseudo_dir=VYV_PSEUDO,
            input_text=CO_SOC_TEXT.replace("angle1(1) = 0.0, angle2(1) = 0.0", f"angle1(1) = {a[0]}, angle2(1) = {a[1]}"),
        )
        for i, a in enumerate(angles)
    ]
    return Workload(
        "co_soc_angles", f"hcp cobalt with spin-orbit: {len(angles)} magnetization angles", variants,
        lambda eng: eng.run_perturbed(template, angles_batch_deg=angles, batch_width=width),
    )


def _phonons(q_points: list[tuple[float, float, float]]) -> Workload:
    """The ground state runs once; only the q-point at Gamma also computes the dielectric constant."""
    epsil = [q == (0.0, 0.0, 0.0) for q in q_points]
    ground = DFTSystem(name=PH_GROUND, input_text=SI_USPP_TEXT, pseudo_dir=QE_PSEUDO)
    variants = [DFTSystem(name=PH_GROUND, pseudo_dir=QE_PSEUDO, input_text=SI_USPP_TEXT.replace("disk_io = 'none'", "disk_io = 'low'"))] + [
        DFTSystem(
            name=f"si_ph_q{i}", program="ph", depends_on=PH_GROUND, copy_outdir_from=PH_GROUND,
            input_text=(
                f"q{i}\n&INPUTPH\n  prefix = 'si_us'\n  outdir = './out'\n  fildyn = 'dyn'\n  tr2_ph = 1.0d-14\n"
                f"  epsil = {'.true.' if ep else '.false.'}\n/\n{q[0]:.8f} {q[1]:.8f} {q[2]:.8f}\n"
            ),
        )
        for i, (q, ep) in enumerate(zip(q_points, epsil))
    ]
    return Workload(
        "si_phonons", f"Silicon phonons: {len(q_points)} q-points", variants,
        lambda eng: eng.run_phonon_batch(ground, q_points, epsil_flags=epsil, tr2_ph=1e-14),
    )


def build_workloads() -> list[Workload]:
    return [
        _displaced("si_nc_pbe", "Silicon, norm-conserving PBE: 64 displaced cells", SI_NC_TEXT, QE_PSEUDO, make_si_disps(64), 32),
        _displaced("si_uspp_pbesol", "Silicon, ultrasoft PBEsol: 32 displaced cells", SI_USPP_NOSYM_TEXT, QE_PSEUDO, make_si_disps(32, seed=7), 16),
        _angles(make_co_angles(24), 12),
        _displaced("si_hse_soc", "Silicon, HSE06 with spin-orbit: 8 displaced cells", SI_HSE_SOC_TEXT, QE_PSEUDO, make_si_disps(8, seed=99, amp=0.015), 4),
        _phonons(Q_POINTS),
    ]


def time_batched(workload: Workload, cache_dir: Path) -> BatchedTiming:
    shutil.rmtree(cache_dir, ignore_errors=True)
    t0 = time.perf_counter()
    with TensorBatchedDFT(0, cache_dir=cache_dir) as eng:
        summary = workload.run(eng)
        wall_s = time.perf_counter() - t0
    return BatchedTiming(
        wall_s=round(wall_s, 4), engine_wall_s=round(summary.total_wall_s, 4), setup_s=round(summary.worker_boot_s, 4),
        batch_width=summary.max_concurrent_active, n_converged=summary.n_succeeded,
        energies_ry=[r.free_energy_ry for r in summary.results],
        freqs_cm1=[r.freqs_cm1 for r in summary.results], eps_inf=[r.eps_inf for r in summary.results],
    )


def report(store: dict[str, object], workloads: list[Workload]) -> None:
    rows: list[dict[str, object]] = []
    for w in workloads:
        jobs = [store["baseline"][w.key][v.name] for v in w.variants]
        calls = sorted(store["batched"][w.key], key=lambda c: c["wall_s"])
        call = calls[len(calls) // 2]
        solved = [j for j in jobs if j["name"] != PH_GROUND]
        baseline, internal = sum(j["wall_s"] for j in jobs), sum(j["qe_wall_s"] for j in jobs)
        row: dict[str, object] = {
            "key": w.key, "label": w.label, "n_variants": len(solved),
            "baseline_wall_s": round(baseline, 3), "baseline_internal_clock_s": round(internal, 3),
            "batched_wall_s": call["wall_s"], "batched_wall_s_all_runs": [c["wall_s"] for c in calls],
            "batch_width": call["batch_width"],
            "speedup": round(baseline / call["wall_s"], 2),
            "speedup_without_baseline_startup": round(internal / call["wall_s"], 2),
            "baseline_converged": sum(1 for j in solved if j["converged"]), "batched_converged": call["n_converged"],
        }
        if solved[0]["program"] == "pw":
            row["max_abs_dE_ry"] = max(abs(e - j["energy_ry"]) for e, j in zip(call["energies_ry"], solved))
        else:
            row["max_abs_dfreq_cm1"] = max(
                abs(x - y) for f, j in zip(call["freqs_cm1"], solved) for x, y in zip(sorted(f), sorted(j["freqs_cm1"]))
            )
            row["abs_deps_inf"] = abs(call["eps_inf"][0] - solved[0]["eps_inf"])
        rows.append(row)
        parity = f"max|dE|={row['max_abs_dE_ry']:.1e} Ry" if "max_abs_dE_ry" in row else f"max|dfreq|={row['max_abs_dfreq_cm1']:.3f} cm-1"
        print(
            f"{w.label:<52s} one at a time {baseline:7.1f}s  batched {call['wall_s']:6.2f}s  {row['speedup']:6.1f}x "
            f"({row['speedup_without_baseline_startup']:.1f}x without startup)  B={call['batch_width']}  "
            f"ok {row['batched_converged']}/{len(solved)}  {parity}"
        )
    summary = {
        "geomean_speedup": round(geomean([r["speedup"] for r in rows]), 2),
        "geomean_speedup_without_baseline_startup": round(geomean([r["speedup_without_baseline_startup"] for r in rows]), 2),
        "sum_baseline_wall_s": round(sum(r["baseline_wall_s"] for r in rows), 1),
        "sum_batched_wall_s": round(sum(r["batched_wall_s"] for r in rows), 1),
    }
    store["workloads"], store["summary"] = rows, summary
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("baseline", "batched", "report"))
    ap.add_argument("--only", default="", help="comma-separated workload keys")
    args = ap.parse_args()

    only = set(filter(None, args.only.split(",")))
    workloads = [w for w in build_workloads() if not only or w.key in only]
    store: dict[str, object] = json.loads(STORE.read_text()) if STORE.is_file() else {}

    def save() -> None:
        STORE.write_text(json.dumps(store, indent=2) + "\n")

    if args.mode == "report":
        report(store, workloads)
    for w in workloads:
        if args.mode == "baseline":
            section = store.setdefault("baseline", {}).setdefault(w.key, {})
            t0 = time.perf_counter()
            for v in w.variants:
                section[v.name] = asdict(run_one_process(v, BIN_DIRS["vyvanse"], WORK / w.key, 900.0))
                save()
            ok = sum(1 for v in w.variants if section[v.name]["converged"])
            print(f"baseline: {w.label:<52s} {time.perf_counter() - t0:7.1f}s  converged {ok}/{len(w.variants)}", flush=True)
        elif args.mode == "batched":
            call = time_batched(w, WORK / "batched_cache")
            store.setdefault("batched", {}).setdefault(w.key, []).append(asdict(call))
            print(
                f"batched:  {w.label:<52s} {call.wall_s:7.2f}s (engine {call.engine_wall_s:.2f}s, export {call.setup_s:.2f}s) "
                f"B={call.batch_width} converged {call.n_converged}/{len(call.energies_ry)}", flush=True,
            )
    save()


if __name__ == "__main__":
    main()

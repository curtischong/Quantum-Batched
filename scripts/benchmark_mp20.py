#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pymatgen"]
# ///
"""How batching scales on random Materials Project structures: Quantum Batched against Quantum-VYVANSE.

The systems are a seeded random sample of MP-20 (45,229 Materials Project structures with up to 20
atoms), drawn from the 42,985 whose elements the PseudoDojo table covers (the rest hold an
actinide). A batch of N is the first N structures of the sample. Every structure gets the same deck
rules: PBE, PseudoDojo norm-conserving pseudopotentials at the table's "normal" cutoff, cold smearing,
a Gamma-centred k-mesh of fixed spacing, no spin polarization.

  decks      write the sample's pw.x inputs and print what was drawn
  warmup     load the GPU, untimed, before anything is measured
  baseline   Quantum-VYVANSE pw.x, each structure in its own process (one pass);
             `--program upstream` times unmodified Quantum ESPRESSO 7.6 on the GPU the same way
  batched    one cold `run_systems` call per batch size, engine creation to results (one pass)
  by-size    one cold `run_systems` call per group of structures of similar size (one pass)
  same-grid  pw.x again, untimed, on the FFT grid each structure had in its batch
  report     speedup at each batch size, with and without the baseline's process startup

Structures share a batch only when padding them to a common size adds almost no work, so most of a
random sample runs one structure per batch, and the engine solves several batches on the GPU at
once (`--lanes`, 1 solves them one after another). A shared batch uses one FFT grid, finer than pw.x
picks for some members, which moves their energy by up to about 1e-4 Ry; `same-grid` reruns pw.x on
that grid to show the rest agrees.

Results accumulate in results/vyvanse_mp20_scaling.json. Scratch files go to a local temporary folder.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import shutil
import statistics
import tempfile
import time
import warnings
from dataclasses import asdict, dataclass, replace
from pathlib import Path

warnings.filterwarnings("ignore", module="pymatgen")

from benchmark_22_systems import BIN_DIRS, REPO_ROOT, run_one_process
from pymatgen.core import Element, Structure

from vyvanse_sim.tensor_batcher import MAX_BAND_GROWTH, MAX_FFT_GROWTH, MAX_LANES, MAX_PADDED_WORK, TensorBatchedDFT, VYV1Header
from vyvanse_sim.types import DFTResult, DFTSystem

MP20 = REPO_ROOT / "evals" / "mp20"
MP20_URL = "https://raw.githubusercontent.com/txie-93/cdvae/main/data/mp_20"
PSEUDO = REPO_ROOT / "pseudos" / "pseudodojo_nc_sr_pbe_standard_04"
STORE = REPO_ROOT / "results" / "vyvanse_mp20_scaling.json"
SCRATCH = Path(tempfile.gettempdir()) / "vyvanse_bench_mp20"
SIZES = (1, 2, 4, 8, 16, 32, 64)
# Atoms per cell, first and last of each group that `by-size` times on its own
ATOM_GROUPS = ((1, 4), (5, 8), (9, 12), (13, 16), (17, 20))
SEED = 20
K_SPACING = 0.25  # 1/angstrom, 2 pi included: the density of the Materials Project relaxation set
DEGAUSS_RY = 0.01
CONV_THR_PER_ATOM = 2.0e-10


@dataclass(frozen=True)
class Entry:
    material_id: str
    formula: str
    elements: tuple[str, ...]
    cif: str


@dataclass
class BatchedCall:
    """One cold `run_systems` call; the per-structure lists follow the sample order."""

    wall_s: float
    export_s: float
    bucket_sizes: list[int]
    n_converged: int
    converged: list[bool]
    scf_iters: list[int | None]
    energies_ry: list[float | None]
    own_box: list[list[int]]
    batch_box: list[list[int]]


def load_pool() -> list[Entry]:
    """MP-20 in file order (train, val, test), keeping the structures the pseudopotential table covers."""
    covered = set(json.loads((PSEUDO / "cutoffs.json").read_text())["normal_ecut"])
    csv.field_size_limit(1 << 30)
    pool: list[Entry] = []
    for split in ("train", "val", "test"):
        path = MP20 / f"{split}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing: download {MP20_URL}/{split}.csv into {MP20}")
        with path.open() as f:
            for row in csv.DictReader(f):
                elements = tuple(re.findall(r"[A-Z][a-z]?", row["pretty_formula"]))
                if covered.issuperset(elements):
                    pool.append(Entry(row["material_id"], row["pretty_formula"], elements, row["cif"]))
    return pool


def deck(entry: Entry) -> str:
    cutoffs = json.loads((PSEUDO / "cutoffs.json").read_text())["normal_ecut"]
    structure = Structure.from_str(entry.cif, fmt="cif")
    species = list(dict.fromkeys(site.specie.symbol for site in structure))
    ecutwfc = 2.0 * max(cutoffs[s] for s in species)
    mesh = [max(1, math.ceil(b / K_SPACING)) for b in structure.lattice.reciprocal_lattice.abc]
    return (
        f"&CONTROL\n  calculation = 'scf', prefix = 'x', outdir = './out', pseudo_dir = '{PSEUDO}', disk_io = 'none',\n/\n"
        f"&SYSTEM\n  ibrav = 0, nat = {len(structure)}, ntyp = {len(species)}, ecutwfc = {ecutwfc:.1f}, ecutrho = {4 * ecutwfc:.1f},\n"
        f"  occupations = 'smearing', smearing = 'cold', degauss = {DEGAUSS_RY},\n/\n"
        f"&ELECTRONS\n  conv_thr = {CONV_THR_PER_ATOM * len(structure):.3e}, mixing_beta = 0.4, electron_maxstep = 80,\n/\n"
        "ATOMIC_SPECIES\n"
        + "".join(f"  {s} {float(Element(s).atomic_mass):.4f} {s}.upf\n" for s in species)
        + "CELL_PARAMETERS angstrom\n"
        + "".join("  " + " ".join(f"{x:.10f}" for x in v) + "\n" for v in structure.lattice.matrix)
        + "ATOMIC_POSITIONS crystal\n"
        + "".join(f"  {site.specie.symbol} " + " ".join(f"{x:.10f}" for x in site.frac_coords) + "\n" for site in structure)
        + "K_POINTS automatic\n  " + " ".join(map(str, mesh)) + " 0 0 0\n"
    )


def n_atoms(entry: Entry) -> int:
    """Atoms in the cell, from the formula line of its CIF."""
    formula = re.search(r"_chemical_formula_sum\s+(.*)", entry.cif).group(1)
    return sum(int(count) for count in re.findall(r"[A-Z][a-z]?(\d+)", formula))


def build_sample(n: int = max(SIZES), seed: int = SEED, atoms: int | None = None) -> list[DFTSystem]:
    pool = [entry for entry in load_pool() if atoms is None or n_atoms(entry) == atoms]
    picks = random.Random(seed).sample(range(len(pool)), n)
    return [
        DFTSystem(
            name=f"{i:02d}_{pool[p].material_id}_{re.sub(r'[^A-Za-z0-9]', '', pool[p].formula)}",
            input_text=deck(pool[p]), pseudo_dir=PSEUDO,
        )
        for i, p in enumerate(picks)
    ]


def in_group(s: DFTSystem, group: tuple[int, int]) -> bool:
    return group[0] <= int(re.search(r"nat = (\d+)", s.input_text).group(1)) <= group[1]


def write_decks(systems: list[DFTSystem], seed: int, atoms: int | None) -> None:
    out = REPO_ROOT / "work" / "bench_mp20" / (f"decks_seed{seed}" + ("" if atoms is None else f"_{atoms}atoms"))
    out.mkdir(parents=True, exist_ok=True)
    for s in systems:
        (out / f"{s.name}.in").write_text(s.input_text)
        nat, ntyp, ecut = (re.search(rf"{key} = ([\d.]+)", s.input_text).group(1) for key in ("nat", "ntyp", "ecutwfc"))
        print(f"{s.name:<32s} nat={nat:<3s} ntyp={ntyp} ecutwfc={ecut:<6s} k={s.input_text.splitlines()[-1].strip()}")
    print(f"{len(systems)} decks in {out}")


def time_batched(systems: list[DFTSystem], lanes: int) -> BatchedCall:
    """One cold call: a new engine, an empty state cache on local disk, every export included."""
    cache = SCRATCH / "batched_cache"
    shutil.rmtree(cache, ignore_errors=True)
    box: dict[str, list[int]] = {}
    sizes: list[int] = []
    t0 = time.perf_counter()
    with TensorBatchedDFT(0, cache_dir=cache, max_lanes=lanes) as eng:
        run_files = eng._run_vyv_files_raw

        def recorded(paths: list[Path], header: VYV1Header, names: list[str], **kw: object) -> tuple[list[DFTResult], int]:
            sizes.append(len(names))
            box.update({name: list(header.fft_box[:3]) for name in names})
            return run_files(paths, header, names, **kw)

        eng._run_vyv_files_raw = recorded
        summary = eng.run_systems(systems)
        wall_s = time.perf_counter() - t0
        own = [list(eng._get_exporter().export_system(s)[1].fft_box[:3]) for s in systems]
    shutil.rmtree(cache, ignore_errors=True)
    results = {r.name: r for r in summary.results}
    return BatchedCall(
        wall_s=round(wall_s, 3), export_s=round(summary.worker_boot_s, 3), bucket_sizes=sorted(sizes, reverse=True),
        n_converged=summary.n_succeeded,
        converged=[results[s.name].converged for s in systems],
        scf_iters=[results[s.name].scf_iters for s in systems],
        energies_ry=[results[s.name].free_energy_ry for s in systems],
        own_box=own, batch_box=[box[s.name] for s in systems],
    )


def warmup(seconds: float, systems: list[DFTSystem]) -> None:
    t0 = time.perf_counter()
    with TensorBatchedDFT(0) as eng:
        while time.perf_counter() - t0 < seconds:
            eng.run_systems(systems[:1])
    print(f"warmup: {time.perf_counter() - t0:.0f}s of batched runs on GPU 0", flush=True)


def median_call(store: dict[str, object], n: int) -> dict[str, object]:
    calls = sorted(store["batched"][str(n)], key=lambda c: c["wall_s"])
    return calls[len(calls) // 2]


def same_grid(store: dict[str, object], systems: list[DFTSystem], timeout_s: float, save: object) -> None:
    """pw.x on the batch's FFT grid for every structure that left its own grid, at every batch size."""
    done = store.setdefault("same_grid", {})
    for n in SIZES:
        if str(n) not in store.get("batched", {}):
            continue
        call = median_call(store, n)
        for s, own, box in zip(systems, call["own_box"], call["batch_box"]):
            key = f"{s.name}@{'x'.join(map(str, box))}"
            if own == box or key in done:
                continue
            grid = f"nr1 = {box[0]}, nr2 = {box[1]}, nr3 = {box[2]},\n  occupations"
            job = run_one_process(replace(s, input_text=s.input_text.replace("occupations", grid, 1)), BIN_DIRS["vyvanse"], SCRATCH / "same_grid", timeout_s)
            done[key] = {"energy_ry": job.energy_ry, "converged": job.converged}
            save()
            print(f"same-grid: {key:<48s} E={job.energy_ry}", flush=True)


def report(store: dict[str, object], systems: list[DFTSystem]) -> None:
    passes = store["baseline"]
    first = passes[0]
    wall = [statistics.median(p[s.name]["wall_s"] for p in passes) for s in systems]
    internal = [statistics.median(p[s.name]["qe_wall_s"] for p in passes) for s in systems]
    regridded = store.get("same_grid", {})
    plain = store.get("baseline_upstream", [])
    plain_wall = [statistics.median(p[s.name]["wall_s"] for p in plain) for s in systems] if plain else []
    rows: list[dict[str, object]] = []
    for n in (n for n in SIZES if str(n) in store["batched"]):
        call = median_call(store, n)
        both = [
            (s.name, e, call["own_box"][i], call["batch_box"][i])
            for i, (s, e) in enumerate(zip(systems[:n], call["energies_ry"]))
            if call["converged"][i] and first[s.name]["converged"]
        ]
        own_grid = [abs(e - first[name]["energy_ry"]) for name, e, _, _ in both]
        batch_grid = [
            abs(e - (first[name] if own == box else regridded[f"{name}@{'x'.join(map(str, box))}"])["energy_ry"])
            for name, e, own, box in both
            if own == box or f"{name}@{'x'.join(map(str, box))}" in regridded
        ]
        row = {
            "n_systems": n,
            "baseline_wall_s": round(sum(wall[:n]), 3), "baseline_internal_clock_s": round(sum(internal[:n]), 3),
            "batched_wall_s": call["wall_s"], "batched_wall_s_all_runs": [c["wall_s"] for c in store["batched"][str(n)]],
            "batched_wall_s_one_lane": [c["wall_s"] for c in store.get("batched_lanes1", {}).get(str(n), [])],
            "batched_export_s": call["export_s"], "bucket_sizes": call["bucket_sizes"],
            "batched_converged": call["n_converged"],
            "baseline_converged": sum(1 for s in systems[:n] if first[s.name]["converged"]),
            "speedup": round(sum(wall[:n]) / call["wall_s"], 2),
            "speedup_without_baseline_startup": round(sum(internal[:n]) / call["wall_s"], 2),
            "max_abs_dE_ry": max(own_grid), "median_abs_dE_ry": statistics.median(own_grid),
            "n_on_a_shared_grid": sum(1 for _, _, own, box in both if own != box),
            "n_checked_on_batch_grid": len(batch_grid),
            "max_abs_dE_ry_on_batch_grid": max(batch_grid, default=None),
        }
        if plain:
            row |= {
                "upstream_wall_s": round(sum(plain_wall[:n]), 3), "upstream_converged": sum(1 for s in systems[:n] if plain[0][s.name]["converged"]),
                "speedup_over_upstream": round(sum(plain_wall[:n]) / call["wall_s"], 2),
                "max_abs_dE_ry_baseline_to_upstream": max(abs(first[s.name]["energy_ry"] - plain[0][s.name]["energy_ry"]) for s in systems[:n] if first[s.name]["converged"] and plain[0][s.name]["converged"]),
            }
        rows.append(row)
        on_grid = row["max_abs_dE_ry_on_batch_grid"]
        one_lane = row["batched_wall_s_one_lane"]
        print(
            f"N={n:<3d} one at a time {row['baseline_wall_s']:8.2f}s  batched {call['wall_s']:8.2f}s  {row['speedup']:5.2f}x "
            + (f"(one lane {max(one_lane):.2f}s) " if one_lane else "")
            + f"({row['speedup_without_baseline_startup']:.2f}x without startup)  batches {len(call['bucket_sizes'])}  "
            f"ok {call['n_converged']}/{n} (one at a time {row['baseline_converged']}/{n})  max|dE|={row['max_abs_dE_ry']:.1e} Ry"
            + ("" if on_grid is None else f", {on_grid:.1e} Ry on the batch's grid ({len(batch_grid)}/{len(both)} checked)")
            + (f"  |  QE 7.6 {row['upstream_wall_s']:8.2f}s  {row['speedup_over_upstream']:5.2f}x  ok {row['upstream_converged']}/{n}  max|dE| to it {row['max_abs_dE_ry_baseline_to_upstream']:.1e} Ry" if plain else "")
        )
    store["scaling"] = rows
    by_size: list[dict[str, object]] = []
    for label, calls in store.get("by_size", {}).items():
        lo, hi = map(int, label.split("-"))
        base = sum(w for s, w in zip(systems, wall) if in_group(s, (lo, hi)))
        plain_base = sum(w for s, w in zip(systems, plain_wall) if in_group(s, (lo, hi)))
        call = sorted(calls, key=lambda c: c["wall_s"])[len(calls) // 2]
        n = len(call["converged"])
        by_size.append({
            "atoms": label, "n_systems": n, "baseline_wall_s": round(base, 3), "batched_wall_s": call["wall_s"],
            "batched_wall_s_all_runs": [c["wall_s"] for c in calls], "batched_converged": call["n_converged"], "speedup": round(base / call["wall_s"], 2),
        } | ({"upstream_wall_s": round(plain_base, 3), "speedup_over_upstream": round(plain_base / call["wall_s"], 2)} if plain else {}))
        print(f"atoms {label:<6s} n={n:<3d} one at a time {base / n:6.2f}s each  batched {call['wall_s'] / n:6.2f}s each  {base / call['wall_s']:5.2f}x  ok {call['n_converged']}/{n}" + (f"  |  QE 7.6 {plain_base / n:6.2f}s each  {plain_base / call['wall_s']:5.2f}x" if plain else ""))
    store["scaling_by_size"] = by_size
    store["n_baseline_passes"] = len(passes)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("decks", "warmup", "baseline", "batched", "by-size", "same-grid", "report"))
    ap.add_argument("--program", choices=tuple(BIN_DIRS), default="vyvanse", help="the pw.x that baseline mode times")
    ap.add_argument("--seed", type=int, default=SEED, help="sample seed; other seeds keep their own results file")
    ap.add_argument("--atoms", type=int, help="draw only structures with this many atoms, into their own results file")
    ap.add_argument("--sizes", default=",".join(map(str, SIZES)), help="batch sizes to run in batched mode")
    ap.add_argument("--lanes", type=int, default=MAX_LANES, help="batches solved on the GPU at once in batched mode")
    ap.add_argument("--seconds", type=float, default=90.0, help="warmup length")
    ap.add_argument("--timeout", type=float, default=3600.0, help="pw.x time limit per structure")
    args = ap.parse_args()

    systems = build_sample(seed=args.seed, atoms=args.atoms)
    variant = ("" if args.seed == SEED else f"_seed{args.seed}") + ("" if args.atoms is None else f"_{args.atoms}atoms")
    path = STORE.with_name(f"{STORE.stem}{variant}.json")
    store: dict[str, object] = json.loads(path.read_text()) if path.is_file() else {}
    store["rules"] = {
        "sample": f"random.Random({args.seed}).sample over the MP-20 structures the pseudopotential table covers" + ("" if args.atoms is None else f", {args.atoms} atoms only"),
        "pseudopotentials": PSEUDO.name, "k_spacing_per_angstrom": K_SPACING, "smearing": "cold", "degauss_ry": DEGAUSS_RY,
        "conv_thr_per_atom_ry": CONV_THR_PER_ATOM, "max_fft_growth": MAX_FFT_GROWTH, "max_band_growth": MAX_BAND_GROWTH, "max_padded_work": MAX_PADDED_WORK, "max_lanes": MAX_LANES,
    }

    def save() -> None:
        path.write_text(json.dumps(store, indent=2) + "\n")

    if args.mode == "decks":
        write_decks(systems, args.seed, args.atoms)
        return
    if args.mode == "warmup":
        warmup(args.seconds, systems)
        return
    if args.mode == "report":
        report(store, systems)
    elif args.mode == "same-grid":
        same_grid(store, systems, args.timeout, save)
    elif args.mode == "baseline":
        this_pass: dict[str, dict[str, object]] = {}
        store.setdefault("baseline" if args.program == "vyvanse" else f"baseline_{args.program}", []).append(this_pass)
        for s in systems:
            job = run_one_process(s, BIN_DIRS[args.program], SCRATCH / "baseline", args.timeout)
            this_pass[s.name] = asdict(job)
            save()
            print(f"baseline: {s.name:<32s} {job.wall_s:8.1f}s  converged {job.converged}  E={job.energy_ry}", flush=True)
    elif args.mode == "by-size":
        for group in ATOM_GROUPS:
            call = time_batched([s for s in systems if in_group(s, group)], args.lanes)
            store.setdefault("by_size", {}).setdefault(f"{group[0]}-{group[1]}", []).append(asdict(call))
            save()
            print(f"by-size:  atoms {group[0]}-{group[1]:<3d} {call.wall_s:8.2f}s  converged {call.n_converged}/{len(call.converged)}", flush=True)
    else:
        for n in map(int, args.sizes.split(",")):
            call = time_batched(systems[:n], args.lanes)
            key = "batched" if args.lanes == MAX_LANES else f"batched_lanes{args.lanes}"
            store.setdefault(key, {}).setdefault(str(n), []).append(asdict(call))
            save()
            print(
                f"batched:  N={n:<3d} {call.wall_s:8.2f}s (exports {call.export_s:.1f}s)  batches {call.bucket_sizes}  "
                f"converged {call.n_converged}/{n}", flush=True,
            )
    save()


if __name__ == "__main__":
    main()

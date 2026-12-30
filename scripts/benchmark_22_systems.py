#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Time the 22 README benchmark systems three ways on one GPU.

  upstream   unmodified Quantum ESPRESSO 7.6 GPU, one pw.x / ph.x process per system
  vyvanse    Quantum-VYVANSE pw.x / ph.x, one process per system
  batched    ONE TensorBatchedDFT.run_systems call for all of them
  report     per-system speedups and their geometric mean

The suite is 22 systems plus the silicon ground state the two phonon runs start from (23 jobs).
Results accumulate in results/vyvanse_batched_22.json.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "benchmarks")]

import qe_verifier as qv

from vyvanse_sim.qe_env import build_qe_env, discover_nvhpc_env
from vyvanse_sim.tensor_batcher import TensorBatchedDFT
from vyvanse_sim.types import DFTResult, DFTSystem

BIN_DIRS = {"upstream": Path("/opt/qe-upstream/bin"), "vyvanse": Path("/opt/qe-vyvanse/bin")}
V_PSEUDO = REPO_ROOT / "pseudos"
Q_PSEUDO = Path("/opt/qe-vyvanse/pseudo")
STORE = REPO_ROOT / "results" / "vyvanse_batched_22.json"
WORK = REPO_ROOT / "work" / "bench_22_batched"
PREREQ = "si_pw_prereq"

SOC_CASES = [
    ("hcp_co_12", 0.0), ("hcp_co_12", 90.0), ("yco5_6", 0.0), ("yco5_6", 90.0), ("yfe11ti_2", 0.0),
    ("yco5_10", 0.0), ("yfe11ti_4", 0.0), ("fe32_soc", 0.0), ("fe64_soc", 0.0),
]

SI_FCC = """ATOMIC_POSITIONS alat
  Si 0.00 0.00 0.00
  Si 0.25 0.25 0.25"""
MOS2 = """ATOMIC_SPECIES
  Mo 95.95 Mo-PBE.upf
  S  32.06 S-PBE.upf
ATOMIC_POSITIONS crystal
  Mo 0.3333333333 0.6666666667 0.5000000000
  S  0.6666666667 0.3333333333 0.3885000000
  S  0.6666666667 0.3333333333 0.6115000000"""
HCP_CO = """ATOMIC_SPECIES
  Co 58.93319 Co.upf
CELL_PARAMETERS bohr
  4.737732372211417  0.000000000000000  0.000000000000000
 -2.368866186105709  4.102996591321452  0.000000000000000
  0.000000000000000  0.000000000000000  7.690240459079092
ATOMIC_POSITIONS crystal
  Co 0.333333333333333 0.666666666666667 0.25
  Co 0.666666666666667 0.333333333333333 0.75"""
SI8 = """ATOMIC_POSITIONS crystal
  Si 0.00 0.00 0.00
  Si 0.50 0.50 0.00
  Si 0.50 0.00 0.50
  Si 0.00 0.50 0.50
  Si 0.25 0.25 0.25
  Si 0.75 0.75 0.25
  Si 0.75 0.25 0.75
  Si 0.25 0.75 0.75"""


def _deck(prefix: str, pseudo_dir: Path, system: str, electrons: str, cards: str, kpoints: str, disk_io: str = "disk_io = 'none', ") -> str:
    return f"""&CONTROL
  calculation = 'scf', prefix = '{prefix}', outdir = './out',
  pseudo_dir = '{pseudo_dir}', {disk_io}verbosity = 'low',
/
&SYSTEM
  {system}
/
&ELECTRONS
  {electrons}
/
{cards}
K_POINTS automatic
  {kpoints}
"""


def _si(pseudo: str) -> str:
    return f"ATOMIC_SPECIES\n  Si 28.0855 {pseudo}\n{SI_FCC}"


def _fe16_col_pbe() -> str:
    cell, atoms = qv.build_bcc_fe_supercell(2, 2, 2)
    cell_lines = "\n".join(f"  {r[0]:18.15f} {r[1]:18.15f} {r[2]:18.15f}" for r in cell)
    atom_lines = "\n".join(f"  {sym:<3s} {p[0]:18.15f} {p[1]:18.15f} {p[2]:18.15f}" for sym, p in atoms)
    return _deck(
        "fe16_col", V_PSEUDO,
        f"ibrav = 0, nat = {len(atoms)}, ntyp = 1, ecutwfc = 80.0, ecutrho = 320.0, nspin = 2,\n"
        f"  starting_magnetization(1) = 0.45, occupations = 'smearing', smearing = 'fd', degauss = {qv.DEGAUSS_300K_RY:.12f},",
        "conv_thr = 1.0d-8, electron_maxstep = 150, mixing_mode = 'plain', mixing_beta = 0.25,",
        f"ATOMIC_SPECIES\n  Fe 55.84500 Fe.upf\nCELL_PARAMETERS bohr\n{cell_lines}\nATOMIC_POSITIONS crystal\n{atom_lines}",
        "4 4 4 0 0 0",
    )


def build_22_systems() -> list[DFTSystem]:
    """The 22 systems of the README tables, in README order, plus the phonon ground state."""
    systems: list[DFTSystem] = []
    for case, angle in SOC_CASES:
        spec = qv.get_case_spec(case)
        name = f"{case}_{'z' if angle == 0.0 else f'a{int(angle)}'}"
        deck = qv.format_qe_input(
            prefix=name, outdir="./out", pseudo_dir=str(V_PSEUDO), cell_bohr=spec["cell"], atoms=spec["atoms"],
            ecutwfc=spec["ecutwfc"], k_mesh=spec["k_mesh"], k_shifts=spec.get("k_shifts", (0, 0, 1)),
            nbnd=spec.get("nbnd"), angle1_deg=angle, conv_thr=spec.get("conv_thr", 1.0e-9),
            mixing_beta=spec.get("mixing_beta", 0.25),
        )
        systems.append(DFTSystem(name=name, input_text=deck, pseudo_dir=V_PSEUDO, group="soc_scf"))

    fcc_si = "ibrav = 2, celldm(1) = 10.261213, nat = 2, ntyp = 1,"
    hse_222 = "input_dft = 'hse', nqx1 = 2, nqx2 = 2, nqx3 = 2,"
    soc = "noncolin = .true., lspinorb = .true.,"
    co_mag = (
        "ibrav = 0, nat = 2, ntyp = 1,\n  ecutwfc = 60.0, ecutrho = 240.0, nbnd = 40,\n"
        f"  {soc}\n  starting_magnetization(1) = 0.40, angle1(1) = 0.0, angle2(1) = 0.0,\n"
        "  input_dft = 'hse', nqx1 = {nq}, nqx2 = {nq}, nqx3 = 1,\n"
        "  occupations = 'smearing', smearing = 'fd', degauss = 0.005,"
    )
    mos2 = "ibrav = 4, celldm(1) = 6.017, celldm(3) = 4.40, nat = 3, ntyp = 2,\n  ecutwfc = 50.0, ecutrho = 200.0,"
    hybrid = "conv_thr = 1.0d-8, mixing_beta = {beta},"
    co_elec = "conv_thr = 1.0d-8, mixing_beta = 0.25, electron_maxstep = 100,"

    def add(name: str, prefix: str, pseudo_dir: Path, group: str, system: str, electrons: str, cards: str, k: str) -> None:
        systems.append(DFTSystem(name=name, input_text=_deck(prefix, pseudo_dir, system, electrons, cards, k), pseudo_dir=pseudo_dir, group=group))

    si_soc = f"{fcc_si}\n  ecutwfc = 50.0, ecutrho = 200.0, {soc}\n  {hse_222} occupations = 'fixed',"
    add("si_hse_soc_4k", "si_soc4", Q_PSEUDO, "nc_exx_soc", si_soc, hybrid.format(beta=0.7), _si("Si_r.upf"), "4 4 4 0 0 0")
    add("si_hse_soc_6k", "si_soc6", Q_PSEUDO, "nc_exx_soc", si_soc, hybrid.format(beta=0.7), _si("Si_r.upf"), "6 6 6 0 0 0")
    add(
        "au_hse_soc_4k", "au_soc", Q_PSEUDO, "nc_exx_soc",
        f"ibrav = 2, celldm(1) = 7.71, nat = 1, ntyp = 1,\n  ecutwfc = 60.0, ecutrho = 240.0, {soc}\n"
        f"  {hse_222}\n  occupations = 'smearing', smearing = 'mv', degauss = 0.01,",
        hybrid.format(beta=0.5), "ATOMIC_SPECIES\n  Au 196.96657 Au_ONCV_PBE_FR_.upf\nATOMIC_POSITIONS alat\n  Au 0.00 0.00 0.00", "4 4 4 0 0 0",
    )
    add(
        "mos2_1l_hse_soc", "mos2_soc", Q_PSEUDO, "nc_exx_soc",
        f"{mos2} {soc}\n  input_dft = 'hse', nqx1 = 2, nqx2 = 2, nqx3 = 1, occupations = 'fixed',",
        hybrid.format(beta=0.5), MOS2, "6 6 1 0 0 0",
    )
    add("co_hse_soc_mag", "co_soc_mag", V_PSEUDO, "nc_exx_soc", co_mag.format(nq=2), co_elec, HCP_CO, "4 4 2 0 0 0")
    add("co_hse_soc_mag_q1", "co_soc_mag_q1", V_PSEUDO, "nc_exx_soc", co_mag.format(nq=1), co_elec, HCP_CO, "2 2 1 0 0 0")

    us = "Si.pbesol-n-rrkjus_psl.1.0.0.UPF"
    add(
        "si_hse_us_col", "si_hse_us", Q_PSEUDO, "col_exx_pbe_ph",
        f"{fcc_si}\n  ecutwfc = 35.0, ecutrho = 280.0,\n  {hse_222} occupations = 'fixed',",
        hybrid.format(beta=0.7), _si(us), "6 6 6 0 0 0",
    )
    add(
        "si8_hse_us_4k", "si8_hse_us", Q_PSEUDO, "col_exx_pbe_ph",
        f"ibrav = 1, celldm(1) = 10.261213, nat = 8, ntyp = 1,\n  ecutwfc = 35.0, ecutrho = 280.0,\n  {hse_222}\n  occupations = 'fixed',",
        hybrid.format(beta=0.7), f"ATOMIC_SPECIES\n  Si 28.0855 {us}\n{SI8}", "4 4 4 0 0 0",
    )
    add(
        "si_hse_nc_10k", "si_hse_nc10", Q_PSEUDO, "col_exx_pbe_ph",
        f"{fcc_si}\n  ecutwfc = 60.0, ecutrho = 240.0,\n  {hse_222} occupations = 'fixed',",
        hybrid.format(beta=0.7), _si("Si_r.upf"), "10 10 10 0 0 0",
    )
    add(
        "mos2_1l_hse_col", "mos2_col", Q_PSEUDO, "col_exx_pbe_ph",
        f"{mos2}\n  input_dft = 'hse', nqx1 = 2, nqx2 = 2, nqx3 = 1, occupations = 'fixed',",
        hybrid.format(beta=0.5), MOS2, "6 6 1 0 0 0",
    )
    systems.append(DFTSystem(name="fe16_col_pbe", input_text=_fe16_col_pbe(), pseudo_dir=V_PSEUDO, group="col_exx_pbe_ph"))

    systems.append(DFTSystem(
        name=PREREQ, pseudo_dir=Q_PSEUDO, group="prereq",
        input_text=_deck(
            "si", Q_PSEUDO, f"{fcc_si}\n  ecutwfc = 30.0, ecutrho = 240.0, occupations = 'fixed',",
            "conv_thr = 1.0d-12, mixing_beta = 0.7, electron_maxstep = 200,", _si(us), "4 4 4 0 0 0", disk_io="",
        ),
    ))
    for name, epsil, q in (("si_ph_gamma", "\n  epsil = .true.", "0.0 0.0 0.0"), ("si_ph_q", "", "0.3 0.2 0.1")):
        systems.append(DFTSystem(
            name=name, program="ph", depends_on=PREREQ, copy_outdir_from=PREREQ, group="col_exx_pbe_ph",
            input_text=f"{name}\n&INPUTPH\n  prefix = 'si'\n  outdir = './out'\n  fildyn = 'dyn'\n  tr2_ph = 1.0d-14{epsil}\n/\n{q}\n",
        ))
    return systems


@dataclass
class JobTiming:
    """One job's wall time and physics. For a batched call, `wall_s` is the job's share of the call."""

    name: str
    program: str
    group: str
    wall_s: float
    converged: bool
    timed_out: bool = False
    qe_wall_s: float | None = None
    energy_ry: float | None = None
    freqs_cm1: list[float] | None = None
    eps_inf: float | None = None
    error: str = ""


@dataclass
class BucketTiming:
    """One engine call inside the batched run: the systems solved together and how long it took."""

    kind: str
    names: list[str]
    wall_s: float
    batch_width: int


@dataclass
class BatchedCall:
    """One `run_systems` call, timed from engine creation to results."""

    total_wall_s: float
    export_s: dict[str, float]
    buckets: list[BucketTiming]
    jobs: list[JobTiming]


def _qe_clock_s(text: str) -> float | None:
    clocks = re.findall(r"^\s*(?:PWSCF|PHONON)\s*:.*CPU\s+(.+?)\s+WALL", text, re.MULTILINE)
    if not clocks:
        return None
    units = {"d": 86400.0, "h": 3600.0, "m": 60.0, "s": 1.0}
    return sum(float(v) * units[u] for v, u in re.findall(r"([\d.]+)\s*([dhms])", clocks[-1]))


def _parse_job(system: DFTSystem, text: str, wall_s: float, timed_out: bool) -> JobTiming:
    energies = re.findall(r"^!+\s+total energy\s*=\s*([-\d.]+)\s+Ry", text, re.MULTILINE)
    freqs = [float(x) for x in re.findall(r"freq\s*\(\s*\d+\s*\)\s*=\s*[-\d.]+\s*\[THz\]\s*=\s*([-\d.]+)\s*\[cm-1\]", text)]
    eps = re.search(r"Dielectric constant in cartesian axis\s*\n\s*\(\s*([-\d.]+)", text)
    done = "JOB DONE" in text and not timed_out
    return JobTiming(
        name=system.name, program=system.program, group=system.group, wall_s=round(wall_s, 4),
        converged=done and (bool(freqs) if system.program == "ph" else "convergence has been achieved" in text),
        timed_out=timed_out, qe_wall_s=_qe_clock_s(text),
        energy_ry=float(energies[-1]) if energies else None,
        freqs_cm1=freqs[-6:] or None, eps_inf=float(eps.group(1)) if eps else None,
    )


def run_one_process(system: DFTSystem, bin_dir: Path, work: Path, timeout_s: float) -> JobTiming:
    job = work / system.name
    shutil.rmtree(job, ignore_errors=True)
    job.mkdir(parents=True)
    if system.copy_outdir_from:
        shutil.copytree(work / system.copy_outdir_from / "out", job / "out")
    inp, out = job / f"{system.program}.in", job / f"{system.program}.out"
    inp.write_text(system.input_text)
    env = build_qe_env(gpu_index=0, nvhpc_env=discover_nvhpc_env())
    timed_out = False
    t0 = time.perf_counter()
    with out.open("w") as f:
        try:
            subprocess.run([str(bin_dir / f"{system.program}.x"), "-in", str(inp)], cwd=job, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
    return _parse_job(system, out.read_text(), time.perf_counter() - t0, timed_out)


def _batched_job(system: DFTSystem, result: DFTResult, wall_s: float) -> JobTiming:
    return JobTiming(
        name=system.name, program=system.program, group=system.group, wall_s=round(wall_s, 4),
        converged=result.converged, qe_wall_s=result.wall_s, energy_ry=result.free_energy_ry,
        freqs_cm1=result.freqs_cm1, eps_inf=result.eps_inf, error=result.error_message,
    )


def run_batched(systems: list[DFTSystem], cache_dir: Path) -> BatchedCall:
    """One cold `run_systems` call. Each job's share is its export, an equal split of its bucket, and an
    equal split of whatever the call spent outside exports and buckets, so the shares add up to the call."""
    shutil.rmtree(cache_dir, ignore_errors=True)
    export_s: dict[str, float] = {}
    buckets: list[BucketTiming] = []
    t0 = time.perf_counter()
    with TensorBatchedDFT(0, cache_dir=cache_dir, max_cpu_exporters=0) as eng:  # one export at a time, each timed
        exporter = eng._get_exporter()
        try_export, run_files, run_phonon = exporter.try_export, eng._run_vyv_files_raw, eng._run_phonon_raw

        def timed_export(system: DFTSystem) -> object:
            t = time.perf_counter()
            state = try_export(system)
            export_s[system.name] = time.perf_counter() - t
            return state

        def timed_files(paths: list[Path], header: object, names: list[str], **kw: object) -> tuple[list[DFTResult], int]:
            t = time.perf_counter()
            results, width = run_files(paths, header, names, **kw)
            buckets.append(BucketTiming("scf", list(names), time.perf_counter() - t, width))
            return results, width

        def timed_phonon(path: Path, header: object, q_points: object, epsil: object, names: list[str], **kw: object) -> list[DFTResult]:
            t = time.perf_counter()
            results = run_phonon(path, header, q_points, epsil, names, **kw)
            buckets.append(BucketTiming("dfpt", list(names), time.perf_counter() - t, results[0].multi_slots))
            return results

        exporter.try_export, eng._run_vyv_files_raw, eng._run_phonon_raw = timed_export, timed_files, timed_phonon
        summary = eng.run_systems(systems)
    total = time.perf_counter() - t0

    share = {name: b.wall_s / len(b.names) for b in buckets for name in b.names}
    overhead = (total - sum(export_s.values()) - sum(b.wall_s for b in buckets)) / len(systems)
    results = {r.name: r for r in summary.results}
    jobs = [_batched_job(s, results[s.name], export_s.get(s.name, 0.0) + share.get(s.name, 0.0) + overhead) for s in systems]
    return BatchedCall(round(total, 4), export_s, buckets, jobs)


def load_store() -> dict[str, object]:
    return json.loads(STORE.read_text()) if STORE.is_file() else {}


def save_store(store: dict[str, object]) -> None:
    STORE.write_text(json.dumps(store, indent=2) + "\n")


def geomean(values: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in values) / len(values))


def report(store: dict[str, object]) -> None:
    calls = sorted(store["batched"], key=lambda c: c["total_wall_s"])
    call = calls[len(calls) // 2]
    batched = {j["name"]: j for j in call["jobs"]}
    up, vy = store["upstream"], store.get("vyvanse", {})
    rows: list[dict[str, object]] = []
    print(f"{'system':<20s} {'upstream':>10s} {'vyvanse':>9s} {'batched':>9s} {'vs upstream':>12s} {'vs vyvanse':>11s}  |dE| Ry vs upstream / vyvanse")
    for name, b in batched.items():
        if name == PREREQ:
            continue
        u, v = up[name], vy.get(name)
        row: dict[str, object] = {
            "name": name, "upstream_wall_s": u["wall_s"], "upstream_timed_out": u["timed_out"],
            "vyvanse_wall_s": v and v["wall_s"], "batched_wall_s": b["wall_s"], "batched_converged": b["converged"],
            "speedup_vs_upstream": round(u["wall_s"] / b["wall_s"], 2),
            "speedup_vs_vyvanse": v and round(v["wall_s"] / b["wall_s"], 2),
        }
        for label, ref in (("upstream", u), ("vyvanse", v)):
            if ref and ref["energy_ry"] is not None and b["energy_ry"] is not None:
                row[f"abs_dE_ry_vs_{label}"] = abs(b["energy_ry"] - ref["energy_ry"])
            if ref and ref["freqs_cm1"] and b["freqs_cm1"]:
                row[f"max_dfreq_cm1_vs_{label}"] = max(abs(x - y) for x, y in zip(sorted(b["freqs_cm1"]), sorted(ref["freqs_cm1"])))
        rows.append(row)
        parity = " / ".join(
            f"{row[k]:.1e}" if k in row else "-" for k in ("abs_dE_ry_vs_upstream", "abs_dE_ry_vs_vyvanse")
        ) if b["program"] == "pw" else " / ".join(
            f"{row[k]:.3f} cm-1" if k in row else "-" for k in ("max_dfreq_cm1_vs_upstream", "max_dfreq_cm1_vs_vyvanse")
        )
        print(
            f"{name:<20s} {'>' if u['timed_out'] else ' '}{u['wall_s']:8.2f}s {row['vyvanse_wall_s'] or 0:8.2f}s {b['wall_s']:8.2f}s "
            f"{'>' if u['timed_out'] else ' '}{row['speedup_vs_upstream']:10.2f}x {row['speedup_vs_vyvanse'] or 0:10.2f}x  {parity}"
            f"{'' if b['converged'] else '  NOT CONVERGED'}"
        )
    summary = {
        "n_systems": len(rows),
        "n_upstream_timed_out": sum(1 for r in rows if r["upstream_timed_out"]),
        "geomean_speedup_vs_upstream": round(geomean([r["speedup_vs_upstream"] for r in rows]), 2),
        "geomean_speedup_vs_vyvanse": round(geomean([r["speedup_vs_vyvanse"] for r in rows]), 2) if vy else None,
        "sum_upstream_wall_s": round(sum(r["upstream_wall_s"] for r in rows), 2),
        "sum_vyvanse_wall_s": round(sum(r["vyvanse_wall_s"] for r in rows), 2) if vy else None,
        "sum_batched_wall_s": round(sum(r["batched_wall_s"] for r in rows), 2),
        "batched_call_total_wall_s": call["total_wall_s"],
        "batched_call_total_wall_s_all_runs": [c["total_wall_s"] for c in calls],
        "median_batched_bucket_width": statistics.median(len(bk["names"]) for bk in call["buckets"]),
    }
    store["summary"], store["per_system"] = summary, rows
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("upstream", "vyvanse", "batched", "report"))
    ap.add_argument("--only", default="", help="comma-separated system names (the phonon ground state is added when needed)")
    ap.add_argument("--skip", default="", help="comma-separated system names to leave out")
    ap.add_argument("--timeout", type=float, default=900.0, help="per-process limit for upstream / vyvanse, seconds")
    args = ap.parse_args()

    systems = build_22_systems()
    only, skip = set(filter(None, args.only.split(","))), set(filter(None, args.skip.split(",")))
    if only:
        only |= {s.depends_on for s in systems if s.name in only and s.depends_on}
    systems = [s for s in systems if (not only or s.name in only) and s.name not in skip]

    store = load_store()
    if args.mode == "report":
        report(store)
    elif args.mode == "batched":
        call = run_batched(systems, WORK / "batched_cache")
        store.setdefault("batched", []).append(asdict(call))
        ok = sum(1 for j in call.jobs if j.converged)
        print(f"batched: {ok}/{len(call.jobs)} converged, one call {call.total_wall_s:.2f}s", flush=True)
        for b in call.buckets:
            print(f"  {b.kind:<4s} B={b.batch_width:<3d} {b.wall_s:7.2f}s  {', '.join(b.names)}", flush=True)
    else:
        section = store.setdefault(args.mode, {})
        for s in systems:
            job = run_one_process(s, BIN_DIRS[args.mode], WORK / args.mode, args.timeout)
            section[job.name] = asdict(job)
            save_store(store)
            print(f"{args.mode}: {job.name:<20s} {job.wall_s:8.2f}s converged={job.converged} timed_out={job.timed_out} E={job.energy_ry}", flush=True)
    save_store(store)


if __name__ == "__main__":
    main()

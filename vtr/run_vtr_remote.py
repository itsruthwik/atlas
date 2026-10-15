#!/usr/bin/env python3
"""Run the VTR step of many Catapult projects as one batch on another host.

The flow stops after Catapult synthesis and cosim here; VTR then runs elsewhere in one batch:

    stage   for every job (a project and a VTR arch), preprocess its RTL and gather its include
            files into one local batch directory, with a command file per job that runs the same
            run_vtr_flow.py command as run_vtr.run_vtr
    push    copy the whole batch to the remote host (one rsync)
    run     start the batch there, detached, at most --parallel jobs at once
    status  how many jobs have finished (one ssh)
    pull    copy every job's run directory back, netlists included (one rsync)
    ingest  put each job's reports in <project>/vtr_<arch>/ and record the result in the project's
            results.json (vtr_by_arch), as `dse.py vtr` does; a design larger than the device is
            recorded as fits: False with the blocks it needs

A jobs file has one job per line: `<project dir> <arch> [seed]` with <arch> a run_vtr.ARCH_BY_TARGET key
(tensor_slice, cmvu, cmvu_v2, cmvu_v3, sop4); `examples_dup/tools/dse.py vtr-jobs` writes one for a sweep.

    .venv/bin/python vtr/run_vtr_remote.py stage  --batch temp_space/vtr_batch/<name> --jobs jobs.txt
    .venv/bin/python vtr/run_vtr_remote.py push   --batch temp_space/vtr_batch/<name>
    .venv/bin/python vtr/run_vtr_remote.py run    --batch temp_space/vtr_batch/<name> [--parallel 4]
    .venv/bin/python vtr/run_vtr_remote.py status --batch temp_space/vtr_batch/<name>
    .venv/bin/python vtr/run_vtr_remote.py pull   --batch temp_space/vtr_batch/<name>
    .venv/bin/python vtr/run_vtr_remote.py ingest --batch temp_space/vtr_batch/<name>

--remote user@host:/dir (default DEFAULT_REMOTE) holds batches as <dir>/<batch name>/; --remote-root
is that host's VTR checkout, with its .venv. The precomputed router lookahead is not used: it is
specific to one VPR build.
"""
import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import run_vtr

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE))

DEFAULT_REMOTE = "rsunketa@10.218.106.243:/home/asurite.ad.asu.edu/rsunketa/atlas-vtr/batches"
# The reference VTR build (987892bd26) every reported Catapult result uses; another checkout on the
# host is older and synthesises differently.
DEFAULT_REMOTE_ROOT = "/home/asurite.ad.asu.edu/rsunketa/atlas-vtr/vtr-vtr"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=30"]
# VPR stages to run. Recent VPR builds default to the analytical-placement flow (integrated packing
# and placement) when no stage is named; it packed an identical fc_large netlist into 2.7x the
# CLBs of the classic flow. Naming the stages runs the classic packer and annealing placer, as the
# local VTR build does by default.
CLASSIC_FLOW = "--pack --place --route --analysis"
RSYNC = ["rsync", "-a", "-e", shlex.join(SSH)]


def _job_id(prj, arch, seed=None):
    rel = Path(prj).resolve().relative_to(WORKSPACE)
    return "__".join(rel.parts[-3:]) + f"__{arch}" + (f"__s{seed}" if seed is not None else "")


def stage(batch, jobs_file, num_workers, vpr_args=(), seed=None, from_blif=False):
    from run_atlas_flow import _vtr_inputs
    batch = Path(batch)
    (batch / "arch").mkdir(parents=True, exist_ok=True)
    shutil.copy(run_vtr.CLOCK_SDC, batch / run_vtr.CLOCK_SDC.name)
    jobs, skipped = [], []
    for line in Path(jobs_file).read_text().splitlines():
        if not line.strip():
            continue
        prj, arch_key, *rest = line.split()
        job_seed = int(rest[0]) if rest else seed   # per-line seed overrides --seed
        prj = Path(prj).resolve()
        if from_blif:
            # VPR only: place and route the netlist an earlier full run already synthesized (its
            # pre-vpr.blif), so every seed sees the identical netlist and Yosys/ABC do not rerun.
            rtl, inc_files = prj / f"vtr_{arch_key}" / "temp" / "myproject.pre-vpr.blif", []
            if not rtl.exists():
                skipped.append(f"{prj} (no vtr_{arch_key}/temp/myproject.pre-vpr.blif)")
                continue
        else:
            rtl, inc_files = _vtr_inputs(prj)
            if rtl is None:
                skipped.append(f"{prj} (no RTL)")
                continue
        arch = Path(run_vtr.ARCH_BY_TARGET[arch_key])
        shutil.copy(arch, batch / "arch" / arch.name)
        jid = _job_id(prj, arch_key, job_seed)
        jdir = batch / "jobs" / jid
        if jdir.exists():
            shutil.rmtree(jdir)
        jdir.mkdir(parents=True)
        circuit = "myproject.blif" if from_blif else "myproject.v"
        if from_blif:
            shutil.copy(rtl, jdir / circuit)
        else:
            run_vtr.preprocess(rtl, jdir / circuit)
        for f in inc_files:
            shutil.copy(f, jdir / Path(f).name)
        args = [f"$J/{circuit}", f"$B/arch/{arch.name}", *(["-starting_stage", "vpr"] if from_blif else []),
                "--route_chan_width", str(run_vtr.ROUTE_CHAN_WIDTH), "--num_workers", str(num_workers),
                "--sdc_file", f"$B/{run_vtr.CLOCK_SDC.name}", "-delete_intermediate_files",
                "--write_block_usage", run_vtr.BLOCK_USAGE_JSON,
                "--write_timing_summary", run_vtr.TIMING_SUMMARY_JSON, *vpr_args,
                *(["--seed", str(job_seed)] if job_seed is not None else [])]
        if inc_files:
            args += ["-include", *[f"$J/{Path(f).name}" for f in inc_files]]
        # Absolute paths at run time: run_vtr_flow resolves a relative arch path against its own
        # scripts/ directory.
        (jdir / "cmd.sh").write_text(
            "#!/bin/bash\n"
            'J="$(cd "$(dirname "$0")" && pwd)"; B="$(cd "$J/../.." && pwd)"\n'
            'rm -rf "$J/run" && mkdir "$J/run" && cd "$J/run"\n'
            '"$VTR_ROOT/.venv/bin/python3" "$VTR_ROOT/vtr_flow/scripts/run_vtr_flow.py" '
            + " ".join(f'"{a}"' for a in args) + ' > "$J/vtr_run.log" 2>&1\n'
            'echo $? > "$J/rc"\n')
        jobs.append(dict(id=jid, prj=str(prj), arch=arch_key, **({"seed": job_seed} if job_seed is not None else {})))
    (batch / "run_all.sh").write_text(
        "#!/bin/bash\n"
        "# Runs every job of this batch, at most $1 at once (default 4).\n"
        'B="$(cd "$(dirname "$0")" && pwd)"; export VTR_ROOT="$2"\n'
        'echo "start $(date)" > "$B/batch.log"\n'
        '# jobs start in the jobs file order (order.txt), e.g. smallest first\n'
        'xargs -P "${1:-4}" -I{} bash "$B/jobs/{}/cmd.sh" < "$B/order.txt"\n'
        'echo "done $(date)" >> "$B/batch.log"\n')
    (batch / "jobs.json").write_text(json.dumps(jobs, indent=1) + "\n")
    (batch / "order.txt").write_text("".join(j["id"] + "\n" for j in jobs))
    print(f"staged {len(jobs)} jobs in {batch}" + (f"; skipped {len(skipped)}: {', '.join(skipped)}" if skipped else ""))


def _remote(batch, remote):
    host, rdir = remote.split(":", 1)
    return host, f"{rdir}/{Path(batch).resolve().name}"


def push(batch, remote):
    host, rb = _remote(batch, remote)
    subprocess.run(SSH + [host, f"mkdir -p {shlex.quote(rb)}"], check=True)
    subprocess.run(RSYNC + ["--delete", f"{Path(batch).resolve()}/", f"{host}:{rb}/"], check=True)
    print(f"pushed {batch} -> {host}:{rb}")


def run(batch, remote, remote_root, parallel):
    host, rb = _remote(batch, remote)
    subprocess.run(SSH + [host, f"cd {shlex.quote(rb)} && (nohup bash run_all.sh {parallel} {shlex.quote(remote_root)} "
                                f"> run_all.out 2>&1 < /dev/null &)"], check=True)
    print(f"started {host}:{rb} ({parallel} at once)")


def status(batch, remote):
    host, rb = _remote(batch, remote)
    out = subprocess.run(SSH + [host, f"cd {shlex.quote(rb)} && cat batch.log 2>/dev/null; ls jobs | wc -l; "
                                      f"ls jobs/*/rc 2>/dev/null | wc -l; grep -L '^0$' jobs/*/rc 2>/dev/null | wc -l"],
                         capture_output=True, text=True, check=True).stdout.split("\n")
    lines = [l for l in out if l.strip()]
    total, done, failed = lines[-3:]
    print("\n".join(lines[:-3]))
    print(f"{done}/{total} jobs finished, {failed} with a non-zero exit (a no-fit design exits non-zero)")


def pull(batch, remote):
    host, rb = _remote(batch, remote)
    # everything, netlists included: the intermediate netlists are what tells a VTR problem apart
    # from a design one
    subprocess.run(RSYNC + [f"{host}:{rb}/", f"{Path(batch).resolve()}/"], check=True)
    print(f"pulled {host}:{rb} -> {batch}")


def ingest(batch):
    batch = Path(batch)
    n_ok = n_nofit = n_missing = 0
    for job in json.loads((batch / "jobs.json").read_text()):
        jdir = batch / "jobs" / job["id"]
        if not (jdir / "rc").exists():
            n_missing += 1
            print(f"not finished: {job['id']}")
            continue
        prj = Path(job["prj"])
        seed = job.get("seed")
        # A seeded job lands next to the default-seed result, never over it.
        run_dir = prj / (f"vtr_{job['arch']}" if seed is None else f"vtr_{job['arch']}_seed{seed}")
        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True)
        if (jdir / "run" / "temp").exists():
            shutil.copytree(jdir / "run" / "temp", run_dir / "temp")
        for f in ("vtr_run.log", "rc"):
            if (jdir / f).exists():
                shutil.copy(jdir / f, run_dir / f)
        rc = int((jdir / "rc").read_text().strip() or 1)
        res = {**run_vtr.extract_results(run_dir), "fits": True} if rc == 0 else run_vtr.device_too_small(run_dir)
        if res is None:
            n_missing += 1
            print(f"failed (rc {rc}, not a no-fit): {job['id']}; see {run_dir / 'vtr_run.log'}")
            continue
        n_ok += res["fits"]
        n_nofit += not res["fits"]
        res_f = prj / "results.json"
        r = json.loads(res_f.read_text())
        if seed is None:
            r.setdefault("vtr_by_arch", {})[job["arch"]] = res
        else:
            r.setdefault("vtr_by_arch_seeds", {}).setdefault(job["arch"], {})[str(seed)] = res
        res_f.write_text(json.dumps(r, indent=1) + "\n")
    print(f"ingested: {n_ok} fit, {n_nofit} do not fit, {n_missing} missing or failed")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["stage", "push", "run", "status", "pull", "ingest"])
    p.add_argument("--batch", required=True, help="local batch directory (its name is the remote one too)")
    p.add_argument("--jobs", help="stage: jobs file, one `<project dir> <arch> [seed]` per line")
    p.add_argument("--remote", default=os.environ.get("VTR_REMOTE", DEFAULT_REMOTE))
    p.add_argument("--remote-root", default=os.environ.get("VTR_REMOTE_ROOT", DEFAULT_REMOTE_ROOT))
    p.add_argument("--parallel", type=int, default=4, help="run: jobs at once on the remote host")
    p.add_argument("--num-workers", type=int, default=8, help="stage: VPR threads per job")
    p.add_argument("--seed", type=int, help="stage: VPR placement seed (default: VPR's own, 1); ingest then writes "
                   "vtr_<arch>_seed<N>/ and results.json vtr_by_arch_seeds[<arch>][<N>], leaving vtr_by_arch alone")
    p.add_argument("--from-blif", action="store_true",
                   help="stage: run VPR only on each project's vtr_<arch>/temp/myproject.pre-vpr.blif "
                        "(from an earlier full run) instead of synthesizing its RTL again")
    p.add_argument("--vpr-args", default=CLASSIC_FLOW,
                   help="stage: extra VPR options passed through run_vtr_flow.py (default: the classic flow, "
                        f"'{CLASSIC_FLOW}'; '' for the VPR build's own default)")
    a = p.parse_args()
    if a.cmd == "stage":
        stage(a.batch, a.jobs, a.num_workers, shlex.split(a.vpr_args), a.seed, a.from_blif)
    elif a.cmd == "push":
        push(a.batch, a.remote)
    elif a.cmd == "run":
        run(a.batch, a.remote, a.remote_root, a.parallel)
    elif a.cmd == "status":
        status(a.batch, a.remote)
    elif a.cmd == "pull":
        pull(a.batch, a.remote)
    else:
        ingest(a.batch)


if __name__ == "__main__":
    main()

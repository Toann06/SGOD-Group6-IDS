"""W6-C1: bounded sequential/concurrent loader profiling; no training."""
from pathlib import Path
import argparse
import csv
from datetime import datetime, timezone
import json
import logging
import platform
import subprocess
import sys
import tempfile
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import psutil
import torch
from src.w6_c1.fixtures import make_synthetic,make_real_prefix,sha_file
from src.w6_c1.io_probes import run_io_probes
from src.w6_c1.loader_profile import run_mode,close_mmap


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",choices=("synthetic","real"),default="synthetic")
    parser.add_argument("--raw-dir",type=Path,default=ROOT/"data/raw")
    parser.add_argument("--rows-per-client",type=int,default=4099)
    parser.add_argument("--lines-per-source",type=int,default=6000)
    parser.add_argument("--batch-size",type=int,default=128)
    parser.add_argument("--num-workers",type=int,choices=(0,1),default=0)
    parser.add_argument("--repeats",type=int,default=2)
    parser.add_argument("--shuffle",action="store_true")
    parser.add_argument("--io-probes",action="store_true")
    parser.add_argument("--timeout-seconds",type=float,default=180)
    parser.add_argument("--memory-budget-mb",type=float,default=2048)
    parser.add_argument("--out-dir",type=Path)
    args=parser.parse_args()
    if not 1<=args.repeats<=3 or not 1<=args.batch_size<=4096:
        parser.error("Use 1..3 repeats and batch size 1..4096")
    if not 128<=args.memory_budget_mb<=4096 or not 1<=args.timeout_seconds<=600:
        parser.error("Memory budget must be 128..4096 MiB and timeout 1..600 seconds")
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output=(args.out_dir or ROOT/"reports/w6_c1"/stamp).resolve()
    output.mkdir(parents=True,exist_ok=False)
    handler=logging.FileHandler(output/"io_events.jsonl",encoding="utf-8")
    logging.getLogger("sgod.w6_c1.io").addHandler(handler)
    torch.set_num_threads(1)
    started=time.perf_counter()
    options=dict(batch_size=args.batch_size,num_workers=args.num_workers,shuffle=args.shuffle,seed=42,
                 timeout_seconds=args.timeout_seconds,memory_budget_mb=args.memory_budget_mb)
    result=dict(task="W6-C1",created_utc=stamp,options=options,
        runtime=dict(python=sys.version,platform=platform.platform(),torch=torch.__version__,numpy=np.__version__,
                     psutil=psutil.__version__,logical_cpu_count=psutil.cpu_count(),
                     available_ram_mb_at_start=psutil.virtual_memory().available/(1024**2)),runs=[],io_probes=[])
    try:
        with tempfile.TemporaryDirectory(prefix="sgod_w6_c1_") as temporary:
            fixture_root=Path(temporary)/"shards"
            if args.source=="real":
                jobs,source=make_real_prefix(fixture_root,args.raw_dir,args.lines_per_source)
            else:
                jobs,source=make_synthetic(fixture_root,args.rows_per_client)
            result["source"]=source
            key_sets=[]
            for job in jobs:
                keys=np.load(Path(job["path"])/"keys.npy",mmap_mode="r")
                key_sets.append(set(map(int,keys)))
                close_mmap(keys)
            if any(key_sets[i]&key_sets[j] for i in range(3) for j in range(i)):
                raise ValueError("Unexpected cross-client partition overlap")
            result["disjoint_partition_keys_verified"]=True
            result["samples_per_client"]=[len(k) for k in key_sets]
            for repeat in range(args.repeats):
                modes=("sequential","concurrent") if repeat%2==0 else ("concurrent","sequential")
                for mode in modes:
                    print(f"repeat={repeat+1} mode={mode} clients=3",flush=True)
                    measured=run_mode(jobs,mode,options)
                    measured["repeat"]=repeat+1
                    result["runs"].append(measured)
                    if measured["status"]!="passed":
                        raise RuntimeError("Loader profiling reported a client failure")
            reference={row["client_id"]:row["stream_sha256"] for row in result["runs"][0]["clients"]}
            if any(row["stream_sha256"]!=reference[row["client_id"]]
                   for run in result["runs"] for row in run["clients"]):
                raise ValueError("Sequential/concurrent sample streams differ")
            result["sequential_concurrent_streams_identical"]=True
            if args.io_probes:
                result["io_probes"]=run_io_probes(Path(temporary)/"faults")
                if any(row["status"]!="passed" for row in result["io_probes"]):
                    raise RuntimeError("A controlled I/O probe failed to detect its intended error")
        result["temporary_fixtures_removed"]=not Path(temporary).exists()
        result["status"]="passed"
    except Exception as error:
        result.update(status="failed",fatal_error=type(error).__name__+": "+str(error))
    finally:
        result["total_wall_seconds"]=time.perf_counter()-started
        result["measurement_scope"]={
            "read_seconds":"Sum of timed next(DataLoader) calls, including collation/IPC, excluding per-batch oracle verification and stat checks",
            "load_wall_seconds":"GO-to-all-results wall time, including integrity checks, final hashes and I/O; excludes worker Python/Torch import startup",
            "ram":"10ms sampled sum of reader-process-tree RSS; includes Python/Torch, frozen bounded oracle, audit metadata and DataLoader children; shared pages double-counted; not unique physical RAM",
            "cache":"OS cache not evicted; order alternated by repeat; throughput is not raw disk bandwidth",
            "runtime":"Three independent loader processes with spawn, not Flower gRPC, no CNN/FL training"}
        result["source_sha256"]={p.relative_to(ROOT).as_posix():sha_file(p) for p in [
            ROOT/"src/federated/local_dataloader.py",ROOT/"src/w6_c1/loader_profile.py",
            ROOT/"src/w6_c1/fixtures.py",ROOT/"src/w6_c1/io_probes.py",Path(__file__)]}
        result["git_head"]=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
        result["branch"]=subprocess.check_output(["git","branch","--show-current"],cwd=ROOT,text=True).strip()
        (output/"profile.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
        rows=[]
        for run in result["runs"]:
            for row in run["clients"]:
                rows.append(dict(repeat=run["repeat"],mode=run["mode"],client_id=row["client_id"],
                    samples=row["actual_samples"],batches=row["actual_batches"],
                    init_seconds=row.get("loader_init_seconds"),iterator_init_seconds=row.get("iterator_init_seconds"),
                    read_seconds=row["read_seconds"],samples_per_second=row.get("samples_per_second"),
                    peak_rss_mb=row.get("sampled_peak_process_tree_rss_mb"),baseline_rss_mb=row["baseline_rss_mb"],
                    status=row["status"]))
        if rows:
            with (output/"clients.csv").open("w",encoding="utf-8-sig",newline="") as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        handler.close();logging.getLogger("sgod.w6_c1.io").removeHandler(handler)
    print(json.dumps(dict(status=result["status"],report=str(output/"profile.json"),
          runs=len(result["runs"]),io_errors_detected=len(result["io_probes"])),indent=2))
    if result["status"]!="passed":
        raise SystemExit(1)

if __name__=="__main__":
    main()

"""Loader-only profiling with bounded inputs, audit indices and fail-closed I/O logs.

No model, optimizer, Flower runtime or FedAvg is invoked. AuditView adds metadata
only inside this harness; the existing dataset and IDS (X,y) contract are unchanged.
"""
from __future__ import annotations
from pathlib import Path
import errno
import hashlib
import json
import logging
import math
import multiprocessing as mp
import os
import threading
import time

import numpy as np
import psutil
import torch
from torch.utils.data import DataLoader, Dataset, Sampler
from src.federated.local_dataloader import create_client_dataloader, compute_dataloader_accounting
from src.w6_c1.fixtures import sha_file

LOGGER = logging.getLogger("sgod.w6_c1.io")
MIB = 1024**2
ARTIFACTS = ("X.npy","y.npy","keys.npy","client_manifest.json")

class ResourceLimitError(MemoryError):
    """Preflight or supervisor rejected a bounded resource budget."""

class InputChangedError(OSError):
    """Input identity changed during a read-only loader pass."""

class SampleIntegrityError(ValueError):
    """Batch/sample accounting or contents differ from the source oracle."""


def error_event(error, client_id, phase, path):
    causes=[]; current=error; error_number=None
    while current is not None and len(causes)<8:
        causes.append(type(current).__name__+": "+str(current))
        if error_number is None:
            error_number=getattr(current,"errno",None)
        current=current.__cause__
    event=dict(client_id=client_id,phase=phase,path=str(path),exception_type=type(error).__name__,
               errno=error_number,message=str(error),causes=causes)
    LOGGER.error(json.dumps(event,ensure_ascii=True))
    return event


class FileGuard:
    """Header/stat checks before mmap; never allocate a declared oversized array."""
    def __init__(self, directory, max_rows=200000, max_bytes=64*MIB):
        self.directory=Path(directory).resolve(strict=True)
        self.paths=[self.directory/name for name in ARTIFACTS]
        self.snapshot=self.fingerprints()
        self.payload_bytes=0
        for path in self.paths[:3]:
            with path.open("rb") as stream:
                version=np.lib.format.read_magic(stream)
                if version==(1,0):
                    shape,_,dtype=np.lib.format.read_array_header_1_0(stream)
                elif version==(2,0):
                    shape,_,dtype=np.lib.format.read_array_header_2_0(stream)
                else:
                    raise ValueError("Unsupported benchmark NPY header version: "+str(version))
                header_size=stream.tell()
            if dtype.hasobject or not shape or any(d<0 for d in shape):
                raise ValueError("Invalid NPY header: "+str(path))
            self.payload_bytes+=math.prod(shape)*dtype.itemsize
            if shape[0]>max_rows or self.payload_bytes>max_bytes:
                raise ResourceLimitError(f"Input budget exceeded before mmap: {path}; rows={shape[0]}, bytes={self.payload_bytes}")
            if path.stat().st_size != header_size+math.prod(shape)*dtype.itemsize:
                raise ValueError("Truncated or unexpected NPY payload size: "+str(path))
        self.checksums=json.loads(self.paths[-1].read_text(encoding="utf-8"))["artifact_sha256"]
        self.check()

    def check_content(self):
        self.check()
        for path in self.paths[:3]:
            if sha_file(path)!=self.checksums[path.name]:
                raise InputChangedError(errno.EIO,"Input checksum changed during read",str(path))
        self.check()

    def fingerprints(self):
        result={}
        for path in self.paths:
            stat=path.stat()
            result[str(path)]=(stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)
        return result

    def check(self):
        if self.fingerprints()!=self.snapshot:
            raise InputChangedError(errno.EIO,"Input file identity/size/timestamps changed",str(self.directory))


class AuditView(Dataset):
    def __init__(self, base):
        self.base=base
    def __len__(self):
        return len(self.base)
    def __getitem__(self,index):
        x,y=self.base[index]
        return x,y,index,self.base.get_key(index)


class OrderedSampler(Sampler):
    def __init__(self, n, shuffle, seed):
        self.order=np.arange(n,dtype=np.int64)
        if shuffle:
            np.random.default_rng(seed).shuffle(self.order)
    def __iter__(self):
        return iter(self.order.tolist())
    def __len__(self):
        return len(self.order)


def close_mmap(array):
    mapping=getattr(array,"_mmap",None)
    if mapping is not None:
        mapping.close()


def profile_client(job, options=None, after_batch=None):
    options=options or {}
    directory=Path(job["path"])
    client_id=job["client_id"]
    phase="preflight"; base=None; iterator=None; refs=[]
    started=time.perf_counter(); read_seconds=0.; batches=0; processed=0
    baseline_rss=psutil.Process().memory_info().rss
    result=dict(client_id=client_id,path=str(directory),pid=os.getpid(),status="failed",
                baseline_rss_mb=baseline_rss/MIB)
    try:
        guard=FileGuard(directory,options.get("max_rows",200000),options.get("max_bytes",64*MIB))
        result["preflight_seconds"]=time.perf_counter()-started
        phase="loader_init"; t=time.perf_counter()
        base=create_client_dataloader(directory,expected_client_id=client_id,
            batch_size=options.get("batch_size",128),num_workers=0,verify_checksums=True,
            task_mode=options.get("task_mode","multiclass"))
        result["loader_init_seconds"]=time.perf_counter()-t
        n=len(base.dataset); bs=options.get("batch_size",128); drop=options.get("drop_last",False)
        account=compute_dataloader_accounting(n,bs,drop)
        sampler=OrderedSampler(n,options.get("shuffle",False),options.get("seed",42))
        t=time.perf_counter()
        loader=DataLoader(AuditView(base.dataset),batch_size=bs,sampler=sampler,
                          num_workers=options.get("num_workers",0),drop_last=drop,pin_memory=False)
        result["audit_loader_setup_seconds"]=time.perf_counter()-t
        # A bounded immutable oracle is essential: a second mmap would observe the
        # same live edits and could silently agree with a corrupted batch.
        t=time.perf_counter()
        for name in ("X.npy","y.npy","keys.npy"):
            mapped=np.load(directory/name,mmap_mode="r",allow_pickle=False)
            refs.append(np.array(mapped,copy=True))
            close_mmap(mapped)
        guard.check_content()
        result["oracle_snapshot_seconds"]=time.perf_counter()-t
        result["oracle_snapshot_bytes"]=sum(array.nbytes for array in refs)
        x_ref,y_ref,keys_ref=refs
        seen=np.zeros(n,dtype=bool); digest=hashlib.sha256(); first_batch=None
        phase="iterator_init"; t=time.perf_counter(); iterator=iter(loader)
        result["iterator_init_seconds"]=time.perf_counter()-t
        while True:
            phase="source_snapshot"; guard.check()
            phase="read_batch"; t=time.perf_counter()
            try:
                x,y,indices,keys=next(iterator)
            except StopIteration:
                break
            elapsed=time.perf_counter()-t; read_seconds+=elapsed
            if first_batch is None:
                first_batch=elapsed
            phase="source_snapshot"; guard.check()
            phase="content_validation"
            idx=indices.numpy(); kk=keys.numpy(); b=len(y)
            if x.dtype!=torch.float32 or y.dtype!=torch.int64 or tuple(x.shape)!=(b,18) or tuple(y.shape)!=(b,):
                raise SampleIntegrityError("Batch dtype/shape differs from IDS contract")
            if not 0<b<=bs or len(idx)!=b or np.any(idx<0) or np.any(idx>=n):
                raise SampleIntegrityError("Invalid batch/sample indices")
            if len(np.unique(idx))!=b or seen[idx].any():
                raise SampleIntegrityError("Unexpected duplicate sample index")
            expected_indices=sampler.order[processed:processed+b]
            expected_y=np.asarray(y_ref[idx])
            if options.get("task_mode","multiclass")=="binary":
                expected_y=(expected_y!=0).astype(np.int64)
            if (not np.array_equal(idx,expected_indices) or not np.array_equal(kk,keys_ref[idx]) or
                not np.array_equal(x.numpy(),x_ref[idx]) or not np.array_equal(y.numpy(),expected_y)):
                raise SampleIntegrityError("Batch values/labels/keys differ from the partition oracle")
            if not torch.isfinite(x).all() or torch.any(y<0) or torch.any(y>=base.dataset.num_classes):
                raise SampleIntegrityError("Non-finite features or invalid batch labels")
            seen[idx]=True
            for arr in (idx,kk,x.numpy(),y.numpy()):
                digest.update(arr.tobytes(order="C"))
            processed+=b; batches+=1
            if after_batch is not None:
                after_batch(batches,directory)
            phase="source_snapshot"; guard.check()
        if processed!=account["processed_samples"] or batches!=account["num_batches"] or int(seen.sum())!=processed:
            raise SampleIntegrityError("Lost or unexpected samples/batches")
        phase="checksum_final"; t=time.perf_counter()
        guard.check_content()
        result.update(status="passed",**account,actual_samples=processed,actual_batches=batches,
            first_batch_seconds=first_batch,read_seconds=read_seconds,
            samples_per_second=processed/read_seconds if read_seconds else None,
            batches_per_second=batches/read_seconds if read_seconds else None,
            final_checksum_seconds=time.perf_counter()-t,stream_sha256=digest.hexdigest(),
            unexpected_duplicates=0,missing_samples=0,data_bytes=guard.payload_bytes,
            max_key=int(keys_ref.max()) if n else None,min_key=int(keys_ref.min()) if n else None)
    except Exception as error:
        result["error"]=error_event(error,client_id,phase,directory)
        result.update(actual_samples=processed,actual_batches=batches,read_seconds=read_seconds)
    finally:
        if iterator is not None and hasattr(iterator,"_shutdown_workers"):
            iterator._shutdown_workers()
        if base is not None:
            for name in ("_x","_y","_keys"):
                close_mmap(getattr(base.dataset,name,None))
        for array in refs:
            close_mmap(array)
        result["client_total_seconds"]=time.perf_counter()-started
        result["rss_end_mb"]=psutil.Process().memory_info().rss/MIB
    return result


def _worker(connection,job,options):
    try:
        torch.set_num_threads(1)
        connection.send(dict(event="ready",pid=os.getpid()))
        if connection.recv()!="go":
            return
        connection.send(dict(event="result",result=profile_client(job,options)))
    finally:
        connection.close()


def _rss_tree(pid):
    total=0
    try:
        parent=psutil.Process(pid)
        for process in [parent,*parent.children(recursive=True)]:
            try:
                total+=process.memory_info().rss
            except (psutil.NoSuchProcess,psutil.AccessDenied):
                pass
    except psutil.NoSuchProcess:
        pass
    return total


def _stop_process(process):
    try:
        descendants=psutil.Process(process.pid).children(recursive=True)
    except psutil.NoSuchProcess:
        descendants=[]
    for child in reversed(descendants):
        try:
            child.terminate()
        except psutil.NoSuchProcess:
            pass
    if descendants:
        _,alive=psutil.wait_procs(descendants,timeout=3)
        for child in alive:
            try: child.kill()
            except psutil.NoSuchProcess: pass
    if process.is_alive():
        process.terminate()
    process.join(timeout=5)
    if process.is_alive():
        process.kill(); process.join(timeout=5)


def _run_group(jobs,options):
    context=mp.get_context("spawn")
    timeout=options.get("timeout_seconds",180)
    max_rss=options.get("memory_budget_mb",2048)*MIB
    estimated_processes=len(jobs)*(1+options.get("num_workers",0))
    if psutil.virtual_memory().available < estimated_processes*256*MIB:
        raise ResourceLimitError("Available RAM below conservative process startup reserve")
    processes=[]; pipes=[]; peaks={}; aggregate_peak=0; stop=threading.Event(); violation=[]
    started=time.perf_counter()
    def monitor():
        nonlocal aggregate_peak
        while not stop.wait(.01):
            readings={p.pid:_rss_tree(p.pid) for p in processes if p.pid is not None}
            for pid,rss in readings.items():
                peaks[pid]=max(peaks.get(pid,0),rss)
            total=sum(readings.values()); aggregate_peak=max(aggregate_peak,total)
            if total>max_rss:
                violation.append(total)
                return
    sampler=threading.Thread(target=monitor,daemon=True)
    loading_started=None
    try:
        for job in jobs:
            parent,child=context.Pipe()
            process=context.Process(target=_worker,args=(child,job,options),name="w6-c1-"+job["client_id"])
            process.start(); child.close()
            processes.append(process); pipes.append(parent)
        sampler.start()
        ready=set(); results={}
        deadline=time.monotonic()+timeout
        while len(ready)<len(jobs):
            if violation: raise ResourceLimitError("Measured process-tree RSS exceeded budget")
            if time.monotonic()>deadline: raise TimeoutError("Client startup timed out")
            for i,pipe in enumerate(pipes):
                if i not in ready and pipe.poll(.01):
                    event=pipe.recv()
                    if event.get("event")!="ready": raise RuntimeError("Unexpected worker readiness event")
                    ready.add(i)
                if i not in ready and processes[i].exitcode is not None:
                    raise RuntimeError("Worker exited before readiness")
        startup_seconds=time.perf_counter()-started
        loading_started=time.perf_counter()
        for pipe in pipes: pipe.send("go")
        while len(results)<len(jobs):
            if violation: raise ResourceLimitError("Measured process-tree RSS exceeded budget")
            if time.monotonic()>deadline: raise TimeoutError("Concurrent loader pass timed out")
            for i,pipe in enumerate(pipes):
                if i not in results and pipe.poll(.01):
                    event=pipe.recv()
                    if event.get("event")!="result": raise RuntimeError("Unexpected worker result")
                    results[i]=event["result"]
                    if "error" in results[i]:
                        LOGGER.error(json.dumps(results[i]["error"],ensure_ascii=True))
                if i not in results and processes[i].exitcode is not None:
                    raise RuntimeError("Worker exited without a loader result")
        load_wall=time.perf_counter()-loading_started
        for process in processes:
            process.join(timeout=10)
            if process.is_alive() or process.exitcode!=0:
                raise RuntimeError("Loader process failed to exit cleanly")
        for i,row in results.items():
            row["sampled_peak_process_tree_rss_mb"]=peaks.get(processes[i].pid,0)/MIB
        return dict(clients=[results[i] for i in range(len(jobs))],startup_seconds=startup_seconds,
                    load_wall_seconds=load_wall,group_wall_seconds=time.perf_counter()-started,
                    sampled_peak_sum_rss_mb=aggregate_peak/MIB,
                    pids=[p.pid for p in processes],processes_cleanly_joined=True)
    except BaseException as error:
        error_event(error,"supervisor","process_supervision",";".join(j["path"] for j in jobs))
        raise
    finally:
        stop.set()
        if sampler.is_alive(): sampler.join(timeout=2)
        for process in processes:
            if process.is_alive(): _stop_process(process)
            process.close()
        for pipe in pipes: pipe.close()


def run_mode(jobs, mode="concurrent", options=None):
    options=dict(options or {})
    if not 1<=len(jobs)<=3 or mode not in ("sequential","concurrent"):
        raise ValueError("Only 1..3 clients and sequential/concurrent modes are supported")
    if options.get("num_workers",0) not in (0,1):
        raise ValueError("Bounded benchmark permits only num_workers=0 or 1 per client")
    if options.get("batch_size",128)<1 or options.get("timeout_seconds",180)<=0:
        raise ValueError("Invalid batch size or timeout")
    # Header budgets also run in the parent before any expensive subprocess startup.
    for job in jobs:
        try:
            FileGuard(job["path"],options.get("max_rows",200000),options.get("max_bytes",64*MIB))
        except Exception as error:
            error_event(error,job["client_id"],"parent_preflight",job["path"])
            raise
    groups=[jobs] if mode=="concurrent" else [[job] for job in jobs]
    records=[_run_group(group,options) for group in groups]
    clients=[row for record in records for row in record["clients"]]
    load_wall=sum(r["load_wall_seconds"] for r in records)
    return dict(mode=mode,status="passed" if all(r["status"]=="passed" for r in clients) else "failed",
        configured_clients=len(jobs),max_concurrent_clients=len(jobs) if mode=="concurrent" else 1,
        clients=clients,total_samples=sum(r["actual_samples"] for r in clients),
        load_wall_seconds=load_wall,group_wall_seconds=sum(r["group_wall_seconds"] for r in records),
        startup_seconds=sum(r["startup_seconds"] for r in records),
        aggregate_samples_per_second=sum(r["actual_samples"] for r in clients)/load_wall if load_wall else None,
        sampled_peak_sum_rss_mb=max(r["sampled_peak_sum_rss_mb"] for r in records),
        io_errors=[r["error"] for r in clients if "error" in r],
        processes_cleanly_joined=all(r["processes_cleanly_joined"] for r in records),
        pids=[pid for r in records for pid in r["pids"]])

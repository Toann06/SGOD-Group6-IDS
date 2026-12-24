"""W6-C1 functional, concurrency and controlled I/O tests; no training."""
import errno
import json
import logging
import multiprocessing as mp
import os
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np
import psutil
import pytest
import torch
from src.federated.local_dataloader import LocalClientDataset
from src.w6_c1.fixtures import make_real_prefix,make_synthetic,write_shard
from src.w6_c1.io_probes import run_io_probes
from src.w6_c1.loader_profile import (FileGuard,InputChangedError,ResourceLimitError,
    SampleIntegrityError,profile_client,run_mode)


@pytest.fixture(scope="module",autouse=True)
def limited_threads():
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)

@pytest.fixture
def jobs(tmp_path):
    return make_synthetic(tmp_path/"shards",67)[0]

@pytest.mark.parametrize("batch_size",[1,16,128])
@pytest.mark.parametrize("shuffle",[False,True])
@pytest.mark.parametrize("drop_last",[False,True])
def test_batches_have_exact_values_labels_ids_and_accounting(jobs,batch_size,shuffle,drop_last):
    result=profile_client(jobs[0],dict(batch_size=batch_size,shuffle=shuffle,drop_last=drop_last))
    expected=67//batch_size*batch_size if drop_last else 67
    assert result["status"]=="passed",result
    assert result["actual_samples"]==expected
    assert result["actual_batches"]==(expected//batch_size if drop_last else (67+batch_size-1)//batch_size)
    assert result["unexpected_duplicates"]==result["missing_samples"]==0
    assert result["loader_init_seconds"]>=0 and result["read_seconds"]>=0
    if expected:
        assert result["samples_per_second"]>0


def test_binary_labels_remain_existing_contract(jobs):
    result=profile_client(jobs[1],dict(task_mode="binary",batch_size=11,shuffle=True))
    assert result["status"]=="passed",result
    assert result["actual_samples"]==67


def test_three_disjoint_clients_sequential_and_concurrent_match(jobs):
    options=dict(batch_size=16,shuffle=True,timeout_seconds=90,memory_budget_mb=2048)
    before={p.pid for p in mp.active_children()}
    sequential=run_mode(jobs,"sequential",options)
    concurrent=run_mode(jobs,"concurrent",options)
    assert sequential["status"]==concurrent["status"]=="passed"
    assert concurrent["max_concurrent_clients"]==3 and sequential["max_concurrent_clients"]==1
    assert concurrent["total_samples"]==sequential["total_samples"]==201
    for left,right in zip(sequential["clients"],concurrent["clients"]):
        assert left["stream_sha256"]==right["stream_sha256"]
        assert left["client_id"]==right["client_id"]
        assert right["sampled_peak_process_tree_rss_mb"]>0
    assert concurrent["sampled_peak_sum_rss_mb"]>0
    assert concurrent["processes_cleanly_joined"] and sequential["processes_cleanly_joined"]
    assert {p.pid for p in mp.active_children()}<=before


def test_three_readers_can_share_one_read_only_shard(jobs):
    repeated=[dict(jobs[0]) for _ in range(3)]
    result=run_mode(repeated,"concurrent",dict(batch_size=20,timeout_seconds=90))
    assert result["status"]=="passed"
    assert len({row["stream_sha256"] for row in result["clients"]})==1
    assert len({row["pid"] for row in result["clients"]})==3
    assert result["total_samples"]==201


def test_dataloader_child_worker_reopens_mmaps_after_spawn(jobs):
    result=run_mode(jobs[:1],"concurrent",dict(batch_size=17,num_workers=1,timeout_seconds=90))
    assert result["status"]=="passed",result
    assert result["clients"][0]["actual_samples"]==67
    assert result["processes_cleanly_joined"]


def test_wrong_client_identity_is_rejected_and_logged(jobs,caplog):
    with caplog.at_level(logging.ERROR,logger="sgod.w6_c1.io"):
        result=profile_client(dict(jobs[0],client_id="wrong"))
    assert result["status"]=="failed"
    event=json.loads(caplog.records[-1].message)
    assert event["phase"]=="loader_init"
    assert event["client_id"]=="wrong" and "expected client_id" in event["message"]
    assert event["path"]==jobs[0]["path"]


def test_valid_but_wrong_sample_from_loader_is_not_silently_accepted(jobs):
    original=LocalClientDataset.__getitem__
    def duplicate(self,index):
        return original(self,0 if index==1 else index)
    with patch.object(LocalClientDataset,"__getitem__",duplicate):
        result=profile_client(jobs[0],dict(batch_size=16))
    assert result["status"]=="failed"
    assert result["error"]["exception_type"]=="SampleIntegrityError"
    assert result["error"]["phase"]=="content_validation"


def test_changed_label_file_is_rejected_before_batching(jobs):
    path=Path(jobs[0]["path"])/"y.npy"
    labels=np.load(path);labels[0]=4;np.save(path,labels)
    result=profile_client(jobs[0])
    assert result["status"]=="failed"
    assert "SHA-256 mismatch" in result["error"]["message"]


@pytest.fixture(scope="module")
def probe_results(tmp_path_factory):
    return {row["case"]:row for row in run_io_probes(tmp_path_factory.mktemp("w6_io_faults"))}

@pytest.mark.parametrize("case",["missing_file","empty_file","corrupt_file","wrong_path",
    "permission_denied","changed_during_read","inaccessible_during_read","oversized_header"])
def test_io_errors_detected_without_training_or_silent_output(probe_results,case):
    result=probe_results[case]
    assert result["status"]=="passed",result
    assert result["error"]["path"] and result["error"]["phase"]
    if case=="permission_denied":
        assert result["error"]["errno"]==errno.EACCES
    if case in ("changed_during_read","inaccessible_during_read"):
        assert result["actual_samples"]==4


def test_huge_declared_array_rejected_before_np_load(jobs):
    path=Path(jobs[0]["path"])/"X.npy"
    with path.open("wb") as stream:
        np.lib.format.write_array_header_1_0(stream,dict(descr="<f4",fortran_order=False,shape=(10**12,18)))
    with patch("numpy.load",side_effect=AssertionError("must not allocate/open mmap")):
        with pytest.raises(ResourceLimitError):
            FileGuard(jobs[0]["path"])


def test_small_explicit_budget_refuses_input(jobs):
    with pytest.raises(ResourceLimitError):
        FileGuard(jobs[0]["path"],max_bytes=8)


def test_timeout_cleans_all_spawned_clients(jobs):
    before={p.pid for p in mp.active_children()}
    with pytest.raises(TimeoutError):
        run_mode(jobs,"concurrent",dict(timeout_seconds=.01))
    assert {p.pid for p in mp.active_children()}<=before


def test_measured_ram_budget_stops_children(jobs):
    before={p.pid for p in mp.active_children()}
    with pytest.raises(ResourceLimitError):
        run_mode(jobs,"concurrent",dict(memory_budget_mb=1,timeout_seconds=90))
    assert {p.pid for p in mp.active_children()}<=before


def test_same_size_input_edit_is_detected_by_stat_guard(jobs):
    guard=FileGuard(jobs[0]["path"])
    target=Path(jobs[0]["path"])/"X.npy"; stat=target.stat()
    with target.open("r+b") as stream:
        stream.seek(-1,2);stream.write(b"x")
    os.utime(target,ns=(stat.st_atime_ns,stat.st_mtime_ns+1000000000))
    with pytest.raises(InputChangedError):
        guard.check()


def test_real_fixture_prefix_reuses_encoder_without_modifying_sources(tmp_path):
    from tests.federated.test_client_materializer_and_alignment import _make_synthetic_workspace
    raw,_,_=_make_synthetic_workspace(tmp_path)
    before={p.name:p.read_bytes() for p in raw.iterdir() if p.is_file()}
    jobs,source=make_real_prefix(tmp_path/"real_fixture",raw,3)
    assert source["kind"]=="real_hcrl_prefix"  # fixture-format integration, not real production metrics
    assert len(jobs)==3
    for job in jobs:
        assert profile_client(job)["status"]=="passed"
    assert before=={p.name:p.read_bytes() for p in raw.iterdir() if p.is_file()}


def test_native_loader_does_not_revalidate_live_label_edits_but_guard_does(jobs):
    from src.w6_c1.loader_profile import close_mmap
    directory=Path(jobs[0]["path"])
    native=LocalClientDataset(directory)
    guard=FileGuard(directory)
    original=int(native[4][1])
    labels=np.lib.format.open_memmap(directory/"y.npy",mode="r+")
    labels[4]=(original+1)%5;labels.flush();close_mmap(labels)
    # Characterize the existing loader honestly; this is not a production fix.
    assert int(native[4][1])==(original+1)%5
    # Windows mmap writes may not update stat timestamps until handles close.
    with pytest.raises(InputChangedError):
        guard.check_content()
    for name in ("_x","_y","_keys"):
        close_mmap(getattr(native,name))


def test_live_mmap_edit_is_caught_by_frozen_oracle_even_without_stat_change(jobs):
    from src.w6_c1.loader_profile import close_mmap
    def edit(number,directory):
        if number==1:
            labels=np.lib.format.open_memmap(directory/"y.npy",mode="r+")
            labels[4]=(int(labels[4])+1)%5;labels.flush();close_mmap(labels)
    result=profile_client(jobs[0],dict(batch_size=4),after_batch=edit)
    assert result["status"]=="failed"
    assert result["actual_samples"]==4
    assert result["error"]["exception_type"] in ("InputChangedError","SampleIntegrityError")


def _crash_after_readiness(connection,job,options):
    connection.send(dict(event="ready",pid=os.getpid()))
    connection.recv()
    os._exit(7)


def test_abnormal_worker_exit_is_logged_and_cleaned(jobs,monkeypatch,caplog):
    import src.w6_c1.loader_profile as module
    before={p.pid for p in mp.active_children()}
    monkeypatch.setattr(module,"_worker",_crash_after_readiness)
    with caplog.at_level(logging.ERROR,logger="sgod.w6_c1.io"):
        with pytest.raises((EOFError,RuntimeError)):
            run_mode(jobs[:1],"concurrent",dict(timeout_seconds=90))
    assert {p.pid for p in mp.active_children()}<=before
    assert any(json.loads(record.message)["phase"]=="process_supervision" for record in caplog.records)


def test_child_io_error_is_forwarded_to_parent_log(jobs,caplog):
    bad=dict(jobs[0],client_id="wrong")
    with caplog.at_level(logging.ERROR,logger="sgod.w6_c1.io"):
        result=run_mode([bad],"concurrent",dict(timeout_seconds=90))
    assert result["status"]=="failed" and len(result["io_errors"])==1
    assert result["processes_cleanly_joined"]
    events=[json.loads(record.message) for record in caplog.records]
    assert any(e["client_id"]=="wrong" and e["phase"]=="loader_init" for e in events)

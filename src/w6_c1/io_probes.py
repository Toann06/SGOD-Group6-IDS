"""Controlled fault injection restricted to newly created temporary fixture shards."""
import errno
import os
from pathlib import Path
from unittest.mock import patch
import numpy as np
from src.federated.local_dataloader import LocalClientDataset
from src.w6_c1.fixtures import make_synthetic
from src.w6_c1.loader_profile import profile_client


def run_io_probes(temporary_root):
    results=[]
    cases=("missing_file","empty_file","corrupt_file","wrong_path","permission_denied",
           "changed_during_read","inaccessible_during_read","oversized_header")
    for case in cases:
        jobs,_=make_synthetic(Path(temporary_root)/case,17)
        job=jobs[0]; directory=Path(job["path"]); target=directory/"X.npy"
        callback=None
        if case=="missing_file": target.unlink()
        elif case=="empty_file": target.write_bytes(b"")
        elif case=="corrupt_file": target.write_bytes(b"not an NPY file")
        elif case=="wrong_path": job=dict(job,path=str(directory/"not_a_directory"))
        elif case=="oversized_header":
            with target.open("wb") as stream:
                np.lib.format.write_array_header_1_0(stream,dict(descr="<f4",fortran_order=False,shape=(10**12,18)))
        elif case=="changed_during_read":
            def callback(number,folder):
                if number==1:
                    path=folder/"X.npy"; stat=path.stat()
                    with path.open("r+b") as stream:
                        stream.seek(-1,2); old=stream.read(1); stream.seek(-1,2)
                        stream.write(bytes([old[0]^1]))
                    os.utime(path,ns=(stat.st_atime_ns,stat.st_mtime_ns+1000000000))
        if case=="permission_denied":
            original=Path.open
            def denied(path,*args,**kwargs):
                if path.resolve()==target.resolve():
                    raise PermissionError(errno.EACCES,"Simulated read permission denial",str(path))
                return original(path,*args,**kwargs)
            with patch.object(Path,"open",denied):
                result=profile_client(job,dict(batch_size=4))
        elif case=="inaccessible_during_read":
            original_getitem=LocalClientDataset.__getitem__
            def inaccessible(self,index):
                if index>=4:
                    raise OSError(errno.EIO,"Simulated storage access failure after first batch",str(target))
                return original_getitem(self,index)
            with patch.object(LocalClientDataset,"__getitem__",inaccessible):
                result=profile_client(job,dict(batch_size=4))
        else:
            result=profile_client(job,dict(batch_size=4),after_batch=callback)
        expected={"missing_file":"FileNotFoundError","empty_file":"ValueError","corrupt_file":"ValueError",
            "wrong_path":"FileNotFoundError","permission_denied":"PermissionError",
            "changed_during_read":"InputChangedError","inaccessible_during_read":"OSError",
            "oversized_header":"ResourceLimitError"}[case]
        observed=result.get("error",{}).get("exception_type")
        results.append(dict(case=case,status="passed" if result["status"]=="failed" and observed==expected else "failed",
            expected_error=expected,observed_error=observed,actual_samples=result["actual_samples"],
            simulated=case in ("permission_denied","inaccessible_during_read","oversized_header"),
            error=result.get("error")))
    return results

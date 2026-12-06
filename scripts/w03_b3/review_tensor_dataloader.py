#!/usr/bin/env python3
"""Audit a C2 tensor/batch export before FL-client partitioning."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np

def fail(errors, condition, message):
    if not condition: errors.append(message)

def load_metadata(path):
    with path.open(newline="", encoding="utf-8") as handle: return list(csv.DictReader(handle))

def review(input_dir):
    report_path=input_dir/"report.json"; x_path=input_dir/"X.npy"; y_path=input_dir/"y.npy"; metadata_path=input_dir/"metadata.csv"; errors=[]
    for item in (report_path,x_path,y_path,metadata_path): fail(errors,item.is_file(),f"missing required export file: {item.name}")
    if errors: return {"status":"FAIL","errors":errors}
    report=json.loads(report_path.read_text(encoding="utf-8")); x=np.load(x_path,allow_pickle=False); y=np.load(y_path,allow_pickle=False); metadata=load_metadata(metadata_path); features=report.get("feature_order",[])
    fail(errors,x.ndim==2,"X must be rank-2"); fail(errors,y.ndim==1,"y must be rank-1"); fail(errors,str(x.dtype)=="float32",f"X dtype must be float32, got {x.dtype}"); fail(errors,str(y.dtype)=="int64",f"y dtype must be int64, got {y.dtype}")
    fail(errors,x.shape[0]==y.shape[0]==len(metadata),"X/y/metadata row counts differ"); fail(errors,x.shape[1]==len(features),"X feature count differs from report feature_order"); fail(errors,np.isfinite(x).all(),"X contains NaN or Inf")
    fail(errors,list(x.shape)==report.get("X_shape"),"X shape differs from report"); fail(errors,list(y.shape)==report.get("y_shape"),"y shape differs from report"); fail(errors,str(x.dtype)==report.get("X_dtype"),"X dtype differs from report"); fail(errors,str(y.dtype)==report.get("y_dtype"),"y dtype differs from report")
    mapped=np.asarray([int(row["mapped_label"]) for row in metadata],dtype=np.int64); fail(errors,np.array_equal(y,mapped),"metadata mapped_label differs from y")
    ids=[(r.get("source_file",""),r.get("source_line","")) for r in metadata]; fail(errors,len(ids)==len(set(ids)),"duplicate observation identity in metadata")
    bx_all=[]; by_all=[]; batches=input_dir/"batches"
    for item in report.get("batches",[]):
        index=int(item["batch"]); xp=batches/f"X_batch_{index:04d}.npy"; yp=batches/f"y_batch_{index:04d}.npy"; fail(errors,xp.is_file() and yp.is_file(),f"missing batch {index}")
        if xp.is_file() and yp.is_file():
            bx=np.load(xp,allow_pickle=False); by=np.load(yp,allow_pickle=False); fail(errors,list(bx.shape)==item["X_shape"] and list(by.shape)==item["y_shape"],f"batch {index} shape differs from report"); fail(errors,bx.dtype==x.dtype and by.dtype==y.dtype,f"batch {index} dtype differs from full tensor"); fail(errors,np.isfinite(bx).all(),f"batch {index} contains NaN or Inf"); bx_all.append(bx); by_all.append(by)
    if bx_all: fail(errors,np.array_equal(x,np.concatenate(bx_all)),"concatenated X batches do not reconstruct X"); fail(errors,np.array_equal(y,np.concatenate(by_all)),"concatenated y batches do not reconstruct y")
    else: errors.append("no batches declared")
    fail(errors,len(bx_all)==report.get("n_batches"),"actual batch count differs from report")
    blockers=["18-row stratified smoke sample is not a full partition corpus","approved global train/val/test split and purge policy are absent","train-only or federated scaling contract is absent","DEC-002/DEC-003/DEC-004/DEC-008 remain pending approval"]
    return {"status":"PASS" if not errors else "FAIL","errors":errors,"tensor_batch_contract_pass":not errors,"partition_ready":False,"partition_blockers":blockers,"profile":report.get("profile"),"profile_status":report.get("profile_status"),"feature_order":features,"X_shape":list(x.shape),"X_dtype":str(x.dtype),"y_shape":list(y.shape),"y_dtype":str(y.dtype),"n_batches":len(bx_all)}

def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--input-dir",required=True,type=Path); parser.add_argument("--output",required=True,type=Path); args=parser.parse_args(); result=review(args.input_dir); args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    if result["status"]!="PASS": raise SystemExit("review failed; see output report")
if __name__=="__main__": main()

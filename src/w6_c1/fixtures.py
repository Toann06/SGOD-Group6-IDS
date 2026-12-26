"""Temporary benchmark fixtures; reuse the canonical HCRL frame encoder."""
from pathlib import Path
import hashlib
import itertools
import json
import numpy as np
from src.federated.client_materializer import parse_raw_hcrl_line
from src.federated.packed_validator import DEFAULT_CLASSES, DEFAULT_SOURCES
from src.preprocessing.feature_extraction import FRAME_FEATURES_WITH_ID


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def write_shard(directory, client_id, x, y, keys, provenance):
    directory = Path(directory)
    directory.mkdir(parents=True,exist_ok=False)
    for name,value in (("X",x),("y",y),("keys",keys)):
        np.save(directory/(name+".npy"),value,allow_pickle=False)
    manifest = dict(schema_version="1.0.0",feature_profile="hcrl_frame_18",n_features=18,
        feature_order=list(FRAME_FEATURES_WITH_ID),source_line_base=0,num_classes=5,
        class_order=list(DEFAULT_CLASSES),client_id=client_id,scenario="w6_c1_controlled_sample",
        num_samples=len(y),is_sampled_smoke=True,provenance=provenance,
        dataset_identity_hash=hashlib.sha256(json.dumps(provenance,sort_keys=True).encode()).hexdigest(),
        artifact_sha256={name:sha_file(directory/name) for name in ("X.npy","y.npy","keys.npy")})
    (directory/"client_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    return dict(client_id=client_id,path=str(directory.resolve()))


def make_synthetic(root, rows_per_client=4099):
    if not 1 <= rows_per_client <= 200000:
        raise ValueError("Synthetic fixture limited to 1..200000 rows/client")
    jobs = []
    provenance = dict(kind="synthetic",seed=42,representative_of_real_data=False)
    for cid in range(3):
        rng = np.random.default_rng(42+cid)
        x = np.zeros((rows_per_client,18),dtype=np.float32)
        x[:,0] = np.arange(rows_per_client)%2048
        x[:,1] = 8
        x[:,2:10] = rng.integers(0,256,size=(rows_per_client,8))
        x[:,10:18] = 1
        y = ((np.arange(rows_per_client)+cid)%5).astype(np.int64)
        keys = (np.int64(cid)<<np.int64(32)) | np.arange(rows_per_client,dtype=np.int64)
        jobs.append(write_shard(Path(root)/f"client-{cid:02d}",f"client-{cid:02d}",x,y,keys,provenance))
    return jobs,provenance


def make_real_prefix(root, raw_dir, lines_per_source=6000):
    if not 3 <= lines_per_source <= 20000:
        raise ValueError("Real prefix limited to 3..20000 physical lines/source")
    raw_dir = Path(raw_dir).resolve(strict=True)
    samples, sources = [], []
    for sid,name in enumerate(DEFAULT_SOURCES):
        path = raw_dir/name
        before = path.stat()
        digest = hashlib.sha256(); count = 0
        with path.open("rb") as stream:
            for line_no,raw in enumerate(itertools.islice(stream,lines_per_source)):
                digest.update(raw)
                text = raw.decode("utf-8-sig" if line_no==0 else "utf-8")
                features,_,label = parse_raw_hcrl_line(text,name,line_no)
                samples.append((np.int64((sid<<32)|line_no),features,label))
                count += 1
        after = path.stat()
        if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
            raise OSError("Raw source changed during prefix read: "+str(path))
        sources.append(dict(path=str(path),physical_lines_read=count,prefix_sha256=digest.hexdigest(),
                            file_size_bytes=before.st_size,mtime_ns=before.st_mtime_ns))
    if len(samples)<3:
        raise ValueError("Not enough real samples for three clients")
    provenance = dict(kind="real_hcrl_prefix",sources=sources,
        partition_policy="Round-robin of sorted source/line keys; controlled disjoint sample, not official B1 partitions",
        prefix_only=True,representative_of_full_dataset=False)
    jobs=[]
    for cid in range(3):
        selected = samples[cid::3]
        keys = np.array([r[0] for r in selected],dtype=np.int64)
        x = np.array([r[1] for r in selected],dtype=np.float32)
        y = np.array([r[2] for r in selected],dtype=np.int64)
        jobs.append(write_shard(Path(root)/f"client-{cid:02d}",f"client-{cid:02d}",x,y,keys,provenance))
    return jobs,provenance

"""Clean HCRL raw frames and export the A2 frame profile with B2 train-scaled IAT."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.c1_cleaner import SOURCES, clean
from src.preprocessing.feature_extraction import BYTE_COLS, FRAME_FEATURES_WITH_ID, extract_frame_features
from src.preprocessing.segment_utils import segment_context
from src.preprocessing.split_strategy import assign_split_groups


SPLITS = ("train", "val", "test")
ASSIGNMENTS = (*SPLITS, "purged", "excluded_shared_tail")
METADATA = ["timestamp", "source_file", "source_line", "attack_type", "label_provenance"]
MULTICLASS = {"normal": 0, "dos": 1, "fuzzy": 2, "gear": 3, "rpm": 4}
CHUNK_ROWS = 64_000
HEX_VALUES = {f"{i:02x}": i for i in range(256)}


@dataclass
class SourcePlan:
    split: np.ndarray
    iat: np.ndarray


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def plan_splits(frames, sources):
    """Only timestamps and provenance of one source need a full B2 split at once."""
    plans = []
    counts = Counter()
    scaler = StandardScaler()
    with pd.read_csv(frames, usecols=["timestamp", "source_file", "source_line"],
                     dtype={"timestamp": "float64"}, float_precision="round_trip", iterator=True) as reader:
        for source in sources:
            if not source["valid"]:
                raise ValueError(f"{source['source_file']}: zero valid frames ({source['error_reasons']})")
            rows = reader.get_chunk(source["valid"])
            if not rows["source_file"].eq(source["source_file"]).all():
                raise ValueError("Source order differs from the cleaner summary")
            backwards = rows["timestamp"].diff().lt(0)
            if backwards.any():
                line = rows.loc[backwards, "source_line"].iloc[0]
                raise ValueError(f"{source['source_file']}:{line}: timestamp moves backwards")
            assigned = assign_split_groups(rows)
            # Missing physical observations also break adjacency for the IAT.
            assigned["segment_id"] = rows["source_line"].diff().ne(1).cumsum()
            iat = segment_context(assigned)[2]
            codes = pd.Categorical(assigned["split"], categories=ASSIGNMENTS).codes
            if (codes < 0).any():
                raise ValueError("Unexpected split from B2")
            counts.update({name: int(n) for name, n in
                           zip(ASSIGNMENTS, np.bincount(codes, minlength=len(ASSIGNMENTS)))})
            train_iat = iat[assigned["split"].eq("train") & iat.notna()].to_numpy()
            if train_iat.size:
                scaler.partial_fit(train_iat.reshape(-1, 1))
            plans.append(SourcePlan(codes, iat.to_numpy()))
    if not hasattr(scaler, "mean_"):
        raise ValueError("Train has no adjacent frames with a valid IAT to fit StandardScaler")
    return plans, counts, scaler


def open_npy(stack, path, shape, dtype):
    """Stream row-major arrays in final NPY format after split sizes are known."""
    stream = stack.enter_context(path.open("xb"))
    np.lib.format.write_array_header_1_0(stream, {
        "descr": np.dtype(dtype).str, "fortran_order": False, "shape": shape,
    })
    return stream


class SplitWriter:
    def __init__(self, stack, folder, rows):
        folder.mkdir()
        self.x = open_npy(stack, folder / "X.npy", (rows, len(FRAME_FEATURES_WITH_ID)), np.float32)
        self.y = open_npy(stack, folder / "y.npy", (rows,), np.int64)
        self.counts = Counter()
        self.csv = {}
        schemas = {
            "features_with_label": [*FRAME_FEATURES_WITH_ID, "mapped_label"],
            "metadata": [*METADATA, "mapped_label"],
            "timing": ["iat", "iat_scaled"],
        }
        for name, columns in schemas.items():
            stream = stack.enter_context((folder / f"{name}.csv").open("x", encoding="utf-8-sig", newline=""))
            pd.DataFrame(columns=columns).to_csv(stream, index=False)
            self.csv[name] = stream

    def append(self, rows, features, iat, scaler, mode):
        labels = rows["label"] if mode == "binary" else rows["attack_type"].map(MULTICLASS)
        y = labels.to_numpy(dtype=np.int64)
        features.to_numpy(dtype=np.float32).tofile(self.x)
        y.tofile(self.y)
        features.assign(mapped_label=y).to_csv(self.csv["features_with_label"], index=False, header=False)
        rows[METADATA].assign(mapped_label=y).to_csv(self.csv["metadata"], index=False, header=False)
        scaled = np.full(len(iat), np.nan)
        valid = np.isfinite(iat)
        if valid.any():
            scaled[valid] = scaler.transform(iat[valid, None]).ravel()
        pd.DataFrame({"iat": iat, "iat_scaled": scaled}).to_csv(self.csv["timing"], index=False, header=False)
        self.counts.update({int(k): int(v) for k, v in labels.value_counts().items()})


def export_frames(frames, run, plans, counts, scaler, mode):
    with ExitStack() as stack:
        writers = {s: SplitWriter(stack, run / s, counts[s]) for s in SPLITS}
        reader = stack.enter_context(pd.read_csv(frames, dtype=str, keep_default_na=False, iterator=True))
        for plan in plans:
            for start in range(0, len(plan.split), CHUNK_ROWS):
                codes = plan.split[start:start + CHUNK_ROWS]
                iat = plan.iat[start:start + len(codes)]
                rows = reader.get_chunk(len(codes))
                # B2 expects numeric payload values. Decode even digit-only hex as base 16.
                for col in BYTE_COLS:
                    rows[col] = rows[col].map(HEX_VALUES)
                features = extract_frame_features(rows)
                if list(features) != FRAME_FEATURES_WITH_ID:
                    raise ValueError("Unexpected B2 frame feature order")
                for code, split in enumerate(SPLITS):
                    keep = codes == code
                    if keep.any():
                        writers[split].append(rows.loc[keep], features.loc[keep], iat[keep], scaler, mode)
    return {s: writers[s].counts for s in SPLITS}


def read_npy_header(stream, shape, dtype):
    if np.lib.format.read_magic(stream) != (1, 0):
        raise ValueError(f"{stream.name}: expected NPY 1.0")
    actual, fortran, actual_dtype = np.lib.format.read_array_header_1_0(stream)
    if actual != shape or fortran or actual_dtype != dtype:
        raise ValueError(f"{stream.name}: unexpected tensor shape, layout or dtype")


def export_batches(folder, size, label_counts, mode, expected_rows):
    if sum(label_counts.values()) != expected_rows:
        raise ValueError(f"{folder.name}: exported count differs from split plan")
    batches = []
    width = len(FRAME_FEATURES_WITH_ID)
    batch_dir = folder / "batches"
    batch_dir.mkdir()
    with (folder / "X.npy").open("rb") as x, (folder / "y.npy").open("rb") as y:
        read_npy_header(x, (expected_rows, width), np.float32)
        read_npy_header(y, (expected_rows,), np.int64)
        for index, start in enumerate(range(0, expected_rows, size), 1):
            n = min(size, expected_rows - start)
            xb = np.fromfile(x, np.float32, n * width).reshape(n, width)
            yb = np.fromfile(y, np.int64, n).reshape(n)
            np.save(batch_dir / f"X_batch_{index:04d}.npy", xb)
            np.save(batch_dir / f"y_batch_{index:04d}.npy", yb)
            batches.append({"batch": index, "rows": n, "X_shape": list(xb.shape), "y_shape": list(yb.shape)})
        if x.read(1) or y.read(1):
            raise ValueError(f"{folder.name}: extra rows at end of NPY")
    write_json(folder / "report.json", {
        "schema_version": "1.0.0", "profile": "hcrl_frame_18", "rows": expected_rows,
        "feature_order": FRAME_FEATURES_WITH_ID, "n_features": width, "label_mode": mode,
        "label_mapping": {"mode": mode, "source_column": "label" if mode == "binary" else "attack_type",
                          "mapping": {"Normal": 0, "Attack": 1} if mode == "binary" else MULTICLASS},
        "label_counts": label_counts, "X_dtype": "float32", "X_shape": [expected_rows, width],
        "y_dtype": "int64", "y_shape": [expected_rows], "batch_size": size,
        "n_batches": len(batches), "batches": batches,
    })


def run_pipeline(input_dir: Path, output_dir: Path, batch_size=8192, label_mode="binary", strict=False):
    if batch_size < 1 or label_mode not in ("binary", "multiclass"):
        raise ValueError("Expected positive batch size and binary or multiclass labels")
    raw, out = input_dir.resolve(), output_dir.resolve()
    if not raw.is_dir():
        raise ValueError(f"Input directory not found or not a directory: {raw}")
    if out.exists() or out.is_relative_to(raw):
        raise ValueError(f"Choose a new output directory outside raw input: {out}")
    for name in SOURCES:
        if not (raw / name).is_file():
            raise FileNotFoundError(f"Missing input file: {raw / name}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".w3-c1-") as temp:
        run = Path(temp) / "run"
        run.mkdir()
        summary = clean(raw, run / "clean")
        rejected = summary["totals"]["invalid"]
        if rejected:
            message = f"{rejected} rejected rows: {summary['error_reasons']}"
            with (run / "clean/errors.csv").open(encoding="utf-8", newline="") as errors:
                first = next(csv.DictReader(errors))
            message += f". First: {first['source_file']}:{first['source_line']} ({first['reason']})"
            if strict:
                raise ValueError(message)
            print(f"Warning: {message}. See clean/errors.csv.", file=sys.stderr)
        frames = run / "clean" / "frames.csv"
        plans, counts, scaler = plan_splits(frames, summary["files"])
        labels = export_frames(frames, run, plans, counts, scaler, label_mode)
        for split in SPLITS:
            if not counts[split]:
                print(f"Warning: {split} is empty under the B2 split policy.", file=sys.stderr)
            export_batches(run / split, batch_size, labels[split], label_mode, counts[split])
        write_json(run / "scaler.json", {
            "feature": "global_iat", "unit": "seconds", "fit_split": "train",
            "n_samples_seen": int(scaler.n_samples_seen_), "mean": scaler.mean_[0],
            "var": scaler.var_[0], "scale": scaler.scale_[0],
        })
        report = {"input": str(raw), "clean": summary["totals"], "splits": dict(counts),
                  "strategy": "purged_temporal", "shared_tail_policy": "exclude"}
        write_json(run / "summary.json", report)
        run.rename(out)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory containing the five HCRL raw files")
    parser.add_argument("--output-dir", type=Path, required=True, help="New run directory outside the input directory")
    parser.add_argument("--batch-size", type=int, default=8192, help="Rows per exported NPY batch (default 8192)")
    parser.add_argument("--label-mode", choices=("binary", "multiclass"), default="binary")
    parser.add_argument("--strict", action="store_true", help="Fail the run if the cleaner rejects any physical line")
    args = parser.parse_args(argv)
    try:
        report = run_pipeline(args.input_dir, args.output_dir, args.batch_size, args.label_mode, args.strict)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"W3-C1: {exc}\n")
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Memory-mapped PyTorch Dataset and DataLoader factory for SGOD-P2-W05-B2 (REQ-05)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.federated.packed_validator import DEFAULT_CLASSES
from src.preprocessing.feature_extraction import FRAME_FEATURES_WITH_ID

BINARY_CLASSES: Tuple[str, ...] = ("normal", "attack")
SUPPORTED_TASK_MODES: Tuple[str, ...] = ("multiclass", "binary")
_CHUNK_ROWS = 65_536


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def _validate_non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    return value


def _sha256_file_stream(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dataloader_accounting(
    n_k: int,
    batch_size: int,
    drop_last: bool,
) -> Dict[str, int | bool]:
    """Return exact sample vs batch accounting without conflating n_k and processed_samples."""
    _validate_non_negative_int(n_k, "n_k")
    _validate_positive_int(batch_size, "batch_size")
    if not isinstance(drop_last, bool):
        raise ValueError(f"drop_last must be bool, got {drop_last!r}")

    if n_k == 0:
        num_batches = 0
        processed_samples = 0
    elif drop_last:
        num_batches = n_k // batch_size
        processed_samples = num_batches * batch_size
    else:
        num_batches = (n_k + batch_size - 1) // batch_size
        processed_samples = n_k

    return {
        "n_k": n_k,
        "batch_size": batch_size,
        "drop_last": drop_last,
        "num_batches": num_batches,
        "processed_samples": processed_samples,
        "dropped_samples": n_k - processed_samples,
    }


class LocalClientDataset(Dataset[Tuple[torch.Tensor, torch.Tensor]]):
    """Read-only memory-mapped PyTorch Dataset for a single materialized client shard."""

    def __init__(
        self,
        client_dir: Path | str,
        *,
        task_mode: str = "multiclass",
        expected_client_id: Optional[str] = None,
        expected_scenario: Optional[str] = None,
        expected_dataset_hash: Optional[str] = None,
        expected_index_fingerprint: Optional[str] = None,
        allow_empty_client: bool = False,
        verify_checksums: bool = True,
        expected_n_features: int = len(FRAME_FEATURES_WITH_ID),
        expected_feature_order: Sequence[str] = FRAME_FEATURES_WITH_ID,
    ) -> None:
        if task_mode not in SUPPORTED_TASK_MODES:
            raise ValueError(f"Unsupported task_mode {task_mode!r}; expected {SUPPORTED_TASK_MODES}")

        cdir = Path(client_dir)
        req_files = ("X.npy", "y.npy", "keys.npy", "client_manifest.json")
        missing = [name for name in req_files if not (cdir / name).is_file()]
        if missing:
            raise FileNotFoundError(f"{cdir}: missing required client files {missing}")

        try:
            manifest = json.loads((cdir / "client_manifest.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"{cdir}: corrupted client_manifest.json ({exc})") from exc
        if not isinstance(manifest, dict):
            raise ValueError(f"{cdir}: client_manifest.json must be a JSON object")

        if manifest.get("schema_version") != "1.0.0" or manifest.get("feature_profile") != "hcrl_frame_18":
            raise ValueError(
                f"{cdir}: incompatible schema_version/feature_profile "
                f"({manifest.get('schema_version')!r}, {manifest.get('feature_profile')!r})"
            )
        if manifest.get("n_features") != expected_n_features or manifest.get("feature_order") != list(expected_feature_order):
            raise ValueError(f"{cdir}: feature schema/order mismatch in client_manifest.json")
        if manifest.get("source_line_base") != 0:
            raise ValueError(f"{cdir}: expected source_line_base=0, got {manifest.get('source_line_base')!r}")
        if manifest.get("num_classes") != len(DEFAULT_CLASSES) or manifest.get("class_order") != list(DEFAULT_CLASSES):
            raise ValueError(f"{cdir}: global multiclass contract mismatch in client_manifest.json")

        client_id = manifest.get("client_id")
        if not isinstance(client_id, str) or not client_id.strip():
            raise ValueError(f"{cdir}: invalid client_id in client_manifest.json")
        if expected_client_id is not None and client_id != expected_client_id:
            raise ValueError(f"{cdir}: expected client_id={expected_client_id!r}, got {client_id!r}")

        scenario = manifest.get("scenario")
        if expected_scenario is not None and scenario != expected_scenario:
            raise ValueError(f"{cdir}: expected scenario={expected_scenario!r}, got {scenario!r}")

        if expected_dataset_hash is not None and manifest.get("dataset_identity_hash") != expected_dataset_hash:
            raise ValueError(f"{cdir}: dataset_identity_hash mismatch")
        if (
            expected_index_fingerprint is not None
            and manifest.get("input_index_fingerprint_sha256") != expected_index_fingerprint
        ):
            raise ValueError(f"{cdir}: input_index_fingerprint_sha256 mismatch")

        declared_n = manifest.get("num_samples")
        if isinstance(declared_n, bool) or not isinstance(declared_n, int) or declared_n < 0:
            raise ValueError(f"{cdir}: invalid num_samples {declared_n!r}")

        if verify_checksums:
            checksums = manifest.get("artifact_sha256")
            if not isinstance(checksums, dict):
                raise ValueError(f"{cdir}: missing artifact_sha256 in client_manifest.json")
            for fname in ("X.npy", "y.npy", "keys.npy"):
                exp_hash = checksums.get(fname)
                if not isinstance(exp_hash, str):
                    raise ValueError(f"{cdir}: missing artifact_sha256 for {fname}")
                actual_hash = _sha256_file_stream(cdir / fname)
                if actual_hash != exp_hash.lower():
                    raise ValueError(f"{cdir}: SHA-256 mismatch for {fname}")

        self._x_path = cdir / "X.npy"
        self._y_path = cdir / "y.npy"
        self._keys_path = cdir / "keys.npy"
        self._x: Optional[np.ndarray] = None
        self._y: Optional[np.ndarray] = None
        self._keys: Optional[np.ndarray] = None
        self._open_mmaps()
        assert self._x is not None and self._y is not None and self._keys is not None

        if self._x.shape != (declared_n, expected_n_features) or self._x.dtype != np.float32:
            raise ValueError(
                f"{cdir}: invalid X.npy shape/dtype {self._x.shape} {self._x.dtype}, "
                f"expected ({declared_n}, {expected_n_features}) float32"
            )
        if self._y.shape != (declared_n,) or self._y.dtype != np.int64:
            raise ValueError(
                f"{cdir}: invalid y.npy shape/dtype {self._y.shape} {self._y.dtype}, "
                f"expected ({declared_n},) int64"
            )
        if self._keys.shape != (declared_n,) or self._keys.dtype != np.int64:
            raise ValueError(
                f"{cdir}: invalid keys.npy shape/dtype {self._keys.shape} {self._keys.dtype}, "
                f"expected ({declared_n},) int64"
            )
        if declared_n == 0 and not allow_empty_client:
            raise ValueError(f"{cdir}: empty client dataset rejected (allow_empty_client=False)")

        # Validate finiteness, class bounds, and strict key ascending order in bounded chunks
        prev_last_key: Optional[int] = None
        canonical_c = len(DEFAULT_CLASSES)
        for start in range(0, declared_n, _CHUNK_ROWS):
            end = start + _CHUNK_ROWS
            x_chunk = self._x[start:end]
            y_chunk = self._y[start:end]
            k_chunk = self._keys[start:end]
            if not bool(np.isfinite(x_chunk).all()):
                raise ValueError(f"{cdir}: non-finite values detected in X.npy")
            if int(y_chunk.min()) < 0 or int(y_chunk.max()) >= canonical_c:
                raise ValueError(
                    f"{cdir}: invalid class IDs in y.npy outside [0, {canonical_c - 1}]"
                )
            if prev_last_key is not None and int(k_chunk[0]) <= prev_last_key:
                raise ValueError(f"{cdir}: keys.npy not strictly ascending across chunk boundary")
            if len(k_chunk) > 1 and bool(np.any(np.diff(k_chunk) <= 0)):
                raise ValueError(f"{cdir}: keys.npy contains duplicate or unsorted keys")
            prev_last_key = int(k_chunk[-1])

        self._client_dir = cdir
        self._length = declared_n
        self.task_mode = task_mode
        self.client_id = client_id
        self.scenario = scenario
        self.n_features = expected_n_features
        self.feature_order = tuple(expected_feature_order)
        self.num_classes = len(DEFAULT_CLASSES) if task_mode == "multiclass" else len(BINARY_CLASSES)
        self.class_order = DEFAULT_CLASSES if task_mode == "multiclass" else BINARY_CLASSES
        self.is_sampled_smoke = bool(manifest.get("is_sampled_smoke", False))
        self.manifest = manifest

    def _open_mmaps(self) -> None:
        try:
            self._x = np.load(self._x_path, mmap_mode="r", allow_pickle=False)
            self._y = np.load(self._y_path, mmap_mode="r", allow_pickle=False)
            self._keys = np.load(self._keys_path, mmap_mode="r", allow_pickle=False)
        except (EOFError, OSError, ValueError) as exc:
            raise ValueError(f"Corrupted or unreadable NPY artifact: {exc}") from exc

    def __getstate__(self) -> Dict[str, Any]:
        # Drop live OS mmap handles before Windows spawn pickling; workers reopen lazily.
        state = self.__dict__.copy()
        state["_x"] = None
        state["_y"] = None
        state["_keys"] = None
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)

    @property
    def n_k(self) -> int:
        return self._length

    def get_key(self, index: int) -> int:
        """Return canonical 0-based packed int64 key for sample index."""
        if self._keys is None:
            self._open_mmaps()
        assert self._keys is not None
        if index < 0:
            index += self._length
        if index < 0 or index >= self._length:
            raise IndexError(index)
        return int(self._keys[index])

    def sample_accounting(self, batch_size: int, drop_last: bool = False) -> Dict[str, int | bool]:
        return compute_dataloader_accounting(self._length, batch_size, drop_last)

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if isinstance(index, bool):
            raise TypeError("Index cannot be bool")
        if index < 0:
            index += self._length
        if index < 0 or index >= self._length:
            raise IndexError(index)
        if self._x is None or self._y is None:
            self._open_mmaps()
        assert self._x is not None and self._y is not None

        # Copy single sample so callers cannot mutate read-only mmap storage
        x_sample = torch.from_numpy(np.array(self._x[index], dtype=np.float32, copy=True))
        raw_y = int(self._y[index])
        target = raw_y if self.task_mode == "multiclass" else int(raw_y != 0)
        return x_sample, torch.tensor(target, dtype=torch.int64)


def create_client_dataloader(
    client_dir: Path | str,
    *,
    task_mode: str = "multiclass",
    batch_size: int = 64,
    shuffle: bool = False,
    seed: Optional[int] = 42,
    num_workers: int = 0,
    drop_last: bool = False,
    pin_memory: bool = False,
    expected_client_id: Optional[str] = None,
    expected_scenario: Optional[str] = None,
    expected_dataset_hash: Optional[str] = None,
    expected_index_fingerprint: Optional[str] = None,
    allow_empty_client: bool = False,
    verify_checksums: bool = True,
) -> DataLoader[Tuple[torch.Tensor, torch.Tensor]]:
    """Create a deterministic PyTorch DataLoader over a materialized client shard."""
    _validate_positive_int(batch_size, "batch_size")
    _validate_non_negative_int(num_workers, "num_workers")
    if not isinstance(shuffle, bool):
        raise ValueError(f"shuffle must be bool, got {shuffle!r}")
    if not isinstance(drop_last, bool):
        raise ValueError(f"drop_last must be bool, got {drop_last!r}")
    if not isinstance(pin_memory, bool):
        raise ValueError(f"pin_memory must be bool, got {pin_memory!r}")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ValueError(f"seed must be int or None, got {seed!r}")

    dataset = LocalClientDataset(
        client_dir,
        task_mode=task_mode,
        expected_client_id=expected_client_id,
        expected_scenario=expected_scenario,
        expected_dataset_hash=expected_dataset_hash,
        expected_index_fingerprint=expected_index_fingerprint,
        allow_empty_client=allow_empty_client,
        verify_checksums=verify_checksums,
    )

    eff_shuffle = shuffle and len(dataset) > 0
    generator: Optional[torch.Generator] = None
    if eff_shuffle and seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=eff_shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=pin_memory,
        generator=generator,
    )

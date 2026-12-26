"""Tests for Option 4 pre-partition causal window construction and client indexing."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch

from models.w06_a2.sequence_features import CausalSequenceDataset
from models.w06_a2.sequence_models import (
    build_sequence_model,
    reorder_state_dict_for_model as reorder_seq_state_dict,
    verify_checkpoint as verify_seq_checkpoint,
)
from src.fl.server import FLServer
from src.fl.transport import decode_global_package, encode_global_package
from src.integration.fl_e2e_bridge import (
    ClientStreamInput,
    IndexedCausalSequenceDataset,
    build_g4_update_package,
    build_prepartition_train_context,
    prepare_client_sequence_tensors,
    run_local_indexed_sequence_fit,
    run_local_sequence_fit,
    transport_and_submit_g4,
)

REPO = Path(__file__).resolve().parents[2]
CNN_CKPT = REPO / "checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.pt"


def _make_synthetic_bus(n_per_src: int = 40, seed: int = 7) -> ClientStreamInput:
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(0, 100, size=(n_per_src, 18)).astype(np.float32)
    x2 = rng.uniform(0, 100, size=(n_per_src, 18)).astype(np.float32)
    y1 = rng.integers(0, 5, size=n_per_src, dtype=np.int64)
    y2 = rng.integers(0, 5, size=n_per_src, dtype=np.int64)
    ts1 = 1000.0 + np.arange(n_per_src, dtype=np.float64) * 0.005
    ts2 = 2000.0 + np.arange(n_per_src, dtype=np.float64) * 0.005
    sf = tuple(["DoS_dataset.csv"] * n_per_src + ["Fuzzy_dataset.csv"] * n_per_src)
    sl = np.concatenate([np.arange(1, n_per_src + 1), np.arange(1, n_per_src + 1)]).astype(np.int64)
    return ClientStreamInput(
        client_id="global",
        x_18=np.concatenate([x1, x2], axis=0),
        y=np.concatenate([y1, y2], axis=0),
        timestamps=np.concatenate([ts1, ts2], axis=0),
        source_files=sf,
        source_lines=sl,
    )


def _slice_client(bus: ClientStreamInput, cid: str, indices: np.ndarray) -> ClientStreamInput:
    return ClientStreamInput(
        client_id=cid,
        x_18=bus.x_18[indices],
        y=bus.y[indices],
        timestamps=bus.timestamps[indices],
        source_files=tuple(bus.source_files[i] for i in indices),
        source_lines=bus.source_lines[indices],
    )


def test_option4_membership_disjoint_and_zero_future_or_boundary_leakage() -> None:
    base_model, meta = verify_seq_checkpoint(CNN_CKPT, require_frozen=True, verify_sha256=True)
    profile, scaler = str(meta["feature_profile"]), meta["scaler_stats"]
    bus = _make_synthetic_bus(n_per_src=30, seed=11)

    # Row-level interleaved split into 3 clients
    idx_clients = [np.arange(k, len(bus.y), 3, dtype=np.int64) for k in range(3)]
    clients = [_slice_client(bus, f"c-{k}", idx_k) for k, idx_k in enumerate(idx_clients)]

    x_full, seg_starts, pairs = build_prepartition_train_context(clients, profile, scaler)
    assert x_full.shape == (len(bus.y), 23)
    assert seg_starts.shape == (len(bus.y),)

    # Exact membership, n_k, and zero overlap
    seen = set()
    for k, (tr_idx, y_k) in enumerate(pairs):
        assert len(tr_idx) == len(idx_clients[k])
        assert np.array_equal(y_k, clients[k].y)
        for g_idx in tr_idx.tolist():
            assert g_idx not in seen
            seen.add(g_idx)
    assert len(seen) == len(bus.y)

    # Check source boundary: Fuzzy_dataset.csv starts at index 30 -> seg_starts[30] == 30
    assert int(seg_starts[0]) == 0
    assert int(seg_starts[29]) == 0
    assert int(seg_starts[30]) == 30

    # Window at index 33 (in client 0: 33 % 3 == 0) must be left-padded with 12 zeros and only contain rows 30..33 (zero cross-source or future)
    ds = IndexedCausalSequenceDataset(x_full, seg_starts, pairs[0][0], pairs[0][1], sequence_length=16)
    pos_33 = int(np.flatnonzero(pairs[0][0] == 33)[0])
    win_33, y_33, ret_pos = ds[pos_33]
    assert ret_pos == pos_33
    assert int(y_33.item()) == int(bus.y[33])
    assert torch.all(win_33[:12] == 0.0)
    assert torch.allclose(win_33[12:], torch.from_numpy(x_full[30:34]))


def test_option4_rejects_duplicate_source_line() -> None:
    _, meta = verify_seq_checkpoint(CNN_CKPT, require_frozen=True, verify_sha256=True)
    profile, scaler = str(meta["feature_profile"]), meta["scaler_stats"]
    bus = _make_synthetic_bus(n_per_src=20, seed=3)
    c0 = _slice_client(bus, "c-0", np.arange(0, 20))
    c1 = _slice_client(bus, "c-1", np.arange(10, 40))  # overlaps 10..19
    with pytest.raises(ValueError, match="Duplicate"):
        build_prepartition_train_context([c0, c1], profile, scaler)


def test_option4_bit_exact_equivalence_on_contiguous_time_partition_and_c3_fedavg() -> None:
    base_model, meta = verify_seq_checkpoint(CNN_CKPT, require_frozen=True, verify_sha256=True)
    profile, scaler, keys = str(meta["feature_profile"]), meta["scaler_stats"], list(meta["state_dict_keys"])
    bus = _make_synthetic_bus(n_per_src=50, seed=99)

    # Contiguous time split: client 0 gets first source (0..50), client 1 gets second source (50..100)
    c0 = _slice_client(bus, "time-01", np.arange(0, 50))
    c1 = _slice_client(bus, "time-02", np.arange(50, 100))

    # Standard local-stream path
    xt0, yt0, seg0 = prepare_client_sequence_tensors(c0, profile, scaler)
    xt1, yt1, seg1 = prepare_client_sequence_tensors(c1, profile, scaler)

    # Option 4 path
    x_full, seg_starts, pairs = build_prepartition_train_context([c0, c1], profile, scaler)
    ds_std = CausalSequenceDataset(xt0, yt0, seg0, sequence_length=16)
    ds_opt4 = IndexedCausalSequenceDataset(x_full, seg_starts, pairs[0][0], pairs[0][1], sequence_length=16)
    for i in (0, 5, 15, 49):
        w_s, y_s = ds_std[i]
        w_o, y_o, _ = ds_opt4[i]
        assert int(y_s.item()) == int(y_o.item())
        assert torch.equal(w_s, w_o)

    # Full G3 -> local fit -> G4 -> C3 -> FLServer FedAvg equivalence + determinism
    def run_one(use_opt4: bool):
        srv = FLServer(task_id="opt4-test", checkpoint_path=CNN_CKPT, min_fit_clients=2, local_epochs=1, batch_size=16, learning_rate=1e-3)
        g3 = decode_global_package(encode_global_package(srv.create_global_package()))
        g3.global_state_dict = dict(reorder_seq_state_dict(g3.global_state_dict, keys))
        for cid_idx, (cid, c_std, c_o4) in enumerate([("time-01", (xt0, yt0, seg0), pairs[0]), ("time-02", (xt1, yt1, seg1), pairs[1])]):
            m = build_sequence_model(base_model.config)
            if use_opt4:
                sd, nk, lm = run_local_indexed_sequence_fit(m, g3, x_full, seg_starts, c_o4[0], c_o4[1], seed=42 + cid_idx)
            else:
                sd, nk, lm = run_local_sequence_fit(m, g3, c_std[0], c_std[1], c_std[2], seed=42 + cid_idx)
            pkg = build_g4_update_package(g3, cid, sd, nk, lm)
            ok, nbytes = transport_and_submit_g4(srv, pkg, keys)
            assert ok is True
            assert nbytes == 104340
        res = srv.finalize_round()
        assert res["status"] == "completed"
        return srv.global_model_hash

    h_std = run_one(False)
    h_opt4_a = run_one(True)
    h_opt4_b = run_one(True)
    assert h_std == h_opt4_a == h_opt4_b

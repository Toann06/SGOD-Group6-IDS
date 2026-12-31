#!/usr/bin/env python
"""W06 (B2/B3): chạy NHIỀU round FL trên 1 kịch bản partition, ghi metrics theo client/round + global val.

Tái dùng nguyên các hàm đã test của bridge W05 (src.integration.fl_e2e_bridge: prepare_client_profile_tensors,
run_local_mlp_fit, build_g4_update_package, transport_and_submit_g4) + C2 FLServer (tái dùng 1 server qua các round,
start_next_round) + C3 transport. KHÔNG đổi hợp đồng G3/G4, FedAvg, scaler, class order.

TRẠNG THÁI: tham chiếu — phần numpy/log đã có unit test (tests/w06); phần torch CHƯA được chạy ở môi trường B1
(sandbox không có torch). Hãy chạy smoke trước:  --rounds 2 --max-train-batches 5 --eval-max-rows 50000
Kết quả smoke (có --max-train-batches hoặc --eval-max-rows) được đánh dấu "smoke": true, KHÔNG dùng làm số liệu chính thức.

Ví dụ:
  python scripts/w06_run_fl_rounds.py --scenario label_K5_a0.5_nsiid_seed42 \
      --export-root D:/SGOD/export --checkpoint checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt \
      --rounds 10 --out-dir outputs/w06/label_a0.5_nsiid_23f_seed42
"""
from __future__ import annotations
import argparse, gc, json, platform, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.w06.fl_metrics import CLASSES, confusion_matrix, summarize  # noqa: E402
from src.w06.fl_log import RunLogger  # noqa: E402


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=ROOT / "configs/w06/experiment_config_w06.json")
    p.add_argument("--scenario", required=True, help="vd label_K5_a0.5_nsiid_seed42 | iid_K5_seed42 | time_K5_seed42")
    p.add_argument("--export-root", type=Path, required=True, help="thư mục chứa <scenario>/client_i/train và global/{val,test}")
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    for name in ("rounds", "early_stopping_patience", "local_epochs", "batch_size", "min_fit_clients", "seed", "max_train_batches", "eval_max_rows", "eval_clients_max_rows"):
        p.add_argument(f"--{name.replace('_', '-')}", type=int, default=None)
    p.add_argument("--learning-rate", type=float, default=None)
    p.add_argument("--init", choices=("checkpoint", "random"), default=None,
                   help="checkpoint = W0 là checkpoint A2 đã train tập trung (mặc định, như bridge W05); random = khởi tạo ngẫu nhiên (thử nghiệm)")
    p.add_argument("--eval-clients", action="store_true", help="đánh giá thêm model cục bộ của từng client trên global val (đo client drift)")
    p.add_argument("--final-test", action="store_true", help="đánh giá test toàn cục 1 lần sau round cuối (test bị khóa trước đó)")
    p.add_argument("--scaled-subsample", action="store_true", help="dữ liệu là bản thu nhỏ (w06_make_subsample.py): bỏ kiểm n_k, gắn smoke=true")
    p.add_argument("--prepartition-train-windows", action="store_true",
                   help="Option 4: dựng đặc trưng 23f & cửa sổ L=16 trên luồng TRAIN liên tục trước khi slice theo client B1 (giữ nguyên n_k, không leakage val/test)")
    p.add_argument("--task-id", default=None)
    return p.parse_args(argv)


def resolve(a):
    cfg = json.loads(a.config.read_text(encoding="utf-8")) if a.config.exists() else {}
    fl = cfg.get("fl", {})
    pick = lambda v, k, d: v if v is not None else fl.get(k, d)
    a.rounds = pick(a.rounds, "rounds", 10); a.local_epochs = pick(a.local_epochs, "local_epochs", 1)
    a.batch_size = pick(a.batch_size, "batch_size", 512); a.learning_rate = pick(a.learning_rate, "learning_rate", 1e-3)
    a.min_fit_clients = pick(a.min_fit_clients, "min_fit_clients", 2); a.seed = pick(a.seed, "seed", 42)
    a.early_stopping_patience = pick(a.early_stopping_patience, "early_stopping_patience", 0)  # 0 = tắt
    a.init = a.init or fl.get("init", "checkpoint")
    a.checkpoint = a.checkpoint or ROOT / cfg.get("model", {}).get("checkpoint", "checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt")
    a.eval_clients_max_rows = a.eval_clients_max_rows or 200_000
    a.task_id = a.task_id or f"sgod-w06-{a.scenario}"
    return a, cfg


def git_commit():
    try: return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception: return None


def _logged_path(path, key):
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return f"<{key.upper()}>"


def _logged_args(args):
    logged = {}
    for key, value in vars(args).items():
        if not isinstance(value, Path):
            logged[key] = value
            continue
        logged[key] = _logged_path(value, key)
    return logged


def main(argv=None):
    a, cfg = resolve(parse(argv))
    import numpy as np, torch
    from torch import nn
    from torch.utils.data import DataLoader, Subset
    from collections import OrderedDict
    from models.w05_a2.mlp_model import MLPBaseline, reorder_state_dict_for_model, verify_checkpoint
    from models.w06_a2.sequence_features import CausalSequenceDataset
    from models.w06_a2.sequence_models import (
        CANSequenceModel,
        build_sequence_model,
        reorder_state_dict_for_model as reorder_sequence_state_dict,
        verify_checkpoint as verify_sequence_checkpoint,
    )
    from src.fl.server import FLServer
    from src.fl.transport import decode_global_package, encode_global_package
    from src.integration.fl_e2e_bridge import (ClientStreamInput, build_g4_update_package, build_prepartition_train_context,
                                               prepare_client_profile_tensors, prepare_client_sequence_tensors,
                                               run_local_indexed_sequence_fit, run_local_mlp_fit,
                                               run_local_sequence_fit, transport_and_submit_g4)
    from src.w05_b3.b1_stream import load_b1_client_stream

    scen_dir = a.export_root / a.scenario
    prefix = a.scenario.split("_")[0]
    k_dirs = sorted(scen_dir.glob("client_*"), key=lambda p: int(p.name.split("_")[1]))
    if not k_dirs: raise SystemExit(f"không thấy client_* trong {scen_dir}")
    expected = {}
    exp_path = ROOT / "results/client_stats/v1/expected_num_samples.json"
    if exp_path.exists() and not a.scaled_subsample: expected = json.loads(exp_path.read_text()).get(a.scenario, {})

    # ---- nạp dữ liệu (đúng layout B1/W3-C1) ----
    streams, problems = [], []
    for i, d in enumerate(k_dirs):
        cid = f"{prefix}-{i + 1:02d}"
        s = load_b1_client_stream(d / "train", cid); streams.append(s)
        if expected and expected.get(cid) not in (None, s.partition.rows):
            problems.append(f"{cid}: rows={s.partition.rows} != expected n_k={expected[cid]}")
    if problems: raise SystemExit("Dữ liệu client lệch partition B1:\n  " + "\n  ".join(problems))

    checkpoint_meta_path = a.checkpoint.with_suffix(".meta.json")
    checkpoint_meta = json.loads(checkpoint_meta_path.read_text(encoding="utf-8"))
    if checkpoint_meta.get("model_id") in {"cnn1d_seq", "lstm_seq"}:
        base_model, meta = verify_sequence_checkpoint(
            a.checkpoint,
            require_frozen=True,
            verify_sha256=True,
        )
    else:
        base_model, meta = verify_checkpoint(a.checkpoint, require_frozen=True, verify_sha256=True)
    profile, scaler, keys = str(meta["feature_profile"]), meta["scaler_stats"], list(meta["state_dict_keys"])
    sequence_model = isinstance(base_model, CANSequenceModel)
    to_input = lambda s: ClientStreamInput(
        s.client_id,
        s.partition.x,
        s.partition.y,
        s.timestamps,
        s.source_files,
        s.source_lines,
    )
    clients_meta = [{"id": s.client_id, "rows": s.partition.rows} for s in streams]
    client_ids = [s.client_id for s in streams]
    partition_sizes = [s.partition.rows for s in streams]
    if sequence_model and a.prepartition_train_windows:
        x_train_full, seg_starts_full, client_index_pairs = build_prepartition_train_context(
            [to_input(s) for s in streams], profile, scaler
        )
        client_tensors = client_index_pairs
        del streams
        gc.collect()
    elif sequence_model:
        x_train_full, seg_starts_full = None, None
        client_tensors = [
            prepare_client_sequence_tensors(to_input(s), profile, scaler)
            for s in streams
        ]
    else:
        x_train_full, seg_starts_full = None, None
        client_tensors = [
            prepare_client_profile_tensors(to_input(s), profile, scaler)
            for s in streams
        ]
    val_s = load_b1_client_stream(a.export_root / "global" / "val", "global-val")
    if sequence_model:
        xv, yv, val_segments = prepare_client_sequence_tensors(to_input(val_s), profile, scaler)
    else:
        xv, yv = prepare_client_profile_tensors(to_input(val_s), profile, scaler)
        val_segments = None
    eval_indices = None
    if a.eval_max_rows and a.eval_max_rows < len(yv):
        eval_indices = np.linspace(0, len(yv) - 1, a.eval_max_rows).astype(np.int64)
    smoke = bool(
        a.max_train_batches
        or a.eval_max_rows
        or a.scaled_subsample
        or a.rounds < int(cfg.get("fl", {}).get("rounds", a.rounds))
    )

    def make_model():
        return build_sequence_model(base_model.config) if sequence_model else MLPBaseline(base_model.config)

    def reorder_state(state_dict):
        reorder = reorder_sequence_state_dict if sequence_model else reorder_state_dict_for_model
        return reorder(state_dict, keys)

    def evaluate(state_dict, x, y, *, segments=None, indices=None):
        model = make_model()
        model.load_state_dict(reorder_state(state_dict), strict=True)
        model.eval()
        preds, loss, ce = [], 0.0, nn.CrossEntropyLoss(reduction="sum")
        selected = np.arange(len(y), dtype=np.int64) if indices is None else indices
        with torch.no_grad():
            if sequence_model:
                dataset = CausalSequenceDataset(
                    x,
                    y,
                    segments,
                    sequence_length=base_model.sequence_length,
                )
                eval_dataset = dataset if indices is None else Subset(dataset, selected.tolist())
                loader = DataLoader(eval_dataset, batch_size=1024, shuffle=False)
                for batch_x, batch_y in loader:
                    logits = model(batch_x)
                    loss += float(ce(logits, batch_y).item())
                    preds.append(logits.argmax(1).cpu().numpy())
            else:
                for start in range(0, len(selected), 65536):
                    batch_indices = selected[start:start + 65536]
                    batch_x = torch.from_numpy(np.ascontiguousarray(x[batch_indices], dtype=np.float32))
                    batch_y = torch.from_numpy(np.asarray(y[batch_indices], dtype=np.int64))
                    logits = model(batch_x)
                    loss += float(ce(logits, batch_y).item())
                    preds.append(logits.argmax(1).cpu().numpy())
        cm = confusion_matrix(y[selected], np.concatenate(preds), len(CLASSES))
        return cm, loss / max(len(selected), 1)

    server = FLServer(task_id=a.task_id, checkpoint_path=a.checkpoint, min_fit_clients=a.min_fit_clients,
                      local_epochs=a.local_epochs, batch_size=a.batch_size, learning_rate=a.learning_rate)
    if a.init == "random":  # thử nghiệm: bỏ trọng số đã train tập trung của A2
        torch.manual_seed(a.seed); fresh = make_model()
        server.global_state = OrderedDict((k, v.detach().cpu().float().clone()) for k, v in fresh.state_dict().items())
        server.model.load_cpu_state_dict(server.global_state)

    log = RunLogger(a.out_dir, a.scenario, mock=False)
    config_for_log = json.loads(json.dumps(cfg))
    model_checkpoint = config_for_log.get("model", {}).get("checkpoint")
    if isinstance(model_checkpoint, str) and Path(model_checkpoint).is_absolute():
        config_for_log["model"]["checkpoint"] = _logged_path(Path(model_checkpoint), "checkpoint")
    log.write_json("run_config.json", {
        "args": _logged_args(a), "config_file_content": config_for_log, "smoke": smoke,
        "clients": clients_meta,
        "prepartition_train_windows": bool(a.prepartition_train_windows and sequence_model),
        "cross_client_train_history_policy": (
            "APPROVED_OPTION_4_SHARED_TRAIN_BUS_NO_VAL_TEST_LEAKAGE"
            if (a.prepartition_train_windows and sequence_model)
            else "CLIENT_ISOLATED_LOCAL_STREAM"
        ),
        "val_rows_total": int(len(yv)),
        "val_rows_used": int(len(yv) if eval_indices is None else len(eval_indices)),
        "model_id": base_model.model_id, "model_version": base_model.model_version,
        "input_mode": base_model.input_mode, "sequence_length": getattr(base_model, "sequence_length", None),
        "feature_profile": profile, "checkpoint_sha256": meta.get("checkpoint_sha256"), "git_commit": git_commit(),
        "python": platform.python_version(), "torch": torch.__version__, "platform": platform.platform(),
        "note": "smoke=true nghĩa là số round, batch/eval hoặc dữ liệu bị giới hạn; không dùng làm số liệu chính thức"})

    def log_global(rnd, status, res, secs):
        cm, loss = evaluate(
            server.global_state,
            xv,
            yv,
            segments=val_segments,
            indices=eval_indices,
        ); s = summarize(cm); log.confusion(rnd, cm, CLASSES)
        log.round(round=rnd, status=status, accepted_clients=res.get("accepted_clients", ""), required_clients=a.min_fit_clients,
                  total_samples=res.get("total_samples", ""), global_model_hash=server.global_model_hash, val_loss=round(loss, 6),
                  val_accuracy=round(s["accuracy"], 6), val_macro_f1=round(s["macro_f1"], 6), val_macro_recall=round(s["macro_recall"], 6),
                  val_attack_recall=round(s["attack_recall"], 6), val_false_positive_rate=round(s["false_positive_rate"], 6),
                  **{f"val_f1_{c}": round(s[f"f1_{c}"], 6) for c in CLASSES}, round_seconds=round(secs, 2))
        print(f"[round {rnd}] {status} val_macro_f1={s['macro_f1']:.4f} attack_recall={s['attack_recall']:.4f} fpr={s['false_positive_rate']:.4f}", flush=True)
        return s["macro_f1"], loss

    best = {"f1": -1.0, "loss": float("inf"), "round": 0, "state": None}; stale = 0
    last_round = 0
    log_global(0, "initial", {}, 0.0)
    for r in range(1, a.rounds + 1):
        last_round = r
        t0 = time.time(); g3 = server.create_global_package()
        g3d = decode_global_package(encode_global_package(g3))
        g3d.global_state_dict = dict(reorder_state_dict_for_model(g3d.global_state_dict, keys))
        pending = []
        for idx, (cid, part_rows, client_data) in enumerate(zip(client_ids, partition_sizes, client_tensors)):
            seed = a.seed + 1000 * (r - 1) + idx; t1 = time.time()
            if sequence_model and a.prepartition_train_windows:
                train_indices, yt = client_data
                local_model = make_model()
                sd, n_k, lm = run_local_indexed_sequence_fit(
                    local_model,
                    g3d,
                    x_train_full,
                    seg_starts_full,
                    train_indices,
                    yt,
                    seed=seed,
                    max_train_batches=a.max_train_batches,
                )
            elif sequence_model:
                xt, yt, segments = client_data
                local_model = make_model()
                sd, n_k, lm = run_local_sequence_fit(
                    local_model,
                    g3d,
                    xt,
                    yt,
                    segments,
                    seed=seed,
                    max_train_batches=a.max_train_batches,
                )
            else:
                xt, yt = client_data
                local_model = make_model()
                sd, n_k, lm = run_local_mlp_fit(
                    local_model,
                    g3d,
                    xt,
                    yt,
                    seed=seed,
                    max_train_batches=a.max_train_batches,
                )
            pkg = build_g4_update_package(g3d, cid, sd, n_k, lm)
            ok, nbytes = transport_and_submit_g4(server, pkg, keys)
            row = dict(round=r, client_id=cid, client_index=idx, partition_size=part_rows, num_samples=n_k,
                       train_loss=round(lm["train_loss"], 6), accepted=int(ok), c3_payload_bytes=nbytes,
                       weights_sha256=pkg.weights_sha256, fit_seconds=round(time.time() - t1, 2), seed=seed)
            if a.eval_clients:
                sel = np.linspace(0, len(yv) - 1, min(len(yv), a.eval_clients_max_rows)).astype(np.int64)
                cs = summarize(
                    evaluate(
                        sd,
                        xv,
                        yv,
                        segments=val_segments,
                        indices=sel,
                    )[0]
                )
                row.update(local_val_macro_f1=round(cs["macro_f1"], 6), local_val_attack_recall=round(cs["attack_recall"], 6))
            pending.append(row)
        res = server.finalize_round()
        tot = sum(p["num_samples"] for p in pending if p["accepted"]) or 1
        for p in pending: log.client(**p, weight_fraction=round(p["num_samples"] / tot, 6) if p["accepted"] else 0)
        f1, vloss = log_global(r, res["status"], res, time.time() - t0)
        if res["status"] == "completed":  # chọn checkpoint theo macro_f1, hòa thì val_loss thấp hơn (config A3)
            if f1 > best["f1"] + 1e-12 or (abs(f1 - best["f1"]) <= 1e-12 and vloss < best["loss"]):
                best = {"f1": f1, "loss": vloss, "round": r, "state": {k: v.clone() for k, v in server.global_state.items()}}; stale = 0
            else: stale += 1
        if a.early_stopping_patience and stale >= a.early_stopping_patience:
            print(f"Early stopping sau round {r} (patience={a.early_stopping_patience}, best round={best['round']})"); break
        if server.server_status == "stopped": print("Server dừng (quá số round lỗi liên tiếp)"); break
        if r < a.rounds: server.start_next_round()

    if best["state"] is not None:
        torch.save(best["state"], a.out_dir / "best_global_state.pt")
        log.write_json("best_round.json", {"best_round": best["round"], "val_macro_f1": best["f1"], "val_loss": best["loss"]})
    if a.final_test:
        if best["state"] is None:
            raise RuntimeError("Cannot evaluate test: no completed validation-selected global checkpoint.")
        ts = load_b1_client_stream(a.export_root / "global" / "test", "global-test")
        if sequence_model:
            xt_, yt_, test_segments = prepare_client_sequence_tensors(to_input(ts), profile, scaler)
        else:
            xt_, yt_ = prepare_client_profile_tensors(to_input(ts), profile, scaler)
            test_segments = None
        cm, loss = evaluate(best["state"], xt_, yt_, segments=test_segments)
        log.write_json("final_test.json", {"split": "test", "rounds": last_round, "checkpoint_round": best["round"], "loss": loss, "metrics": summarize(cm),
                                           "confusion": cm.tolist(), "smoke": smoke})
    log.write_json("round_history_c2.json", server.round_history)
    print("xong ->", a.out_dir)


if __name__ == "__main__":
    main()

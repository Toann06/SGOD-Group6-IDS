"""CLI script for SGOD-P3-W09-B3: real FL client hash/metadata creation & HTTP API submission."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.w05_a2.mlp_model import MLPBaseline, reorder_state_dict_for_model, verify_checkpoint  # noqa: E402
from blockchain.simulator import PermissionedHashLedger  # noqa: E402
from src.fl.server import FLServer  # noqa: E402
from src.fl.transport import decode_global_package, encode_global_package  # noqa: E402
from src.integration.fl_e2e_bridge import (  # noqa: E402
    ClientStreamInput,
    build_g4_update_package,
    prepare_client_profile_tensors,
    run_local_mlp_fit,
)
from src.w05_b3.b1_stream import load_b1_client_stream  # noqa: E402
from src.w09_b3.client_hash_api import (  # noqa: E402
    ClientHashAPIServer,
    prepare_client_hash_submission,
    start_http_api_server,
    submit_update_http,
)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Run SGOD-P3-W09-B3 real FL client hash & HTTP API demo.")
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=REPO_ROOT / "checkpoints" / "w05_a2" / "mlp_b2_baseline_a_23_best.pt",
    )
    p.add_argument("--scenario-dir", type=Path, required=True, help="Path to <export_root>/iid_K5_seed42")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "outputs" / "w09_b3" / "w09_b3_api_report.json")
    args = p.parse_args(argv)

    base_model, meta = verify_checkpoint(args.checkpoint, require_frozen=True, verify_sha256=True)
    profile, scaler, keys = str(meta["feature_profile"]), meta["scaler_stats"], list(meta["state_dict_keys"])

    server = FLServer(
        task_id="sgod-w09-b3-api-demo",
        checkpoint_path=args.checkpoint,
        min_fit_clients=2,
        local_epochs=1,
        batch_size=512,
        learning_rate=1e-3,
    )
    c3_ledger = PermissionedHashLedger(
        authorized_writers={"fl-server"},
        authorized_readers={"fl-server", "auditor"},
        authorized_participants={server.task_id: {"iid-01", "iid-02"}},
    )
    api_server = ClientHashAPIServer(
        server,
        c3_ledger=c3_ledger,
        allowed_participants={"iid-01", "iid-02"},
    )
    httpd, base_url = start_http_api_server(api_server)

    try:
        g3 = decode_global_package(encode_global_package(server.create_global_package()))
        g3.global_state_dict = dict(reorder_state_dict_for_model(g3.global_state_dict, keys))

        submissions = []
        for idx, cid in enumerate(("iid-01", "iid-02")):
            stream = load_b1_client_stream(args.scenario_dir / f"client_{idx}" / "train", cid)
            xt, yt = prepare_client_profile_tensors(
                ClientStreamInput(stream.client_id, stream.partition.x, stream.partition.y, stream.timestamps, stream.source_files),
                profile,
                scaler,
            )
            sd, n_k, lm = run_local_mlp_fit(MLPBaseline(base_model.config), g3, xt, yt, seed=42 + idx, max_train_batches=5)
            pkg = build_g4_update_package(g3, cid, sd, n_k, lm)
            sub = prepare_client_hash_submission(
                pkg,
                dataset_version="hcrl-scaled-iid_K5_seed42",
                data_schema_version=str(meta.get("schema_version", "w05-a2-23f")),
                label_mapping_version="hcrl-5class-v1",
            )
            submissions.append(sub)

        c0_code, c0_resp = submit_update_http(base_url, submissions[0])
        c1_code, c1_resp = submit_update_http(base_url, submissions[1])

        tampered_meta = copy.deepcopy(submissions[0])
        tampered_meta["metadata"]["num_samples"] += 99
        tm_code, tm_resp = submit_update_http(base_url, tampered_meta)

        replay_sub = copy.deepcopy(submissions[1])
        replay_sub["metadata"]["nonce"] = "nonce-reused-check"
        rp_code, rp_resp = submit_update_http(base_url, replay_sub)

        round_res = server.finalize_round()
    finally:
        httpd.shutdown()
        httpd.server_close()

    report = {
        "task_id": server.task_id,
        "client_0_honest": {"http_status": c0_code, **c0_resp},
        "client_1_honest": {"http_status": c1_code, **c1_resp},
        "tampered_metadata": {"http_status": tm_code, **tm_resp},
        "duplicate_update_rejected": {"http_status": rp_code, **rp_resp},
        "round_finalized": {
            "status": round_res["status"],
            "accepted_clients": round_res["accepted_clients"],
            "total_samples": round_res["total_samples"],
            "global_model_hash_before": round_res["global_model_hash_before"],
            "global_model_hash": round_res["global_model_hash"],
        },
        "c3_ledger": {
            "backend": "in-memory-simulator",
            "record_count": c3_ledger.record_count,
            "audit_log": api_server.audit_log,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

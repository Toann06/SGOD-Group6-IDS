"""W08-B1: dựng metadata model/client/round từ artifact một lần chạy FL (outputs/w06/<run>/) + manifest partition + meta checkpoint.
Chỉ đọc JSON/CSV, không cần torch. Trường KHÔNG có trong log (timestamp) được đánh dấu MOCK rõ ràng."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .hash_metadata import (SUPPORTED_SERIALIZATION_VERSIONS, build_metadata, config_hash, validate_metadata)

PLACEHOLDER_TIMESTAMP = "1970-01-01T00:00:00Z"   # MOCK: log hiện chưa ghi submitted_at_utc
LABEL_MAPPING_VERSION = "hcrl-5class-v1"         # normal,dos,fuzzy,gear,rpm theo hợp đồng nhãn W05/W06
TRAIN_CFG_KEYS = ("local_epochs", "batch_size", "learning_rate", "early_stopping_patience", "min_fit_clients", "init",
                  "seed", "scaled_subsample")


def _load_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def load_run(run_dir: str | Path) -> dict[str, Any]:
    d = Path(run_dir)
    rows = list(csv.DictReader((d / "client_round_metrics.csv").open(encoding="utf-8")))
    return {"dir": d, "config": _load_json(d / "run_config.json"), "history": _load_json(d / "round_history_c2.json"),
            "clients": rows}


def bridge_update_id(task_id: str, round_id: int, client_id: str) -> str:
    """Công thức hiện tại của src/integration/fl_e2e_bridge.py::build_g4_update_package (KHÔNG chứa seed/run)."""
    return f"{task_id}-r{round_id}-{client_id}"


def bridge_nonce(round_id: int, client_id: str) -> str:
    """Công thức hiện tại của bridge: nonce-{round}-{client} (xác định trước, KHÔNG ngẫu nhiên)."""
    return f"nonce-{round_id}-{client_id}"


def build_run_metadata(run_dir: str | Path, *, checkpoint_meta: dict, manifest: dict, timestamp: str = PLACEHOLDER_TIMESTAMP
                       ) -> dict[str, Any]:
    run = load_run(run_dir)
    cfg, args = run["config"], run["config"]["args"]
    scenario, task_id = args["scenario"], args["task_id"]
    sc = manifest["scenarios"][scenario]
    dataset_version = f"hcrl-partition-{manifest['manifest_version']}/{scenario}"
    tcfg = {k: args.get(k) for k in TRAIN_CFG_KEYS}
    tch = config_hash(tcfg)
    hist = {h["round_id"]: h for h in run["history"]}
    model = {"model_id": checkpoint_meta["model_id"], "model_version": checkpoint_meta["model_version"],
             "model_signature": checkpoint_meta["model_signature"], "feature_profile": checkpoint_meta["feature_profile"],
             "initial_state_dict_sha256": checkpoint_meta["state_dict_sha256"],
             "checkpoint_sha256": checkpoint_meta["checkpoint_sha256"],
             "serialization_version": checkpoint_meta["serialization_format"],
             "is_mock_or_sample": checkpoint_meta["is_mock_or_sample"]}
    updates, errors = [], []
    for r in run["clients"]:
        rid, cid = int(r["round"]), r["client_id"]
        meta = build_metadata(
            task_id=task_id, model_id=model["model_id"], model_version=model["model_version"], round_id=rid,
            update_id=bridge_update_id(task_id, rid, cid), participant_id=cid, weights_hash=r["weights_sha256"],
            serialization_version=model["serialization_version"], num_samples=int(r["num_samples"]),
            nonce=bridge_nonce(rid, cid), timestamp=timestamp, dataset_version=dataset_version,
            data_schema_version=checkpoint_meta["schema_version"], label_mapping_version=LABEL_MAPPING_VERSION,
            training_config_hash=tch)
        node = sc["nodes"][int(r["client_index"])]
        updates.append({"metadata": meta, "sidecar": {   # sidecar: KHÔNG băm, chỉ để truy vết/đối soát
            "accepted": r["accepted"] == "1", "mock_runner_flag": r["mock"] == "1", "client_index": int(r["client_index"]),
            "partition_size": int(r["partition_size"]), "manifest_n_k": node["n_k"],
            "manifest_client_index_file": node["client_index_file"],
            "manifest_client_index_sha256": sc["client_index_sha256"][node["client_index_file"]],
            "scenario_client_id": node["scenario_client_id"], "seed": int(r["seed"]),
            "global_model_hash_before": hist[rid]["global_model_hash_before"] if rid in hist else None,
            "mock_fields": ["timestamp"] if timestamp == PLACEHOLDER_TIMESTAMP else []}})
    rounds = [{"round_id": h["round_id"], "status": h["status"], "global_model_hash_before": h["global_model_hash_before"],
               "global_model_hash": h["global_model_hash"], "accepted_client_ids": h["accepted_client_ids"],
               "accepted_clients": h["accepted_clients"], "total_samples": h["total_samples"],
               "rejected_updates": h["rejected_updates"]} for h in run["history"]]
    clients = [{"participant_id": n["client_id"], "scenario_client_id": n["scenario_client_id"], "node": n["node"],
                "client_index_file": n["client_index_file"], "manifest_n_k": n["n_k"],
                "client_index_sha256": sc["client_index_sha256"][n["client_index_file"]]} for n in sc["nodes"]]
    return {"_info": {"source_run": str(Path(run_dir).as_posix()), "scenario": scenario, "task_id": task_id,
                      "scaled_subsample": bool(args.get("scaled_subsample")), "dataset_version": dataset_version,
                      "partition_manifest_version": manifest["manifest_version"],
                      "partition_manifest_status": manifest["status"][:40],
                      "mock_fields": ["timestamp"] if timestamp == PLACEHOLDER_TIMESTAMP else [],
                      "note": "Dựng từ log FL thật; timestamp là MOCK vì client_round_metrics.csv chưa ghi submitted_at_utc."},
            "model": model, "clients": clients, "rounds": rounds, "updates": updates}


def check_run_consistency(doc: dict[str, Any]) -> list[tuple[str, bool, str]]:
    """Kiểm tra chéo model/client/round. Trả danh sách (tên kiểm tra, đạt?, chi tiết)."""
    out: list[tuple[str, bool, str]] = []
    info, model, upd, rounds = doc["_info"], doc["model"], doc["updates"], doc["rounds"]
    ok = lambda n, c, d="": out.append((n, bool(c), d))  # noqa: E731
    bad = [u["metadata"]["update_id"] for u in upd if validate_metadata(u["metadata"])[0] != "VALID"]
    ok("mọi bản ghi metadata qua validate_metadata", not bad, f"{len(upd)} bản ghi" + (f", lỗi: {bad[:2]}" if bad else ""))
    ids = [u["metadata"]["update_id"] for u in upd]
    ok("update_id duy nhất trong một run", len(ids) == len(set(ids)), f"{len(ids)} id")
    ns = [(u["metadata"]["task_id"], u["metadata"]["participant_id"], u["metadata"]["nonce"]) for u in upd]
    ok("(task, participant, nonce) duy nhất trong một run", len(ns) == len(set(ns)))
    ok("serialization_version được hỗ trợ", model["serialization_version"] in SUPPORTED_SERIALIZATION_VERSIONS,
       model["serialization_version"])
    ok("checkpoint không phải mock/sample", model["is_mock_or_sample"] is False)
    chain_ok, prev = True, model["initial_state_dict_sha256"]
    for r in rounds:
        chain_ok &= r["global_model_hash_before"] == prev
        prev = r["global_model_hash"]
    ok("chuỗi hash toàn cục liên tục (round 1 bắt đầu đúng từ hash checkpoint ban đầu)", chain_ok, f"{len(rounds)} round")
    by_round: dict[int, list[dict]] = {}
    for u in upd:
        by_round.setdefault(u["metadata"]["round_id"], []).append(u)
    sample_ok = set_ok = True
    for r in rounds:
        acc = [u for u in by_round.get(r["round_id"], []) if u["sidecar"]["accepted"]]
        sample_ok &= sum(u["metadata"]["num_samples"] for u in acc) == r["total_samples"]
        set_ok &= sorted(u["metadata"]["participant_id"] for u in acc) == sorted(r["accepted_client_ids"])
    ok("tổng num_samples các client được nhận = total_samples của round", sample_ok)
    ok("tập client được nhận khớp accepted_client_ids của round", set_ok)
    sizes_ok = all(u["metadata"]["num_samples"] == u["sidecar"]["partition_size"] for u in upd)
    ok("num_samples = partition_size của client", sizes_ok)
    ratios = [u["metadata"]["num_samples"] / u["sidecar"]["manifest_n_k"] for u in upd]
    if info["scaled_subsample"]:
        ok("bản thu nhỏ: num_samples ≈ 2% n_k của manifest (1,5–2,5%)", all(0.015 <= x <= 0.025 for x in ratios),
           f"tỉ lệ {min(ratios):.4f}–{max(ratios):.4f}")
    else:
        ok("bản đầy đủ: num_samples = n_k của manifest", all(x == 1 for x in ratios))
    ok("mọi trọng số client trong một round là duy nhất",
       all(len({u["metadata"]["weights_hash"] for u in us}) == len(us) for us in by_round.values()))
    return out


def find_cross_run_collisions(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """update_id / nonce trùng giữa các RUN KHÁC NHAU dùng chung task_id (nội dung khác) -> bị ledger xem là DUPLICATE/NONCE_REUSED."""
    seen: dict[tuple[str, str], dict[str, Any]] = {}
    hits: list[dict[str, Any]] = []
    for d in docs:
        for u in d["updates"]:
            m = u["metadata"]
            key = (m["task_id"], m["update_id"])
            if key in seen and seen[key]["w"] != m["weights_hash"]:
                hits.append({"task_id": m["task_id"], "update_id": m["update_id"], "run_a": seen[key]["run"],
                             "run_b": d["_info"]["source_run"], "nonce": m["nonce"]})
            seen.setdefault(key, {"w": m["weights_hash"], "run": d["_info"]["source_run"]})
    return hits

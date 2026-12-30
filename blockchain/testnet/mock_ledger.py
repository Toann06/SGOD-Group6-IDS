from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional


@dataclass(frozen=True)
class HashRecord:
    key: str
    digest: str
    task_id: str
    round_id: int
    client_id: str
    model_id: str
    model_version: str
    tx_hash: str
    recorded_at: str


@dataclass
class MockHashLedger:
    """Local simulated blockchain/hash ledger for REQ-07 W08-C4 verification."""

    chain_mode: str = "simulated-local"
    records: Dict[str, HashRecord] = field(default_factory=dict)
    tx_log: List[dict] = field(default_factory=list)

    @staticmethod
    def build_key(task_id: str, round_id: int, client_id: str, model_id: str, model_version: str) -> str:
        return f"{task_id}:r{round_id}:{client_id}:{model_id}:{model_version}"

    def write_hash(
        self,
        *,
        task_id: str = "sgod-fl",
        round_id: int,
        client_id: str,
        model_id: str = "ids-model",
        model_version: str,
        digest: str,
        overwrite: bool = False,
    ) -> HashRecord:
        key = self.build_key(task_id, round_id, client_id, model_id, model_version)
        ts = datetime.now(timezone.utc).isoformat()
        if key in self.records and not overwrite:
            tx_hash = "0x" + hashlib.sha256(f"reject:{key}:{ts}".encode("utf-8")).hexdigest()[:40]
            self.tx_log.append(
                {
                    "timestamp": ts,
                    "chain_mode": self.chain_mode,
                    "action": "write_hash",
                    "key": key,
                    "digest": digest,
                    "tx_hash": tx_hash,
                    "status": "REJECTED_DUPLICATE",
                }
            )
            raise ValueError(f"Duplicate hash entry for key={key}")

        tx_hash = "0x" + hashlib.sha256(f"write:{key}:{digest}:{ts}".encode("utf-8")).hexdigest()[:40]
        rec = HashRecord(
            key=key,
            digest=digest,
            task_id=task_id,
            round_id=round_id,
            client_id=client_id,
            model_id=model_id,
            model_version=model_version,
            tx_hash=tx_hash,
            recorded_at=ts,
        )
        self.records[key] = rec
        self.tx_log.append(
            {
                "timestamp": ts,
                "chain_mode": self.chain_mode,
                "action": "write_hash",
                "key": key,
                "digest": digest,
                "tx_hash": tx_hash,
                "status": "CONFIRMED",
            }
        )
        return rec

    def query_hash(
        self,
        *,
        task_id: str = "sgod-fl",
        round_id: int,
        client_id: str,
        model_id: str = "ids-model",
        model_version: str,
    ) -> Optional[HashRecord]:
        key = self.build_key(task_id, round_id, client_id, model_id, model_version)
        rec = self.records.get(key)
        ts = datetime.now(timezone.utc).isoformat()
        tx_hash = "0x" + hashlib.sha256(f"query:{key}:{ts}".encode("utf-8")).hexdigest()[:40]
        self.tx_log.append(
            {
                "timestamp": ts,
                "chain_mode": self.chain_mode,
                "action": "query_hash",
                "key": key,
                "digest": rec.digest if rec else None,
                "tx_hash": tx_hash,
                "status": "FOUND" if rec else "NOT_FOUND",
            }
        )
        return rec

    def verify_hash(
        self,
        *,
        task_id: str = "sgod-fl",
        round_id: int,
        client_id: str,
        model_id: str = "ids-model",
        model_version: str,
        candidate_digest: str,
    ) -> bool:
        rec = self.query_hash(
            task_id=task_id,
            round_id=round_id,
            client_id=client_id,
            model_id=model_id,
            model_version=model_version,
        )
        matched = rec is not None and rec.digest == candidate_digest
        ts = datetime.now(timezone.utc).isoformat()
        tx_hash = "0x" + hashlib.sha256(f"verify:{matched}:{candidate_digest}:{ts}".encode("utf-8")).hexdigest()[:40]
        self.tx_log.append(
            {
                "timestamp": ts,
                "chain_mode": self.chain_mode,
                "action": "verify_hash",
                "key": self.build_key(task_id, round_id, client_id, model_id, model_version),
                "candidate_digest": candidate_digest,
                "tx_hash": tx_hash,
                "status": "MATCH" if matched else "MISMATCH",
            }
        )
        return matched

    def export_jsonl(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as fh:
            for item in self.tx_log:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

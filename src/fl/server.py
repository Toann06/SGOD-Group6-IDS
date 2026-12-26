"""C2 Week 4: transport-independent Federated Learning Server."""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from models.w04_a2 import (
    compute_state_dict_sha256,
    verify_checkpoint,
)
from src.fl.aggregation import fedavg
from src.fl.contracts import ClientUpdatePackage, GlobalWeightsPackage
from src.fl.validation import UpdateValidationError, UpdateValidator


class FLServer:
    """Manage global weights, client updates, and FL round lifecycle."""

    def __init__(
        self,
        *,
        task_id: str,
        checkpoint_path: str | Path,
        min_fit_clients: int = 2,
        local_epochs: int = 1,
        batch_size: int = 64,
        learning_rate: float = 0.001,
        max_failed_rounds: int = 3,
        round_log_path: str | Path | None = None,
    ) -> None:
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("task_id must not be empty")

        if (
            not isinstance(min_fit_clients, int)
            or isinstance(min_fit_clients, bool)
            or min_fit_clients <= 0
        ):
            raise ValueError("min_fit_clients must be a positive integer")

        if (
            not isinstance(local_epochs, int)
            or isinstance(local_epochs, bool)
            or local_epochs <= 0
        ):
            raise ValueError("local_epochs must be a positive integer")

        if (
            not isinstance(batch_size, int)
            or isinstance(batch_size, bool)
            or batch_size <= 0
        ):
            raise ValueError("batch_size must be a positive integer")

        if (
            isinstance(learning_rate, bool)
            or not isinstance(learning_rate, (int, float))
            or not math.isfinite(learning_rate)
            or learning_rate <= 0
        ):
            raise ValueError("learning_rate must be finite and positive")

        if (
            not isinstance(max_failed_rounds, int)
            or isinstance(max_failed_rounds, bool)
            or max_failed_rounds <= 0
        ):
            raise ValueError("max_failed_rounds must be a positive integer")

        self.task_id = task_id
        self.min_fit_clients = min_fit_clients
        self.local_epochs = local_epochs
        self.batch_size = batch_size
        self.learning_rate = float(learning_rate)
        self.max_failed_rounds = max_failed_rounds

        checkpoint = Path(checkpoint_path)
        metadata_path = checkpoint.with_suffix(".meta.json")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("model_id") in {"cnn1d_seq", "lstm_seq"}:
            from models.w06_a2.sequence_models import verify_checkpoint as verify_sequence_checkpoint

            self.model, self.checkpoint_meta = verify_sequence_checkpoint(
                checkpoint,
                require_frozen=True,
                verify_sha256=True,
            )
        else:
            self.model, self.checkpoint_meta = verify_checkpoint(
                checkpoint,
                require_frozen=True,
                verify_sha256=True,
                map_location="cpu",
            )

        self.global_state = self.model.export_cpu_state_dict()

        self.round_id = 1
        self.round_status = "initialized"
        self.server_status = "running"

        # Total failures and consecutive failures are tracked separately.
        self.round_failed_count = 0
        self.consecutive_failed_rounds = 0

        self.accepted_updates: list[ClientUpdatePackage] = []
        self.rejected_updates: list[dict[str, str]] = []
        self.round_history: list[dict[str, Any]] = []
        self.round_log_path = (
            Path(round_log_path) if round_log_path is not None else None
        )
        self.round_log_error: str | None = None
        self.round_started_at = time.monotonic()

        self.validator = UpdateValidator(
            task_id=self.task_id,
            model=self.model,
            round_id=self.round_id,
        )

    @property
    def model_signature(self) -> str:
        return self.model.compute_model_signature()

    @property
    def global_model_hash(self) -> str:
        return compute_state_dict_sha256(self.global_state)

    def create_global_package(self) -> GlobalWeightsPackage:
        """Create G3 package for a client."""

        if self.server_status == "stopped":
            raise RuntimeError("SERVER_STOPPED")

        if self.round_status != "initialized":
            raise RuntimeError("CURRENT_ROUND_NOT_ACTIVE")

        return GlobalWeightsPackage(
            task_id=self.task_id,
            round_id=self.round_id,
            model_id=self.model.model_id,
            model_version=self.model.model_version,
            model_signature=self.model_signature,
            global_state_dict={
                key: tensor.clone()
                for key, tensor in self.global_state.items()
            },
            global_model_hash=self.global_model_hash,
            local_epochs=self.local_epochs,
            batch_size=self.batch_size,
            learning_rate=self.learning_rate,
        )

    def submit_update(self, update: ClientUpdatePackage) -> bool:
        """Validate and accept one G4 client update."""

        if self.server_status == "stopped":
            self.rejected_updates.append(
                {
                    "client_id": getattr(update, "client_id", "unknown"),
                    "reason": "SERVER_STOPPED",
                }
            )
            return False

        if self.round_status != "initialized":
            self.rejected_updates.append(
                {
                    "client_id": getattr(update, "client_id", "unknown"),
                    "reason": "ROUND_NOT_ACTIVE",
                }
            )
            return False

        try:
            self.validator.validate(update)
            self.validator.mark_accepted(update)
            self.accepted_updates.append(update)
            return True

        except (UpdateValidationError, TypeError, ValueError) as exc:
            self.rejected_updates.append(
                {
                    "client_id": getattr(update, "client_id", "unknown"),
                    "reason": str(exc),
                }
            )
            return False

    def finalize_round(self) -> dict[str, Any]:
        """Aggregate updates or preserve old weights if insufficient."""

        if self.server_status == "stopped":
            raise RuntimeError("SERVER_STOPPED")

        if self.round_status != "initialized":
            raise RuntimeError("CURRENT_ROUND_NOT_ACTIVE")

        hash_before = self.global_model_hash
        valid_count = len(self.accepted_updates)

        if valid_count < self.min_fit_clients:
            self.round_status = "round_failed"
            self.round_failed_count += 1
            self.consecutive_failed_rounds += 1

            threshold_reached = (
                self.consecutive_failed_rounds >= self.max_failed_rounds
            )

            if threshold_reached:
                self.server_status = "stopped"

            result = {
                "status": self.round_status,
                "server_status": self.server_status,
                "round_id": self.round_id,
                "accepted_clients": valid_count,
                "required_clients": self.min_fit_clients,
                "total_samples": sum(
                    update.num_samples for update in self.accepted_updates
                ),
                "round_failed_count": self.round_failed_count,
                "consecutive_failed_rounds": self.consecutive_failed_rounds,
                "max_failed_rounds": self.max_failed_rounds,
                "failure_threshold_reached": threshold_reached,
                "global_model_hash_before": hash_before,
                "global_model_hash": self.global_model_hash,
            }
            self._record_round_history(result)
            return result

        try:
            new_state = fedavg(
                self.accepted_updates,
                reference_state=self.global_state,
            )
        except Exception as exc:
            # Preserve the previous global weights on aggregation failure.
            self.round_status = "round_failed"
            self.round_failed_count += 1
            self.consecutive_failed_rounds += 1
            threshold_reached = (
                self.consecutive_failed_rounds >= self.max_failed_rounds
            )
            if threshold_reached:
                self.server_status = "stopped"

            result = {
                "status": self.round_status,
                "server_status": self.server_status,
                "round_id": self.round_id,
                "accepted_clients": valid_count,
                "total_samples": sum(
                    update.num_samples for update in self.accepted_updates
                ),
                "round_failed_count": self.round_failed_count,
                "consecutive_failed_rounds": self.consecutive_failed_rounds,
                "max_failed_rounds": self.max_failed_rounds,
                "failure_threshold_reached": threshold_reached,
                "failure_reason": f"AGGREGATION_FAILED:{type(exc).__name__}:{exc}",
                "global_model_hash_before": hash_before,
                "global_model_hash": self.global_model_hash,
            }
            self._record_round_history(result)
            return result

        # Update the global model only after aggregation succeeds.
        self.global_state = new_state
        self.model.load_cpu_state_dict(new_state)
        self.round_status = "completed"

        # A successful round resets the consecutive failure counter.
        self.consecutive_failed_rounds = 0

        result = {
            "status": self.round_status,
            "server_status": self.server_status,
            "round_id": self.round_id,
            "accepted_clients": valid_count,
            "total_samples": sum(
                update.num_samples
                for update in self.accepted_updates
            ),
            "round_failed_count": self.round_failed_count,
            "consecutive_failed_rounds": self.consecutive_failed_rounds,
            "global_model_hash_before": hash_before,
            "global_model_hash": self.global_model_hash,
        }
        self._record_round_history(result)
        return result

    def _record_round_history(self, result: dict[str, Any]) -> None:
        """Keep an audit snapshot and optionally append it to a JSONL log."""
        entry = {
            **result,
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            "duration_seconds": round(time.monotonic() - self.round_started_at, 6),
            "accepted_client_ids": [
                update.client_id for update in self.accepted_updates
            ],
            "rejected_updates": [
                dict(update) for update in self.rejected_updates
            ],
        }
        self.round_history.append(entry)

        if self.round_log_path is not None:
            try:
                self.round_log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.round_log_path.open("a", encoding="utf-8") as log_file:
                    log_file.write(
                        json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n"
                    )
                self.round_log_error = None
            except OSError as exc:
                self.round_log_error = f"{type(exc).__name__}: {exc}"

    def start_next_round(self) -> None:
        """Start the next round if the server has not stopped."""

        if self.server_status == "stopped":
            raise RuntimeError("SERVER_STOPPED")

        if self.round_status not in {"completed", "round_failed"}:
            raise RuntimeError("CURRENT_ROUND_NOT_FINALIZED")

        self.round_id += 1
        self.accepted_updates.clear()
        self.rejected_updates.clear()

        self.validator.reset_round(self.round_id)
        self.round_status = "initialized"
        self.round_started_at = time.monotonic()

from __future__ import annotations

import hashlib
import unittest
from dataclasses import replace

import torch

from blockchain.simulator import (
    ContractValidationError,
    DuplicateUpdateError,
    PermissionDeniedError,
    PermissionedHashLedger,
    metadata_from_client_update,
    metadata_hash,
)
from models.w04_a2.mlp_baseline import compute_state_dict_sha256
from models.w05_a2.mlp_model import (
    compute_state_dict_sha256 as compute_w05_state_dict_sha256,
)
from src.fl.contracts import ClientUpdatePackage
from src.w08_a2.weight_impact_probe import compute_canonical_weights_sha256


class TestPermissionedHashLedger(unittest.TestCase):
    def setUp(self) -> None:
        state = {"layer.weight": torch.tensor([[0.25, -0.5]], dtype=torch.float32)}
        self.update = ClientUpdatePackage(
            task_id="task-01",
            round_id=2,
            client_id="client-01",
            update_id="update-01",
            model_id="ids-model",
            model_version="1.0.0",
            model_signature="model-signature-not-in-contract-v2",
            updated_state_dict=state,
            num_samples=12,
            weights_sha256=compute_state_dict_sha256(state),
            nonce="nonce-01",
            submitted_at_utc="2026-12-26T14:00:00Z",
        )
        self.metadata = metadata_from_client_update(self.update)
        self.ledger = PermissionedHashLedger(
            authorized_writers={"fl-server"},
            authorized_readers={"fl-server", "auditor"},
            authorized_participants={"task-01": {"client-01"}},
        )

    def test_write_read_and_verify_hash_contract(self) -> None:
        receipt = self.ledger.write_hash("fl-server", self.metadata)

        self.assertEqual(receipt.transaction_id, "simtx-00000001")
        self.assertEqual(receipt.metadata_hash, metadata_hash(self.metadata))
        self.assertEqual(receipt.metadata, self.metadata)
        self.assertTrue(self.ledger.verify_metadata("auditor", self.metadata))
        self.assertEqual(
            self.ledger.read_hash(
                "auditor", task_id="task-01", update_id="update-01"
            ),
            receipt,
        )

    def test_identical_retry_returns_existing_receipt(self) -> None:
        original = self.ledger.write_hash("fl-server", self.metadata)
        retry = self.ledger.write_hash("fl-server", self.metadata)

        self.assertEqual(retry, original)
        self.assertEqual(self.ledger.record_count, 1)

    def test_update_id_reuse_with_changed_content_is_rejected(self) -> None:
        self.ledger.write_hash("fl-server", self.metadata)
        changed = dict(self.metadata, weights_hash="f" * 64)

        with self.assertRaisesRegex(DuplicateUpdateError, "DUPLICATE_UPDATE_CONFLICT"):
            self.ledger.write_hash("fl-server", changed)

    def test_nonce_reuse_for_a_different_update_is_rejected(self) -> None:
        self.ledger.write_hash("fl-server", self.metadata)
        replay = dict(
            self.metadata,
            update_id="update-02",
            weights_hash="f" * 64,
        )

        with self.assertRaisesRegex(DuplicateUpdateError, "NONCE_REUSE"):
            self.ledger.write_hash("fl-server", replay)

    def test_participant_cannot_record_two_updates_in_one_round(self) -> None:
        self.ledger.write_hash("fl-server", self.metadata)
        duplicate_client_round = dict(
            self.metadata,
            update_id="update-02",
            nonce="nonce-02",
            weights_hash="f" * 64,
        )

        with self.assertRaisesRegex(
            DuplicateUpdateError, "DUPLICATE_CLIENT_UPDATE"
        ):
            self.ledger.write_hash("fl-server", duplicate_client_round)

    def test_invalid_hash_format_is_rejected(self) -> None:
        malformed = dict(self.metadata, weights_hash="not-a-sha256")

        with self.assertRaisesRegex(ContractValidationError, "INVALID_WEIGHTS_HASH"):
            self.ledger.write_hash("fl-server", malformed)

    def test_missing_field_and_unsupported_serialization_are_rejected(self) -> None:
        missing = dict(self.metadata)
        del missing["nonce"]
        wrong_version = dict(
            self.metadata, serialization_version="v1"
        )

        with self.assertRaisesRegex(
            ContractValidationError, "MISSING_REQUIRED_METADATA_FIELDS"
        ):
            self.ledger.write_hash("fl-server", missing)
        with self.assertRaisesRegex(
            ContractValidationError, "UNSUPPORTED_SERIALIZATION_VERSION"
        ):
            self.ledger.write_hash("fl-server", wrong_version)

    def test_writer_and_participant_allowlists_are_enforced(self) -> None:
        with self.assertRaisesRegex(PermissionDeniedError, "WRITER_NOT_AUTHORIZED"):
            self.ledger.write_hash("unknown-service", self.metadata)

        unauthorized_participant = dict(self.metadata, participant_id="client-02")
        with self.assertRaisesRegex(
            PermissionDeniedError, "PARTICIPANT_NOT_AUTHORIZED"
        ):
            self.ledger.write_hash("fl-server", unauthorized_participant)

    def test_reader_allowlist_is_enforced(self) -> None:
        with self.assertRaisesRegex(PermissionDeniedError, "READER_NOT_AUTHORIZED"):
            self.ledger.read_hash(
                "unknown-reader", task_id="task-01", update_id="update-01"
            )

    def test_metadata_tampering_does_not_match_record(self) -> None:
        self.ledger.write_hash("fl-server", self.metadata)
        tampered = dict(self.metadata, num_samples=13)

        self.assertFalse(self.ledger.verify_metadata("auditor", tampered))

    def test_weights_digest_is_recomputed_from_client_update(self) -> None:
        invalid_update = ClientUpdatePackage(
            **{
                **self.update.__dict__,
                "weights_sha256": "f" * 64,
            }
        )

        with self.assertRaisesRegex(
            ContractValidationError, "WEIGHTS_HASH_MISMATCH"
        ):
            metadata_from_client_update(invalid_update)

    def test_optional_null_is_distinct_from_absent(self) -> None:
        with_null = dict(self.metadata, training_config_hash=None)

        self.assertNotEqual(metadata_hash(with_null), metadata_hash(self.metadata))

    def test_excluded_receipt_fields_do_not_change_metadata_hash(self) -> None:
        with_receipt_fields = dict(
            self.metadata,
            metadata_hash="0" * 64,
            transaction_id="external-tx",
            recorded_at="2026-12-26T14:01:00Z",
            received_at="2026-12-26T14:01:00Z",
        )

        self.assertEqual(metadata_hash(with_receipt_fields), metadata_hash(self.metadata))

    def test_b2_required_only_golden_vector_matches(self) -> None:
        vector = {
            "contract_version": "v2",
            "task_id": "task-demo-001",
            "model_id": "mlp_baseline",
            "model_version": "1.0.0",
            "round_id": 1,
            "update_id": "task-demo-001-r1-client-01",
            "participant_id": "client-01",
            "weights_hash": "a" * 64,
            "hash_algorithm": "SHA-256",
            "serialization_version": "sgod-torch-bin-v1",
            "num_samples": 1000,
            "nonce": "nonce-1-client-01",
            "timestamp": "2026-12-04T09:00:00Z",
            "transaction_id": "ignored-tx-01",
        }

        self.assertEqual(
            metadata_hash(vector),
            "d43454161f87643977872faeec575a90844a6b079bad69a0435eb52a1c271160",
        )

    def test_c2_w05_and_w08_a2_weights_hashes_match_across_key_order(self) -> None:
        state = {
            "z.layer.weight": torch.tensor([[1.0, -2.0]], dtype=torch.float32),
            "a.layer.bias": torch.tensor([0.5], dtype=torch.float32),
        }
        reversed_state = dict(reversed(list(state.items())))

        expected = compute_state_dict_sha256(state)
        self.assertEqual(compute_w05_state_dict_sha256(state), expected)
        self.assertEqual(compute_canonical_weights_sha256(state), expected)
        self.assertEqual(compute_state_dict_sha256(reversed_state), expected)
        self.assertEqual(compute_w05_state_dict_sha256(reversed_state), expected)
        self.assertEqual(compute_canonical_weights_sha256(reversed_state), expected)

    def test_non_ascii_metadata_uses_utf8_json_without_ascii_escaping(self) -> None:
        non_ascii = dict(
            self.metadata,
            participant_id="client-é",
            dataset_version="hcrl-café",
            timestamp="2026-12-26T14:00:00+00:00",
        )
        canonical_json = (
            '{"contract_version":"v2","dataset_version":"hcrl-café",'
            '"hash_algorithm":"SHA-256","model_id":"ids-model",'
            '"model_version":"1.0.0","nonce":"nonce-01","num_samples":12,'
            '"participant_id":"client-é","round_id":2,'
            '"serialization_version":"sgod-torch-bin-v1",'
            '"task_id":"task-01","timestamp":"2026-12-26T14:00:00+00:00",'
            '"update_id":"update-01","weights_hash":"'
            + self.update.weights_sha256
            + '"}'
        )

        self.assertEqual(
            metadata_hash(non_ascii),
            hashlib.sha256(canonical_json.encode("utf-8")).hexdigest(),
        )

    def test_hash_accepts_poisoned_weights_when_digest_is_recomputed(self) -> None:
        poisoned_state = {
            name: tensor * -100.0
            for name, tensor in self.update.updated_state_dict.items()
        }
        poisoned_update = replace(
            self.update,
            update_id="poisoned-update",
            nonce="poisoned-nonce",
            updated_state_dict=poisoned_state,
            weights_sha256=compute_state_dict_sha256(poisoned_state),
        )
        poisoned_metadata = metadata_from_client_update(poisoned_update)

        receipt = self.ledger.write_hash("fl-server", poisoned_metadata)

        self.assertEqual(receipt.metadata["weights_hash"], poisoned_update.weights_sha256)
        self.assertTrue(self.ledger.verify_metadata("auditor", poisoned_metadata))


if __name__ == "__main__":
    unittest.main()

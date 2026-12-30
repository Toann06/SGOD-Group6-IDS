"""Unit tests for SGOD-P3-W09-B3 FL client hash/metadata & Server HTTP API."""

from __future__ import annotations

import copy
import hashlib
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.w05_a2.mlp_model import compute_state_dict_sha256, verify_checkpoint  # noqa: E402
from blockchain.simulator import PermissionedHashLedger  # noqa: E402
from src.fl.contracts import ClientUpdatePackage  # noqa: E402
from src.fl.server import FLServer  # noqa: E402
from src.fl.transport import encode_client_update  # noqa: E402
from src.w09_b3.client_hash_api import (  # noqa: E402
    ClientHashAPIServer,
    prepare_client_hash_submission,
    start_http_api_server,
    submit_update_http,
)

CHECKPOINT_23F = REPO_ROOT / "checkpoints" / "w05_a2" / "mlp_b2_baseline_a_23_best.pt"


class TestW09B3ClientHashAPI(unittest.TestCase):
    def setUp(self) -> None:
        if not CHECKPOINT_23F.is_file():
            raise unittest.SkipTest(f"Missing frozen checkpoint: {CHECKPOINT_23F}")
        self.model, self.meta = verify_checkpoint(CHECKPOINT_23F, require_frozen=True, verify_sha256=True)
        self.server = FLServer(
            task_id="sgod-w09-b3-test",
            checkpoint_path=CHECKPOINT_23F,
            min_fit_clients=1,
            local_epochs=1,
            batch_size=512,
            learning_rate=1e-3,
        )
        self.c3_ledger = PermissionedHashLedger(
            authorized_writers={"fl-server"},
            authorized_readers={"fl-server", "auditor"},
            authorized_participants={"sgod-w09-b3-test": {"iid-01", "iid-02"}},
        )
        self.api_server = ClientHashAPIServer(
            self.server,
            c3_ledger=self.c3_ledger,
            allowed_participants={"iid-01", "iid-02"},
        )

    def _make_pkg(self, client_id: str, nonce: str) -> ClientUpdatePackage:
        state = self.model.export_canonical_state_dict()
        return ClientUpdatePackage(
            task_id="sgod-w09-b3-test",
            round_id=1,
            client_id=client_id,
            update_id=f"sgod-w09-b3-test-r1-{client_id}",
            model_id=str(self.meta["model_id"]),
            model_version=str(self.meta["model_version"]),
            model_signature=str(self.meta["model_signature"]),
            updated_state_dict=dict(state),
            num_samples=500,
            weights_sha256=compute_state_dict_sha256(state),
            nonce=nonce,
            local_metrics={"train_loss": 0.05},
        )

    def test_http_submit_honest_and_reject_tampered_and_replay(self) -> None:
        httpd, base_url = start_http_api_server(self.api_server)
        try:
            sub1 = prepare_client_hash_submission(self._make_pkg("iid-01", "nonce-1"))
            code1, resp1 = submit_update_http(base_url, sub1)
            self.assertEqual(code1, 200)
            self.assertTrue(resp1["accepted"])
            self.assertEqual(resp1["status"], "VALID")
            self.assertEqual(resp1["ledger_readback"], "VERIFIED")
            self.assertEqual(resp1["transaction_id"], "simtx-00000001")
            self.assertTrue(
                self.c3_ledger.verify_metadata(
                    "auditor", sub1["metadata"]
                )
            )
            self.assertEqual(self.c3_ledger.record_count, 1)

            mismatch_pkg = self._make_pkg("iid-02", "nonce-mismatch")
            mismatch_key = next(iter(mismatch_pkg.updated_state_dict))
            mismatch_pkg.updated_state_dict[mismatch_key] = (
                mismatch_pkg.updated_state_dict[mismatch_key] + 0.001
            )
            mismatch = prepare_client_hash_submission(
                self._make_pkg("iid-02", "nonce-mismatch")
            )
            mismatch["envelope"] = encode_client_update(mismatch_pkg)
            mismatch["payload_sha256"] = hashlib.sha256(
                mismatch["envelope"]["weights"]
            ).hexdigest()
            code_mismatch, resp_mismatch = self.api_server.handle_submission(mismatch)
            self.assertEqual(code_mismatch, 422)
            self.assertEqual(resp_mismatch["status"], "INVALID")
            self.assertEqual(self.c3_ledger.record_count, 1)
            self.assertIsNone(
                self.api_server.ledger.get(
                    "sgod-w09-b3-test", mismatch["metadata"]["update_id"]
                )
            )

            bad_meta = copy.deepcopy(sub1)
            bad_meta["metadata"]["num_samples"] = 999999
            code_bad, resp_bad = submit_update_http(base_url, bad_meta)
            self.assertEqual(code_bad, 400)
            self.assertFalse(resp_bad["accepted"])
            self.assertEqual(resp_bad["status"], "METADATA_MISMATCH")

            bad_bytes = copy.deepcopy(prepare_client_hash_submission(self._make_pkg("iid-02", "nonce-2")))
            raw = bytearray(bad_bytes["envelope"]["weights"])
            raw[-1] ^= 0xFF
            bad_bytes["envelope"]["weights"] = bytes(raw)
            code_c3, resp_c3 = submit_update_http(base_url, bad_bytes)
            self.assertEqual(code_c3, 400)
            self.assertFalse(resp_c3["accepted"])
            self.assertEqual(resp_c3["status"], "C3_DECODE_ERROR")
            self.assertEqual(self.c3_ledger.record_count, 1)

            res = self.server.finalize_round()
            self.assertEqual(res["status"], "completed")
            self.assertEqual(res["accepted_clients"], 1)
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()

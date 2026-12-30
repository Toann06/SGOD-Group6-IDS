import hashlib
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blockchain.testnet.mock_ledger import MockHashLedger


def test_write_query_and_verify_match() -> None:
    ledger = MockHashLedger()
    digest = hashlib.sha256(b"weights-round-1-client-0").hexdigest()

    rec = ledger.write_hash(round_id=1, client_id="client_0", model_version="v1.0", digest=digest)
    assert rec.tx_hash.startswith("0x")

    queried = ledger.query_hash(round_id=1, client_id="client_0", model_version="v1.0")
    assert queried is not None
    assert queried.digest == digest

    assert ledger.verify_hash(round_id=1, client_id="client_0", model_version="v1.0", candidate_digest=digest)


def test_verify_detects_tampered_digest() -> None:
    ledger = MockHashLedger()
    digest = hashlib.sha256(b"weights-round-1-client-0").hexdigest()
    tampered = hashlib.sha256(b"weights-round-1-client-0-tampered").hexdigest()

    ledger.write_hash(round_id=1, client_id="client_0", model_version="v1.0", digest=digest)
    assert not ledger.verify_hash(round_id=1, client_id="client_0", model_version="v1.0", candidate_digest=tampered)


def test_duplicate_write_rejected_without_overwrite() -> None:
    ledger = MockHashLedger()
    digest = hashlib.sha256(b"weights-round-2-client-1").hexdigest()
    ledger.write_hash(round_id=2, client_id="client_1", model_version="v1.0", digest=digest)

    with pytest.raises(ValueError):
        ledger.write_hash(round_id=2, client_id="client_1", model_version="v1.0", digest=digest)

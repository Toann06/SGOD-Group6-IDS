param(
    [string]$OutLog = "artifacts/w08_c4/tx_logs.jsonl"
)

$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"

Write-Host "[1/2] Running REQ-07 contract unit tests..."
pytest .\tests\w08_c4\test_req07_mock_contract.py -q

Write-Host "[2/2] Generating simulated testnet transaction logs..."
python -c "import hashlib, pathlib, sys; sys.path.insert(0, '.'); from blockchain.testnet.mock_ledger import MockHashLedger; l=MockHashLedger(); d1=hashlib.sha256(b'r1-c0-v1').hexdigest(); d2=hashlib.sha256(b'r1-c1-v1').hexdigest(); l.write_hash(round_id=1, client_id='client_0', model_version='v1.0', digest=d1); l.write_hash(round_id=1, client_id='client_1', model_version='v1.0', digest=d2); l.query_hash(round_id=1, client_id='client_0', model_version='v1.0'); l.verify_hash(round_id=1, client_id='client_0', model_version='v1.0', candidate_digest=d1); l.verify_hash(round_id=1, client_id='client_1', model_version='v1.0', candidate_digest=hashlib.sha256(b'tampered').hexdigest()); l.export_jsonl(pathlib.Path(r'$OutLog')); print('TX_COUNT:', len(l.tx_log))"

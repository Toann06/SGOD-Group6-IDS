#!/usr/bin/env python
"""W09-B1.2: exercise the supplied B3/C2/C3 integration and W08-C4 local mock.
No raw dataset, no training; weights are derived from frozen checkpoints.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from blockchain.simulator import PermissionedHashLedger
from blockchain.testnet.mock_ledger import MockHashLedger
from models.w04_a2 import compute_state_dict_sha256
from src.fl.contracts import ClientUpdatePackage
from src.fl.server import FLServer
from src.fl.transport import encode_client_update
from src.w08_b1.hash_metadata import compute_metadata_hash
from src.w09_b1.verify import API_VERSION, verify_payload
from src.w09_b3.client_hash_api import ClientHashAPIServer, prepare_client_hash_submission, start_http_api_server, submit_update_http

CHECKPOINTS = {
    'mlp': 'checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt',
    'cnn': 'checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.pt',
}


def run(out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    events = []
    for tag, rel in CHECKPOINTS.items():
        task = f'w09-b1-e2e-{tag}'
        server = FLServer(task_id=task, checkpoint_path=ROOT / rel, min_fit_clients=1)
        ledger = PermissionedHashLedger(authorized_writers={'fl-server'}, authorized_readers={'fl-server', 'auditor'},
                                         authorized_participants={task: {'iid-01', 'iid-02'}})
        api = ClientHashAPIServer(server, c3_ledger=ledger, allowed_participants={'iid-01', 'iid-02'})
        state = {k: v.clone() + 0.125 for k,v in server.global_state.items()}
        def package(client='iid-01'):
            return ClientUpdatePackage(task_id=task, round_id=1, client_id=client,
                update_id=f'{tag}-{client}', model_id=server.model.model_id,
                model_version=server.model.model_version, model_signature=server.model.compute_model_signature(),
                updated_state_dict={k:v.clone() for k,v in state.items()}, num_samples=100,
                weights_sha256=compute_state_dict_sha256(state), nonce=f'{tag}-{client}-nonce',
                submitted_at_utc='2026-12-31T00:00:00Z')
        httpd, url = start_http_api_server(api)
        def record(name, expected, actual, passed, **details):
            events.append({'model':tag, 'case':name, 'expected':expected, 'actual':actual, 'passed':bool(passed), **details})
        try:
            honest = prepare_client_hash_submission(package())
            # Independent mutations of a new submission; no valid record exists yet.
            def reject(name, sub, expected, http_expected):
                before = (ledger.record_count, len(server.accepted_updates), len(api.ledger.by_update))
                code, response = submit_update_http(url, sub)
                after = (ledger.record_count, len(server.accepted_updates), len(api.ledger.by_update))
                record(name, expected, response.get('status'), code == http_expected and response.get('status') == expected and not response.get('accepted') and before == after,
                       http_status=code, state_before=before, state_after=after, response=response)
            for field, value, status, code in [
                ('participant_id','iid-02','METADATA_MISMATCH',422),
                ('task_id','other-task','METADATA_MISMATCH',422),
                ('model_id','other-model','METADATA_MISMATCH',422),
                ('model_version','9.9.9','METADATA_MISMATCH',422),
                ('update_id','other-update','METADATA_MISMATCH',422),
                ('num_samples',999,'METADATA_MISMATCH',422),
                ('nonce','other-nonce','METADATA_MISMATCH',422),
                ('timestamp','2026-12-30T00:00:00Z','METADATA_MISMATCH',422),
                ('round_id',2,'ROUND_MISMATCH',400),
                ('contract_version','v1','VERSION_MISMATCH',400),
                ('serialization_version','v1','VERSION_MISMATCH',400),
                ('weights_hash','not-sha256','INVALID_METADATA',400),
            ]:
                sub = copy.deepcopy(honest)
                sub['metadata'][field] = value
                sub['metadata']['metadata_hash'] = compute_metadata_hash(sub['metadata'])
                reject(f'metadata-{field}',sub,status,code)
            sub = copy.deepcopy(honest)
            altered = package()
            key = next(iter(altered.updated_state_dict))
            altered.updated_state_dict[key] += 1
            sub['envelope'] = encode_client_update(altered)
            sub['payload_sha256'] = hashlib.sha256(sub['envelope']['weights']).hexdigest()
            reject('weights-mismatch', sub, 'INVALID',422)
            sub = copy.deepcopy(honest)
            sub['envelope']['weights'] = sub['envelope']['weights'][:-7]
            reject('truncated-payload',sub,'C3_DECODE_ERROR',400)
            sub = copy.deepcopy(honest)
            sub['envelope']['model_signature'] = 'wrong-signature'
            reject('wrong-model-signature',sub,'INVALID',422)
            code, resp = submit_update_http(url, honest)
            meta = honest['metadata']
            rec = ledger.read_hash('auditor',task_id=task,update_id=meta['update_id'])
            verified = verify_payload(meta,honest['envelope']['weights'],rec,expected_round=1,
                                     expected_model_id=meta['model_id'],expected_model_version=meta['model_version'])
            record('valid-http-ledger-readback','VALID',resp.get('status'),code==200 and resp.get('accepted') and resp.get('ledger_readback')=='VERIFIED' and verified=='VALID' and ledger.record_count==1,
                   http_status=code,response=resp,readback_b1=verified)
            round_result = server.finalize_round()
            record('fl-round-finalized','completed',round_result['status'],round_result['status']=='completed' and round_result['accepted_clients']==1,
                   accepted_clients=round_result['accepted_clients'])
            # W08-C4 supports semantic weights digest only, not the v2 metadata digest.
            mock = MockHashLedger()
            args = dict(task_id=task,round_id=1,client_id=meta['participant_id'],model_id=meta['model_id'],model_version=meta['model_version'])
            receipt = mock.write_hash(**args,digest=meta['weights_hash'])
            good = mock.verify_hash(**args,candidate_digest=meta['weights_hash'])
            bad = mock.verify_hash(**args,candidate_digest=compute_state_dict_sha256(altered.updated_state_dict))
            record('w08-c4-local-mock','MATCH/MISMATCH',f'{good}/{bad}',good and not bad,chain_mode=mock.chain_mode,simulated_tx=receipt.tx_hash)
            mock.export_jsonl(out / f'w08_c4_{tag}_mock.jsonl')
        finally:
            httpd.shutdown(); httpd.server_close()
        (out / f'{tag}_http_audit.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in api.audit_log),encoding='utf-8')
    report = {'task':'SGOD-P3-W09-B1','req':'REQ-08','version':API_VERSION,
              'backend':'C3 in-memory simulator + W08-C4 simulated-local mock; not a real blockchain',
              'evidence':'checkpoint-derived mock updates over loopback HTTP; no local training',
              'passed':sum(e['passed'] for e in events),'total':len(events),'events':events}
    report['failed']=report['total']-report['passed']
    report['status']='PASS' if report['total'] and not report['failed'] else 'FAIL'
    (out/'integration_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    for e in events:
        print(f"{'PASS' if e['passed'] else 'FAIL'} {e['model']} {e['case']} expected={e['expected']} actual={e['actual']}")
    print(f"{report['status']}: {report['passed']}/{report['total']}")
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir',type=Path,default=ROOT/'results/w09_b1')
    args=parser.parse_args()
    raise SystemExit(0 if run(args.out_dir)['status']=='PASS' else 1)

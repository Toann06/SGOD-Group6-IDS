from pathlib import Path
import numpy as np
import pytest
import torch
from models.w05_a2.mlp_model import verify_checkpoint
from models.w05_a2.feature_profiles import FEATURE_ORDER_23, FEATURE_ORDER_22
from src.w04_b3.local_client import ClientSpec, LocalSoftmaxClient
ROOT = Path(__file__).resolve().parents[1]

@pytest.mark.parametrize('dim,tag,order', [(23,'a_23',FEATURE_ORDER_23),(22,'b_22',FEATURE_ORDER_22)])
def test_checkpoint(dim,tag,order):
    model, meta = verify_checkpoint(ROOT / 'checkpoints/w05_a2' / f'mlp_b2_baseline_{tag}_best.pt', require_frozen=True)
    assert meta['feature_order'] == list(order)
    assert meta['scaler_policy'] == 'train_only_standard_scaler'
    assert len(meta['scaler_stats']['mean']) == dim
    with torch.no_grad():
        logits = model(torch.zeros(2,dim,dtype=torch.float32))
    assert logits.shape == (2,5) and logits.dtype == torch.float32
    assert torch.isfinite(logits).all()
    client = LocalSoftmaxClient(np.zeros((2,18),np.float32),np.zeros(2,np.int64),ClientSpec('review'))
    with pytest.raises(ValueError):
        client.set_parameters([v.detach().numpy() for v in model.state_dict().values()])

def test_prediction_alignment():
    paths = sorted((ROOT/'results/w05_a2').glob('predictions_*.npz'))
    assert len(paths)==6
    with np.load(paths[0],allow_pickle=False) as ref:
        ids, labels = ref['sample_ids'],ref['y_true']
    assert len(ids)==15002 and len(np.unique(ids))==len(ids)
    for path in paths:
        with np.load(path,allow_pickle=False) as a:
            assert np.array_equal(a['sample_ids'],ids)
            assert np.array_equal(a['y_true'],labels)
            assert np.isfinite(a['y_prob']).all()
            assert np.allclose(a['y_prob'].sum(axis=1),1,atol=1e-5)
            assert np.array_equal(a['y_prob'].argmax(axis=1),a['y_pred'])

def test_legacy_checkpoint():
    from models.w04_a2.mlp_baseline import verify_checkpoint as verify_legacy
    model, meta = verify_legacy(ROOT/'checkpoints/w04_a2/mlp_hcrl_frame_18_real_100k.pt',require_frozen=True)
    assert meta['scaler_policy']=='PENDING_MENTOR'
    with torch.no_grad():
        assert model(torch.zeros(2,18)).shape==(2,5)

@pytest.mark.parametrize('tag',['a_23','b_22'])
def test_c2_load(tag):
    from src.fl.server import FLServer
    server = FLServer(task_id='review',checkpoint_path=ROOT/'checkpoints/w05_a2'/f'mlp_b2_baseline_{tag}_best.pt')
    package = server.create_global_package()
    assert package.model_signature == server.model_signature

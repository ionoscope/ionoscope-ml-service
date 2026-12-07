import hashlib
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.schemas.prediction import PredictionRequest
from app.services.tabpfn_service import TabPFNRuntime
from app.tabpfn_main import app


def test_committed_context_matches_its_manifest():
    from pathlib import Path
    from app.services.tabpfn_service import verified_bytes
    directory = Path(__file__).resolve().parents[1]/'configs/tabpfn'
    manifest = json.loads((directory/'manifest.json').read_text())
    context = json.loads(verified_bytes(directory/'context.json',manifest['context_sha256']))
    assert len(context['x']) == len(context['y']) == manifest['train_rows']
    assert all(len(row) == len(context['feature_columns']) for row in context['x'])


class Model:
    def __init__(self, **kwargs):
        assert kwargs['device'] == 'cpu'
    def fit(self, x, y):
        assert len(x) == len(y) == 2
    def predict(self, x):
        assert list(x.columns) == ['foF2','gfz_Kp']
        assert np.isnan(x.gfz_Kp.iloc[0])
        return [5.12345]


@pytest.fixture
def bundle(tmp_path):
    context = json.dumps({'feature_columns':['foF2','gfz_Kp'],'x':[[4,1],[5,2]],'y':[4.1,5.1]}).encode()
    (tmp_path/'context.json').write_bytes(context)
    (tmp_path/'model.ckpt').write_bytes(b'trusted-test-weights')
    (tmp_path/'manifest.json').write_text(json.dumps({
        'context_sha256':hashlib.sha256(context).hexdigest(),
        'checkpoint_sha256':hashlib.sha256(b'trusted-test-weights').hexdigest(),
        'train_rows':2,'model_version':'test','n_estimators':4,'random_state':42,'fit_mode':'fit_with_cache',
        'attribution':'Built with PriorLabs-TabPFN'}))
    return tmp_path


def test_context_and_weights_are_verified_before_model_load(bundle):
    (bundle/'model.ckpt').write_bytes(b'corrupted')
    with pytest.raises(ValueError,match='Checksum mismatch'):
        TabPFNRuntime(bundle,factory=lambda **_:pytest.fail('must not initialize'))


def test_missing_optional_features_and_busy_service(bundle):
    runtime = TabPFNRuntime(bundle,factory=Model)
    payload = PredictionRequest(station='tr169',features={'foF2':5})
    assert runtime.predict(payload).prediction == 5.123
    runtime.lock.acquire()
    with pytest.raises(BlockingIOError):
        runtime.predict(payload)
    runtime.lock.release()
    assert runtime.predict(payload).station == 'TR169'


def test_error_does_not_keep_runtime_locked(bundle):
    runtime = TabPFNRuntime(bundle,factory=Model)
    runtime.model.predict = lambda _: [np.nan]
    with pytest.raises(ValueError,match='Non-finite'):
        runtime.predict(PredictionRequest(station='TR169',features={'foF2':5}))
    assert runtime.lock.acquire(blocking=False)
    runtime.lock.release()


def test_isolated_endpoint_contract_and_overload(bundle):
    app.state.runtime = TabPFNRuntime(bundle,factory=Model)
    client = TestClient(app)
    payload = {'station':'TR169','features':{'foF2':5}}
    response = client.post('/api/v1/predict',json=payload)
    assert response.status_code == 200
    assert response.json()['model'] == 'TabPFNRegressor-v2-experimental'
    app.state.runtime.lock.acquire()
    try:
        response = client.post('/api/v1/predict',json=payload)
        assert response.status_code == 503
        assert response.headers['retry-after'] == '5'
        # Health remains available while inference is busy.
        assert client.get('/health').status_code == 200
    finally:
        app.state.runtime.lock.release()
    assert client.post('/api/v1/predict',json={'station':'TR169','features':{}}).status_code == 422


def test_primary_api_does_not_import_optional_runtime():
    import subprocess
    import sys
    result = subprocess.run([sys.executable,'-c',
        "import sys; from app.main import app; assert 'tabpfn' not in sys.modules; assert 'torch' not in sys.modules; assert 'app.services.tabpfn_service' not in sys.modules"],
        capture_output=True,text=True)
    assert result.returncode == 0, result.stderr


def test_download_retries_network_error_and_never_promotes_corrupt_weights(tmp_path,monkeypatch):
    import io
    from scripts import download_tabpfn_checkpoint as download
    manifest = {'checkpoint_url':'https://huggingface.co/Prior-Labs/TabPFN-v2-reg/resolve/02a44705ff7790b50cded404bc59adb94da456a1/tabpfn-v2-regressor.ckpt',
                'checkpoint_sha256':hashlib.sha256(b'valid').hexdigest()}
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    attempts = []
    def fetch(*args,**kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            raise TimeoutError('temporary network issue')
        return io.BytesIO(b'valid')
    monkeypatch.setattr(download,'urlopen',fetch)
    monkeypatch.setattr(download.time,'sleep',lambda _:None)
    download.main(tmp_path)
    assert len(attempts) == 2
    assert (tmp_path/'model.ckpt').read_bytes() == b'valid'
    monkeypatch.setattr(download,'urlopen',lambda *a,**k:io.BytesIO(b'corrupt'))
    with pytest.raises(ValueError,match='checksum mismatch'):
        download.main(tmp_path)
    assert (tmp_path/'model.ckpt').read_bytes() == b'valid'
    assert not (tmp_path/'model.ckpt.part').exists()

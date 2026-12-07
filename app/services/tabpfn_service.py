"""Explicit, offline TabPFN runtime, used only by the isolated optional service."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from threading import Lock

import numpy as np
import pandas as pd

from app.schemas.prediction import PredictionRequest, PredictionResponse


def verified_bytes(path: Path, expected: str) -> bytes:
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f'Checksum mismatch: {path.name}')
    return payload


class TabPFNRuntime:
    def __init__(self, directory: Path, factory=None):
        self.manifest = json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
        context = json.loads(verified_bytes(directory/'context.json',self.manifest['context_sha256']))
        verified_bytes(directory/'model.ckpt',self.manifest['checkpoint_sha256'])
        self.columns = context['feature_columns']
        if not self.columns or len(set(self.columns)) != len(self.columns):
            raise ValueError('Invalid feature schema')
        x = pd.DataFrame(context['x'],columns=self.columns,dtype=float)
        y = np.asarray(context['y'],dtype=float)
        if len(x) != self.manifest['train_rows'] or len(x) != len(y) or not np.isfinite(y).all():
            raise ValueError('Invalid training context')
        if factory is None:
            from tabpfn import TabPFNRegressor
            factory = TabPFNRegressor
        self.model = factory(device='cpu', model_path=str(directory/'model.ckpt'),
                             n_estimators=self.manifest['n_estimators'],
                             random_state=self.manifest['random_state'], fit_mode=self.manifest['fit_mode'])
        self.model.fit(x,y)
        self.lock = Lock()

    def predict(self, request: PredictionRequest) -> PredictionResponse:
        # Refuse concurrent expensive requests rather than exhaust memory or queue.
        if not self.lock.acquire(blocking=False):
            raise BlockingIOError('TabPFN is busy')
        try:
            x = pd.DataFrame([{c:request.features.get(c,np.nan) for c in self.columns}],columns=self.columns,dtype=float)
            value = float(self.model.predict(x)[0])
            if not np.isfinite(value):
                raise ValueError('Non-finite prediction')
            return PredictionResponse(station=request.station,parameter='foF2',prediction=round(value,3),
                unit='MHz',horizon='15min',model='TabPFNRegressor-v2-experimental',
                model_version=self.manifest['model_version'])
        finally:
            self.lock.release()

"""Optional sidecar. Never imported by the primary app or used as its fallback."""
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request

from app.schemas.prediction import PredictionRequest, PredictionResponse
from app.services.tabpfn_service import TabPFNRuntime


@asynccontextmanager
async def lifespan(app):
    # Fail startup on invalid assets. No download or training during HTTP requests.
    app.state.runtime = TabPFNRuntime(Path(os.environ.get('IONOSCOPE_TABPFN_DIR','/app/tabpfn_models')))
    yield


app = FastAPI(title='IonoScope experimental TabPFN — Built with PriorLabs-TabPFN',lifespan=lifespan)


@app.get('/health')
def health():
    return {'status':'ok','service':'ionoscope-tabpfn','experimental':True}


@app.get('/api/v1/model-info')
def model_info(request: Request):
    runtime = request.app.state.runtime
    return {'artifact_loaded':True,'experimental':True,'model':'TabPFNRegressor-v2-experimental',
            'model_version':runtime.manifest['model_version'],'train_rows':runtime.manifest['train_rows'],
            'feature_count':len(runtime.columns),'attribution':runtime.manifest['attribution']}


@app.post('/api/v1/predict',response_model=PredictionResponse)
def predict(payload: PredictionRequest, request: Request):
    try:
        return request.app.state.runtime.predict(payload)
    except BlockingIOError as exc:
        raise HTTPException(503,detail={'code':'tabpfn_busy','message':'Experimental model is busy'},headers={'Retry-After':'5'}) from exc
    except Exception as exc:
        logging.getLogger(__name__).exception('TabPFN prediction failed')
        raise HTTPException(503,detail={'code':'tabpfn_unavailable','message':'Experimental model is unavailable'}) from exc

"""Chronological foF2 benchmark; never replaces the served model."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import time
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_production_model import load_training_frame, split_train_test, metric_record, FUTURE_DERIVED_MARKERS


def tabpfn_model(device, checkpoint):
    from tabpfn import TabPFNRegressor
    # Explicit local checkpoint prevents a changing default model and keeps
    # license acceptance/download outside the benchmark timer.
    if not Path(checkpoint).is_file():
        raise FileNotFoundError('Provide a downloaded, licensed checkpoint with --checkpoint')
    return TabPFNRegressor(device=device, model_path=checkpoint,
                          n_estimators=4, random_state=42, fit_mode='fit_with_cache')


def measure(model, train_x, train_y, test_x, repeats, fit=True):
    def sync():
        if 'torch' in sys.modules:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
    sync(); start = time.perf_counter()
    if fit:
        model.fit(train_x, train_y)
    sync(); fit_seconds = time.perf_counter() - start if fit else None
    start = time.perf_counter(); pred = np.asarray(model.predict(test_x))
    sync(); first = time.perf_counter() - start
    batch, single = [], []
    for _ in range(repeats):
        start = time.perf_counter(); model.predict(test_x); sync()
        batch.append(time.perf_counter() - start)
        start = time.perf_counter(); model.predict(test_x.iloc[:1]); sync()
        single.append(time.perf_counter() - start)
    if pred.shape != (len(test_x),) or not np.isfinite(pred).all():
        raise ValueError('Non-finite or invalid predictions')
    return pred, {'fit_seconds': fit_seconds, 'first_batch_seconds': first,
                  'fit_plus_first_batch_seconds': fit_seconds + first if fit else None,
                  'warm_batch_median_seconds': float(np.median(batch)),
                  'warm_single_median_ms': float(np.median(single)*1000),
                  'warm_single_p95_ms': float(np.quantile(single, .95)*1000)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features-dir', required=True)
    p.add_argument('--schema', required=True, help='Trusted production artifact; only feature schema is used')
    p.add_argument('--test-start', required=True)
    p.add_argument('--test-end', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--checkpoint')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--train-rows', type=int, default=1000)
    p.add_argument('--test-rows', type=int, default=256)
    p.add_argument('--repeats', type=int, default=10)
    p.add_argument('--baselines-only', action='store_true')
    a = p.parse_args()
    if min(a.train_rows, a.test_rows, a.repeats) < 1:
        p.error('row counts and repeats must be positive')
    if not a.baselines_only and not a.checkpoint:
        p.error('--checkpoint is required unless --baselines-only')
    from sklearn._loss import _loss
    sys.modules.setdefault('_loss', _loss)
    artifact = joblib.load(a.schema)
    cols = list(artifact['feature_columns'])
    if any(any(m in c for m in FUTURE_DERIVED_MARKERS) or c in {'actual','prediction','partition','persistence'} for c in cols):
        raise ValueError('Unsafe feature schema')
    paths = sorted((Path(a.features_dir)/'stations').glob('*_features.csv'))
    frame = load_training_frame(paths, 'foF2_target_15min', 0, 0, 42, cols)
    train, test = split_train_test(frame, a.test_start)
    end = pd.to_datetime(a.test_end, utc=True)
    if end <= pd.to_datetime(a.test_start, utc=True):
        raise ValueError('test-end must follow test-start')
    test = test[pd.to_datetime(test.time_utc, utc=True)+pd.Timedelta(minutes=30) <= end]
    def usable(f):
        return f.loc[np.isfinite(f.foF2) & np.isfinite(f.foF2_target_15min)].copy()
    train, test = usable(train), usable(test)
    available = {'train': len(train), 'test': len(test)}
    train = train.sample(min(a.train_rows,len(train)), random_state=42).sort_values(['time_utc','station']).reset_index(drop=True)
    test = test.sample(min(a.test_rows,len(test)), random_state=43).sort_values(['time_utc','station']).reset_index(drop=True)
    if train.empty or test.empty:
        raise ValueError('No valid chronological train/test pairs')
    x, xt = [f[cols].astype('float64').replace([np.inf,-np.inf],np.nan) for f in (train,test)]
    y = train.foF2_target_15min
    out = Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    predictions = test[['station','time_utc','foF2','foF2_target_15min']].copy()
    models = {'ionoscope_served': artifact['model']}
    report = {'config': vars(a), 'available_pairs': available, 'train_rows':len(train),'test_rows':len(test),
              'feature_columns':cols, 'python':platform.python_version(), 'platform':platform.platform(),
              'versions': {m:importlib.metadata.version(m) for m in ['numpy','pandas','scikit-learn']},
              'input_sha256':{str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},
              'train_target_end_max':str((pd.to_datetime(train.time_utc,utc=True)+pd.Timedelta(minutes=30)).max()),
              'served_metadata':artifact['metadata'],
              'served_sha256':hashlib.sha256(Path(a.schema).read_bytes()).hexdigest(),
              'models':{},
              'limits':['Offline feature availability must be audited separately; not a live service latency test.',
                        'Served model is frozen; TabPFN uses a capped historical sample. Training budgets differ.',
                        'Served artifact lacks complete training provenance; independence of its test period is not certified.',
                        'No hyperparameter search; one temporal holdout; no claim of general superiority.']}
    if not a.baselines_only:
        report['versions']['tabpfn'] = importlib.metadata.version('tabpfn')
        import torch
        report['versions']['torch'] = torch.__version__
        report['tabpfn_settings'] = {'n_estimators':4, 'fit_mode':'fit_with_cache', 'random_state':42}
        report['hardware'] = {'processor':platform.processor(), 'torch_threads':torch.get_num_threads(),
                              'cuda_device':torch.cuda.get_device_name() if a.device == 'cuda' and torch.cuda.is_available() else None}
        report['checkpoint_sha256'] = hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest()
        models['tabpfn'] = lambda: tabpfn_model(a.device,a.checkpoint)
    for name, model in models.items():
        try:
            print(f'{name}: starting', flush=True)
            if name == 'tabpfn':
                model = model()
            pred, timing = measure(model,x,y,xt,a.repeats,fit=name != 'ionoscope_served')
            predictions[name] = pred
            report['models'][name] = {'metrics':metric_record(test.foF2_target_15min,pred),'timing':timing,
                'per_station':{str(s):metric_record(g.foF2_target_15min,g[name]) for s,g in predictions.groupby('station')}}
        except Exception as exc:
            report['models'][name] = {'error':f'{type(exc).__name__}: {exc}'}
        (out/'benchmark.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
        predictions.to_csv(out/'predictions.csv',index=False)
        print(name, report['models'][name].get('timing',report['models'][name].get('error')),flush=True)
    if any('error' in r for r in report['models'].values()):
        raise SystemExit(1)
    if 'tabpfn' in report['models']:
        served, tab = [report['models'][name] for name in ['ionoscope_served','tabpfn']]
        report['comparison'] = {
            'tabpfn_mae_change_percent':100*(tab['metrics']['mae']/served['metrics']['mae']-1) if served['metrics']['mae'] else None,
            'single_prediction_speedup_served_over_tabpfn':served['timing']['warm_single_median_ms']/tab['timing']['warm_single_median_ms'],
            'batch_speedup_served_over_tabpfn':served['timing']['warm_batch_median_seconds']/tab['timing']['warm_batch_median_seconds'],
            'interpretation':'Speedup > 1 favours TabPFN; MAE change < 0 favours TabPFN. Pilot only.'}
        (out/'benchmark.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')


if __name__ == '__main__':
    main()

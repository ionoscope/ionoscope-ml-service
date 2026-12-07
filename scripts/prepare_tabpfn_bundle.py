"""Freeze a small, auditable TabPFN context. Does not modify production models."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_production_model import load_training_frame, split_train_test, FUTURE_DERIVED_MARKERS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features-dir', required=True)
    p.add_argument('--schema', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--cutoff', default='2025-10-01T00:00:00Z')
    p.add_argument('--rows', type=int, default=200)
    a = p.parse_args()
    if not 1 <= a.rows <= 1000:
        p.error('rows must be 1..1000 for the CPU experimental service')
    from sklearn._loss import _loss
    sys.modules.setdefault('_loss', _loss)
    columns = list(joblib.load(a.schema)['feature_columns'])
    if any(any(m in c for m in FUTURE_DERIVED_MARKERS) for c in columns):
        raise ValueError('Unsafe feature schema')
    paths = sorted((Path(a.features_dir)/'stations').glob('*_features.csv'))
    frame = load_training_frame(paths, 'foF2_target_15min', 0, 0, 42, columns)
    train, _ = split_train_test(frame, a.cutoff)
    train = train.loc[np.isfinite(train.foF2) & np.isfinite(train.foF2_target_15min)]
    train = train.sample(min(a.rows,len(train)),random_state=42).sort_values(['time_utc','station']).reset_index(drop=True)
    if train.empty:
        raise ValueError('No valid training context')
    x = train[columns].astype(float).replace([np.inf,-np.inf],np.nan)
    context = {'feature_columns':columns, 'x':json.loads(x.to_json(orient='values')),
               'y':train.foF2_target_15min.tolist()}
    directory = Path(a.output_dir); directory.mkdir(parents=True,exist_ok=True)
    payload = (json.dumps(context,separators=(',',':'),allow_nan=False)+'\n').encode()
    (directory/'context.json').write_bytes(payload)
    manifest = {
        'model_version':'tabpfn-v2-fof2-pilot-1', 'experimental':True,
        'attribution':'Built with PriorLabs-TabPFN',
        'checkpoint_url':'https://huggingface.co/Prior-Labs/TabPFN-v2-reg/resolve/02a44705ff7790b50cded404bc59adb94da456a1/tabpfn-v2-regressor.ckpt',
        'checkpoint_sha256':'2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736',
        'context_sha256':hashlib.sha256(payload).hexdigest(),
        'train_rows':len(train), 'cutoff':a.cutoff,
        'train_target_end_max':str((pd.to_datetime(train.time_utc,utc=True)+pd.Timedelta(minutes=30)).max()),
        'input_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        'schema_sha256':hashlib.sha256(Path(a.schema).read_bytes()).hexdigest(),
        'n_estimators':4, 'random_state':42, 'fit_mode':'fit_with_cache',
        'limits':['Pilot context, 200 historical rows; not validated for live production use.',
                  'Primary model remains unchanged.']}
    (directory/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()

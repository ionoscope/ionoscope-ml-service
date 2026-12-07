import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from scripts.benchmark_tabpfn import measure, tabpfn_model
from scripts.train_production_model import split_train_test


def test_boundary_target_interval_does_not_leak():
    frame = pd.DataFrame({'time_utc': pd.date_range('2025-09-30 23:15', periods=5, freq='15min', tz='UTC')})
    train, test = split_train_test(frame, '2025-10-01')
    assert train.index.tolist() == [0, 1]
    assert test.index.tolist() == [2, 3, 4]


def test_measure_scores_full_batch_and_rejects_nonfinite():
    x = pd.DataFrame({'foF2': [1., 2., 3.]})
    pred, timing = measure(DummyRegressor(), x, [1., 2., 3.], x, 2)
    assert pred.tolist() == [2., 2., 2.]
    assert all(v >= 0 for v in timing.values())
    class Invalid(DummyRegressor):
        def predict(self, x):
            return np.full(len(x), np.inf)
    with pytest.raises(ValueError, match='Non-finite'):
        measure(Invalid(), x, [1., 2., 3.], x, 1)


def test_served_model_is_never_refitted():
    class Frozen(DummyRegressor):
        def fit(self, *args):
            raise AssertionError('served artifact must remain frozen')
        def predict(self, x):
            return np.ones(len(x))
    x = pd.DataFrame({'foF2': [1., 2.]})
    pred, timing = measure(Frozen(), x, [1., 2.], x, 2, fit=False)
    assert pred.tolist() == [1., 1.]
    assert timing['fit_seconds'] is None

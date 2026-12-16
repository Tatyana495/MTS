import numpy as np
import pandas as pd
import pytest
from src.task35_review import load_group_ids, lead_distribution, regression_buckets, resource_report
from src.task35_resources import ResourceMonitor


def test_top_groups_use_train_only_and_stable_ties():
    table = pd.DataFrame({'tower_id': [3,2,1,4], 'mean_load': [2,3,3,1]})
    groups = load_group_ids(table)
    assert groups['top10pct'] == [1]
    assert groups['top25pct'] == [1]
    assert groups['top20'] == [1,2,3,4]


def test_lead_denominator_includes_misses_and_zero():
    result = lead_distribution(np.array([1,1,2,3,4]), np.array([1,2,3]), np.array([0,15,45]))
    assert result.n.tolist() == [1,1,0,1,1]
    assert np.isclose(result.share_all.sum(), 1)
    assert np.isclose(result.loc[result.lead_min.isin(['15','30','45']), 'share_all'].sum(), .5)


def test_duplicate_hits_are_rejected():
    with pytest.raises(ValueError):
        lead_distribution(np.array([1,2]), np.array([1,1]), np.array([15,0]))


def test_regression_buckets_compare_same_events():
    df = regression_buckets(np.array([0.,60.,1500.]), {'KM': np.array([15.,60.,100.]), 'selected': np.array([0.,45.,500.])})
    for _, rows in df.groupby('model'):
        assert rows.n.sum() == 3
        assert np.isclose(rows.share_absolute_error.sum(), 1)
    tail = df[(df.model=='selected') & (df.bucket=='>1440m')].iloc[0]
    assert tail.bias == -1000
    assert tail.P90_AE == 1000


def test_resources_do_not_claim_unmeasured_peak():
    assert 'не измерено' in resource_report({'seconds': 361.39, 'rss_at_finish_mb': 1631.16})
    with ResourceMonitor(.01) as monitor:
        assert monitor.peak > 0
    assert monitor.metadata()['rss_sampled_peak_mb'] > 0


def test_load_segments_with_parquet(tmp_path, monkeypatch):
    pl = pytest.importorskip('polars')
    pytest.importorskip('pyarrow')
    import sys
    import types
    from src.task35_review import load_segments
    tz = 'Asia/Shanghai'
    test = pd.Timestamp('2014-11-01', tz=tz)
    t0 = pd.Timestamp('2014-09-01', tz=tz)
    cfg = {'timezone': tz, 'splits': {'val_start':'2014-10-01','test_start':'2014-11-01','end':'2014-12-01'}}
    monkeypatch.setitem(sys.modules, 'src.prepare_data', types.SimpleNamespace(load_config=lambda p: cfg))
    # Tower 1 is the most active in train; tower 2 becomes more active in test.
    tower_rows = [(1,t0,10.), (2,t0,1.), (1,test-pd.Timedelta(minutes=15),2.),
                  (2,test-pd.Timedelta(minutes=15),0.), (1,test,2.), (2,test,4.),
                  (1,test+pd.Timedelta(minutes=45),0.), (2,test+pd.Timedelta(minutes=45),4.)]
    pl.from_pandas(pd.DataFrame(tower_rows, columns=['tower_id','bin_start','mean_concurrent_sessions']).assign(observation_status='observed_nominal')).write_parquet(tmp_path/'tower_load.parquet')
    preds = [(1,test,test,15,2.),(2,test,test,15,3.),(1,test,test+pd.Timedelta(minutes=45),60,1.),(2,test,test+pd.Timedelta(minutes=45),60,3.)]
    pl.from_pandas(pd.DataFrame(preds, columns=['tower_id','as_of_ts','target_bin_start','horizon_min','predicted_load']).assign(seasonal_expected=0.)).write_parquet(tmp_path/'load_predictions.parquet')
    result=load_segments(tmp_path/'cfg.yaml',tmp_path,tmp_path)
    top=result.query("horizon_min == 15 and segment == 'top10pct' and model == 'selected'").iloc[0]
    assert top.n == 1 and top.MAE == 0
    nonzero=result.query("horizon_min == 60 and segment == 'nonzero' and model == 'last'").iloc[0]
    assert nonzero.n == 1 and nonzero.MAE == 4

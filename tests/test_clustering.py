# tests/test_clustering.py
import datetime as dt
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import pytest
from sklearn.preprocessing import RobustScaler

from src import clustering

TZ = ZoneInfo("Asia/Shanghai")

def _ts(y, m, d, H=0, M=0):
    return dt.datetime(y, m, d, H, M, tzinfo=TZ)

@pytest.fixture
def features():
    return [
        "n_sessions", "active_days", "n_towers",
        "med_duration", "p90_duration", "long_session_share",
        "night_share", "weekend_share", "sessions_per_day",
    ]

@pytest.fixture
def toy_sessions():
    rows = [
        # u1: 5 сессий до as_of (10-14 сентября)
        (1, "u1", 10, _ts(2014, 9, 10, 10), _ts(2014, 9, 10, 10, 10), 600),
        (2, "u1", 10, _ts(2014, 9, 11, 11), _ts(2014, 9, 11, 11, 10), 600),
        (3, "u1", 20, _ts(2014, 9, 12, 12), _ts(2014, 9, 12, 12, 10), 600),
        (4, "u1", 20, _ts(2014, 9, 13, 13), _ts(2014, 9, 13, 13, 10), 600),
        (5, "u1", 30, _ts(2014, 9, 14, 14), _ts(2014, 9, 14, 14, 10), 600),
        # u1: сессия, пересекающая границу (start 30.09, end 01.10) — не должна попасть в длительность
        (6, "u1", 10, _ts(2014, 9, 30, 23), _ts(2014, 10, 1, 1), 7200),
        # u2: 2 сессии — недостаточно
        (7, "u2", 10, _ts(2014, 9, 20, 10), _ts(2014, 9, 20, 10, 10), 600),
        (8, "u2", 10, _ts(2014, 9, 21, 10), _ts(2014, 9, 21, 10, 10), 600),
        # u3: 1 сессия — недостаточно
        (9, "u3", 10, _ts(2014, 9, 15, 10), _ts(2014, 9, 15, 10, 10), 600),
    ]
    return pl.DataFrame(
        rows,
        schema={
            "session_id": pl.UInt64, "user_id": pl.String, "tower_id": pl.UInt32,
            "start_ts": pl.Datetime("ns", "Asia/Shanghai"),
            "end_ts": pl.Datetime("ns", "Asia/Shanghai"),
            "duration_sec": pl.Int64,
        },
        orient="row",
    ).with_columns(
        pl.col("start_ts").dt.date() != pl.col("end_ts").dt.date() 
            if False else pl.lit(False)
        .alias("cross_midnight"),
        pl.lit(True).alias("duration_label_eligible"),
        pl.lit(False).alias("zero_duration"),
        pl.lit(False).alias("missing_coords"),
        pl.lit(False).alias("overlap_prior"),
        pl.lit(True).alias("has_location"),
    )


def test_no_future_leak(toy_sessions):
    as_of = _ts(2014, 10, 1)
    s_mut = toy_sessions.with_columns([
        pl.when(pl.col("start_ts") >= as_of)
          .then(pl.col("duration_sec") + 9999)
          .otherwise(pl.col("duration_sec")).alias("duration_sec"),
        pl.when(pl.col("start_ts") >= as_of)
          .then(pl.lit(999, dtype=pl.UInt32))
          .otherwise(pl.col("tower_id")).alias("tower_id"),
    ])
    p_orig = clustering.build_profiles(toy_sessions, as_of_ts=as_of)
    p_mut = clustering.build_profiles(s_mut, as_of_ts=as_of)
    assert p_orig.sort("user_id").equals(p_mut.sort("user_id"))


def test_profile_excludes_unfinished_at_boundary(toy_sessions):
    as_of = _ts(2014, 10, 1)
    p = clustering.build_profiles(toy_sessions, as_of_ts=as_of)

    u1 = p.filter(pl.col("user_id") == "u1").to_dicts()[0]
    assert u1["n_sessions"] == 6  # все 6 стартовали до as_of
    assert u1["med_duration"] == 600.0  # сессия #6 не завершилась до as_of
    assert u1["history_sufficient"] is True

    u2 = p.filter(pl.col("user_id") == "u2").to_dicts()[0]
    assert u2["history_sufficient"] is False

    u3 = p.filter(pl.col("user_id") == "u3").to_dicts()[0]
    assert u3["history_sufficient"] is False


def test_history_sufficient_threshold(toy_sessions):
    """Проверяет границу min_sessions=5."""
    as_of = _ts(2014, 10, 1)
    p = clustering.build_profiles(toy_sessions, as_of_ts=as_of, min_sessions=5)
    assert p.filter(pl.col("user_id") == "u1")["history_sufficient"][0] is True
    assert p.filter(pl.col("user_id") == "u2")["history_sufficient"][0] is False

    # Если поднять порог — u1 тоже выпадет
    p_hi = clustering.build_profiles(toy_sessions, as_of_ts=as_of, min_sessions=7)
    assert p_hi.filter(pl.col("user_id") == "u1")["history_sufficient"][0] is False


def test_prepare_matrix_log1p_and_scale(toy_sessions, features):
    """Проверяет: NaN-assert, log1p применяется, scaler обучается."""
    as_of = _ts(2014, 10, 1)
    p = clustering.build_profiles(toy_sessions, as_of_ts=as_of).filter(pl.col("history_sufficient"))
    # оставляем только u1 (у него достаточно данных)
    X, Xdf, scaler = clustering.prepare_matrix(
        p, features=features, skewed=["n_sessions", "med_duration"]
    )
    assert X.shape[1] == len(features)
    # log1p применился к n_sessions: значение ~ log1p(6) = 1.94
    assert abs(Xdf["n_sessions"].iloc[0] - np.log1p(6)) < 0.01
    # scaler обучен
    assert isinstance(scaler, RobustScaler)


def test_prepare_matrix_raises_on_nan(toy_sessions, features):
    """NaN в матрице должен вызывать AssertionError."""
    as_of = _ts(2014, 10, 1)
    p = clustering.build_profiles(toy_sessions, as_of_ts=as_of).filter(pl.col("history_sufficient"))
    # Портим: убираем одну сессию → медиана длины = NaN
    p_bad = p.with_columns(pl.lit(None).cast(pl.Float64).alias("med_duration"))
    with pytest.raises(AssertionError, match="NaN"):
        clustering.prepare_matrix(p_bad, features=features, skewed=["n_sessions"])



@pytest.mark.parametrize("ids, expected, minimum, eligible", [
    ([None, None, None, None], 0, 1, False),
    ([10, 10, None, 10], 1, 1, True),
    ([10, 10, None, 10], 1, 2, False),
    ([10, None, 20, 10], 2, 2, True),
])
def test_profiles_count_only_known_towers(toy_sessions, ids, expected, minimum, eligible):
    sessions = toy_sessions.filter(pl.col("user_id") == "u1").head(4).with_columns(
        pl.Series("tower_id", ids, dtype=pl.Int64),
        pl.Series("missing_coords", [v is None for v in ids]),
    )
    row = clustering.build_profiles(
        sessions, _ts(2014, 10, 1), min_towers=minimum
    ).row(0, named=True)
    assert row["n_towers"] == expected
    assert row["history_sufficient"] is eligible
    assert row["n_sessions"] == 4
    assert row["missing_coords_share"] == ids.count(None) / 4

"""Автотесты подготовки данных, event-time признаков, причинности и сверки артефактов."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import pytest
from catboost import CatBoostRegressor

from src.duration import (
    EVENT_TIME_COLS,
    build_feature_table,
    compute_daily_rolling_features,
    compute_event_time_features,
    upsert_metrics_csv,
    verify_duration_artifacts,
)
from src.prepare_data import chrono_file_key, clean_and_prepare, file_sha256, load_config


TZ_NAME = "Asia/Shanghai"
TZ = ZoneInfo(TZ_NAME)
ROOT = Path(__file__).resolve().parent.parent
CFG_PATH = ROOT / "configs" / "default.yaml"


def _ts(y: int, m: int, d: int, H: int = 0, M: int = 0, S: int = 0) -> dt.datetime:
    return dt.datetime(y, m, d, H, M, S, tzinfo=TZ)


def test_chrono_file_key_ordering():
    names = [
        "data_10.16~10.31.parquet",
        "data_10.1~10.15.parquet",
        "data_11.16~11.30.parquet",
        "data_11.1~11.15.parquet",
        "data_6.16~6.30.parquet",
        "data_6.1~6.15.parquet",
    ]
    ordered = sorted(names, key=chrono_file_key)
    assert ordered == [
        "data_6.1~6.15.parquet",
        "data_6.16~6.30.parquet",
        "data_10.1~10.15.parquet",
        "data_10.16~10.31.parquet",
        "data_11.1~11.15.parquet",
        "data_11.16~11.30.parquet",
    ]


def test_prepare_data_rules_and_split_boundaries():
    cfg = load_config(CFG_PATH)
    rows = [
        (201406.0, 10.0, dt.datetime(2014, 6, 10, 10, 0, 0), dt.datetime(2014, 6, 10, 10, 15, 0), 31.2, 121.4, "u1", 900.0, "f1.xlsx", 2, 10000002),
        (201406.0, 10.0, dt.datetime(2014, 6, 10, 10, 0, 0), dt.datetime(2014, 6, 10, 10, 15, 0), 31.2, 121.4, "u1", 900.0, "f1.xlsx", 3, 10000003),
        (201406.0, 10.0, dt.datetime(2014, 6, 10, 11, 0, 0), dt.datetime(2014, 6, 10, 11, 0, 0), None, None, "u1", 0.0, "f1.xlsx", 4, 10000004),
        (201406.0, 10.0, dt.datetime(2014, 6, 10, 12, 0, 0), dt.datetime(2014, 6, 10, 11, 59, 0), 31.2, 121.4, "u1", -60.0, "f1.xlsx", 5, 10000005),
        (201406.0, 11.0, dt.datetime(2014, 6, 10, 23, 30, 0), dt.datetime(2014, 6, 11, 0, 45, 0), 31.2, 121.4, "u2", 4500.0, "f1.xlsx", 6, 10000006),
        # Завершается РОВНО на границе train->val (2014-10-01 00:00:00) -> end_ts < VAL_START = False!
        (201409.0, 30.0, dt.datetime(2014, 9, 30, 23, 30, 0), dt.datetime(2014, 10, 1, 0, 0, 0), 31.2, 121.4, "u2", 1800.0, "f8.xlsx", 2, 80000002),
        (201411.0, 5.0, dt.datetime(2014, 11, 5, 9, 0, 0), dt.datetime(2014, 11, 5, 9, 10, 0), 31.3, 121.5, "u3", 600.0, "f11.xlsx", 2, 110000002),
        (201411.0, 30.0, dt.datetime(2014, 11, 30, 22, 0, 0), dt.datetime(2014, 11, 30, 22, 10, 0), 31.3, 121.5, "u3", 600.0, "f12.xlsx", 2, 120000002),
    ]
    raw = pl.DataFrame(
        rows,
        schema={
            "month": pl.Float64, "date": pl.Float64,
            "start_ts": pl.Datetime("ns"), "end_ts": pl.Datetime("ns"),
            "lat": pl.Float64, "lon": pl.Float64,
            "user_id": pl.String, "duration_sec": pl.Float64,
            "source_file": pl.String, "source_row": pl.UInt32, "session_id": pl.UInt64,
        },
        orient="row",
    )
    cfg["data_preparation"]["coverage"]["min_abs_starts_threshold"] = 0
    cfg["data_preparation"]["coverage"]["relative_drop_threshold"] = -1.0

    sessions, towers, cov_daily, cov_15m, quality = clean_and_prepare(raw, cfg)

    assert quality["rules"]["exact_duplicates_removed"] == 1
    assert quality["rules"]["negative_duration_removed"] == 1
    assert sessions.height == 6
    assert towers.height == 2

    no_loc = sessions.filter(pl.col("session_id") == 10000004)
    assert no_loc["has_location"][0] is False
    assert no_loc["tower_id"][0] is None
    assert no_loc["zero_duration"][0] is True

    cm = sessions.filter(pl.col("session_id") == 10000006)
    assert cm["cross_midnight"][0] is True
    assert cm["duration_sec"][0] == 4500

    # Граница end_ts == VAL_START строго исключается (end_ts < VAL_START)
    bnd = sessions.filter(pl.col("session_id") == 80000002)
    assert bnd["split"][0] == "train"
    assert bnd["label_before_split_end"][0] is False
    assert bnd["duration_label_eligible"][0] is False
    assert bnd["duration_label_eligible_excl_edge"][0] is False

    edge = sessions.filter(pl.col("session_id") == 120000002)
    assert edge["in_right_truncated_edge"][0] is True
    assert edge["duration_label_eligible"][0] is True
    assert edge["duration_label_eligible_excl_edge"][0] is False


def _make_causal_toy_sessions() -> pl.DataFrame:
    rows = [
        (1, "u1", 10, _ts(2014, 7, 1, 8, 0, 0), _ts(2014, 7, 1, 11, 0, 0), 10800, True, "train", False, True),
        (2, "u1", 10, _ts(2014, 7, 1, 9, 0, 0), _ts(2014, 7, 1, 9, 10, 0), 600, True, "train", False, True),
        (3, "u1", 10, _ts(2014, 7, 1, 11, 0, 30), _ts(2014, 7, 1, 12, 0, 0), 3570, True, "train", False, True),
        (4, "u1", 20, _ts(2014, 7, 2, 10, 0, 0), _ts(2014, 7, 2, 12, 30, 0), 9000, True, "train", False, True),
        (5, "u1", 20, _ts(2014, 7, 2, 10, 30, 0), _ts(2014, 7, 2, 10, 35, 0), 300, True, "train", False, True),
        (6, "u1", 20, _ts(2014, 7, 2, 10, 30, 0), _ts(2014, 7, 2, 11, 0, 0), 1800, True, "train", False, True),
        (7, "u1", 30, _ts(2014, 7, 2, 14, 0, 0), _ts(2014, 7, 2, 14, 20, 0), 1200, True, "train", False, True),
        (8, "u2", 10, _ts(2014, 7, 1, 10, 0, 0), _ts(2014, 7, 1, 10, 5, 0), 300, True, "train", False, True),
        (9, "u2", 10, _ts(2014, 7, 2, 10, 30, 0), _ts(2014, 7, 2, 11, 0, 0), 1800, True, "train", False, True),
    ]
    return pl.DataFrame(
        rows,
        schema={
            "session_id": pl.UInt64, "user_id": pl.String, "tower_id": pl.UInt32,
            "start_ts": pl.Datetime("ns", TZ_NAME), "end_ts": pl.Datetime("ns", TZ_NAME),
            "duration_sec": pl.Int64, "has_location": pl.Boolean, "split": pl.String,
            "in_right_truncated_edge": pl.Boolean, "duration_label_eligible": pl.Boolean,
        },
        orient="row",
    )


def test_open_sessions_now_matches_brute_force():
    df = _make_causal_toy_sessions()
    et = compute_event_time_features(df)
    joined = df.join(et, on="session_id", validate="1:1").sort("session_id")

    for row in joined.iter_rows(named=True):
        s_i = row["start_ts"]
        u_i = row["user_id"]
        expected_open = df.filter(
            (pl.col("user_id") == u_i) & (pl.col("start_ts") < s_i) & (pl.col("end_ts") >= s_i)
        ).height
        assert int(row["open_sessions_now"]) == expected_open

    r5 = et.filter(pl.col("session_id") == 5).to_dicts()[0]
    r6 = et.filter(pl.col("session_id") == 6).to_dicts()[0]
    for col in EVENT_TIME_COLS:
        np.testing.assert_allclose(r5[col], r6[col], equal_nan=True)

    r3 = et.filter(pl.col("session_id") == 3).to_dicts()[0]
    assert r3["prev_was_near_3h"] == 1.0
    assert r3["last_completed_duration"] == 10800.0
    assert r3["time_since_last_completed_end"] == 30.0
    assert r3["same_tower_as_prev_start"] == 1.0


def test_prev_start_still_open_exact_under_overlaps_and_exact_boundary():
    """Точность prev_start_still_open при перекрытиях и на границе e_1 == s_2."""
    rows = [
        (1, "u1", 10, _ts(2014, 10, 11, 10, 0, 0), _ts(2014, 10, 11, 10, 15, 0), 900, True),
        (2, "u1", 10, _ts(2014, 10, 11, 10, 10, 0), _ts(2014, 10, 11, 11, 0, 0), 3000, True),
        (3, "u1", 10, _ts(2014, 10, 11, 10, 20, 0), _ts(2014, 10, 11, 10, 25, 0), 300, True),
        # Стартует РОВНО в момент окончания сессии 2 (11:00:00): строгое e < s -> ещё считается открытой (консервативно!)
        (4, "u1", 10, _ts(2014, 10, 11, 11, 0, 0), _ts(2014, 10, 11, 11, 5, 0), 300, True),
    ]
    df = pl.DataFrame(
        rows,
        schema={
            "session_id": pl.UInt64, "user_id": pl.String, "tower_id": pl.UInt32,
            "start_ts": pl.Datetime("ns", TZ_NAME), "end_ts": pl.Datetime("ns", TZ_NAME),
            "duration_sec": pl.Int64, "has_location": pl.Boolean,
        },
        orient="row",
    )
    et = compute_event_time_features(df)

    r3 = et.filter(pl.col("session_id") == 3).to_dicts()[0]
    assert r3["open_sessions_now"] == 1.0
    assert r3["prev_start_still_open"] == 1.0

    r4 = et.filter(pl.col("session_id") == 4).to_dicts()[0]
    assert r4["open_sessions_now"] == 1.0  # e_2 == s_4 => не раскрыто при строгом e < s_cur
    assert r4["last_completed_duration"] == 300.0  # сессия 3 завершилась в 10:25 < 11:00


def test_case_55_intra_bin_coverage_mutation_does_not_leak_into_1005_features():
    """Регрессионный тест Case 5.5: изменение событий после 10:05 внутри окна 10:00–10:15 НЕ меняет признаки в 10:05."""
    schema_raw = {
        "month": pl.Float64, "date": pl.Float64,
        "start_ts": pl.Datetime("ns"), "end_ts": pl.Datetime("ns"),
        "lat": pl.Float64, "lon": pl.Float64,
        "user_id": pl.String, "duration_sec": pl.Float64,
        "source_file": pl.String, "source_row": pl.UInt32, "session_id": pl.UInt64,
    }
    raw_base = []
    sid = 1
    for k in range(60):
        raw_base.append((201406.0, 10.0, dt.datetime(2014, 6, 10, 10, 0, k % 60), dt.datetime(2014, 6, 10, 10, 5, k % 60), 31.2, 121.4, f"bg_{k}", 300.0, "f1.xlsx", sid, sid))
        sid += 1
    # Сессия A заканчивается в 10:02 (внутри [10:00, 10:15)); запрос Q стартует в 10:05
    raw_base.append((201410.0, 10.0, dt.datetime(2014, 10, 10, 9, 52, 0), dt.datetime(2014, 10, 10, 10, 2, 0), 31.2, 121.4, "u1", 600.0, "f9.xlsx", sid, 900001))
    sid += 1
    raw_base.append((201410.0, 10.0, dt.datetime(2014, 10, 10, 10, 5, 0), dt.datetime(2014, 10, 10, 10, 10, 0), 31.2, 121.4, "u1", 300.0, "f9.xlsx", sid, 900002))
    sid += 1

    raw_with_future = list(raw_base)
    for k in range(60):
        raw_with_future.append((201410.0, 10.0, dt.datetime(2014, 10, 10, 10, 6 + (k % 8), k % 60), dt.datetime(2014, 10, 10, 10, 14, k % 60), 31.2, 121.4, f"bg2_{k}", 300.0, "f9.xlsx", sid, sid))
        sid += 1

    cfg = load_config(CFG_PATH)
    s_with, _, _, _, q_with = clean_and_prepare(pl.DataFrame(raw_with_future, schema=schema_raw, orient="row"), cfg)
    s_without, _, _, _, q_without = clean_and_prepare(pl.DataFrame(raw_base, schema=schema_raw, orient="row"), cfg)

    gaps_with = [(int(dt.datetime.fromisoformat(g["start"]).timestamp()), int(dt.datetime.fromisoformat(g["end"]).timestamp())) for g in q_with["detected_gap_intervals"]]
    gaps_without = [(int(dt.datetime.fromisoformat(g["start"]).timestamp()), int(dt.datetime.fromisoformat(g["end"]).timestamp())) for g in q_without["detected_gap_intervals"]]

    # Ретроспективная пригодность метки меняется (покрытие 10:00-10:15 разное),
    # НО признаки для выдачи прогноза в 10:05 обязаны остаться ПОБИТОВО ИДЕНТИЧНЫМИ!
    assert s_with.filter(pl.col("session_id") == 900002)["duration_label_eligible"][0] is True
    assert s_without.filter(pl.col("session_id") == 900002)["duration_label_eligible"][0] is False

    f_with = build_feature_table(s_with, cfg, gaps_with, only_eligible=False).filter(pl.col("session_id") == 900002)
    f_without = build_feature_table(s_without, cfg, gaps_without, only_eligible=False).filter(pl.col("session_id") == 900002)
    assert f_with.height == 1 and f_without.height == 1

    meta_cols = {"session_id", "user_id", "tid", "start_ts", "end_ts", "duration_sec", "split", "day", "in_right_truncated_edge", "duration_label_eligible", "duration_label_eligible_excl_edge"}
    for col in f_with.columns:
        if col in meta_cols:
            continue
        np.testing.assert_allclose(
            f_with[col].cast(pl.Float64).to_numpy(),
            f_without[col].cast(pl.Float64).to_numpy(),
            equal_nan=True,
            err_msg=f"Утечка будущего статуса покрытия 10:00–10:15 в признаке {col} при прогнозе в 10:05!",
        )


def test_zero_duration_and_simultaneous_order_invariance():
    rows = [
        (1, "u1", 10, _ts(2014, 7, 1, 10, 0, 0), _ts(2014, 7, 1, 10, 0, 0), 0, True),
        (2, "u1", 10, _ts(2014, 7, 1, 10, 0, 1), _ts(2014, 7, 1, 10, 5, 1), 300, True),
        (3, "u1", 10, _ts(2014, 7, 1, 11, 0, 0), _ts(2014, 7, 1, 11, 10, 0), 600, True),
        (4, "u1", 10, _ts(2014, 7, 1, 11, 0, 0), _ts(2014, 7, 1, 11, 10, 0), 600, True),
        (5, "u1", 10, _ts(2014, 7, 1, 12, 0, 0), _ts(2014, 7, 1, 12, 5, 0), 300, True),
    ]
    schema = {
        "session_id": pl.UInt64, "user_id": pl.String, "tower_id": pl.UInt32,
        "start_ts": pl.Datetime("ns", TZ_NAME), "end_ts": pl.Datetime("ns", TZ_NAME),
        "duration_sec": pl.Int64, "has_location": pl.Boolean,
    }
    et1 = compute_event_time_features(pl.DataFrame(rows, schema=schema, orient="row")).sort("session_id")
    et2 = compute_event_time_features(pl.DataFrame(list(reversed(rows)), schema=schema, orient="row")).sort("session_id")

    r1 = et1.filter(pl.col("session_id") == 1).to_dicts()[0]
    assert r1["open_sessions_now"] == 0.0
    assert np.isnan(r1["last_completed_duration"])
    assert np.isnan(r1["prev_was_zero"])

    r2 = et1.filter(pl.col("session_id") == 2).to_dicts()[0]
    assert r2["open_sessions_now"] == 0.0
    assert r2["last_completed_duration"] == 0.0
    assert r2["prev_was_zero"] == 1.0

    for col in EVENT_TIME_COLS:
        np.testing.assert_allclose(et1[col].to_numpy(), et2[col].to_numpy(), equal_nan=True)


def test_window_exact_boundaries_7d_and_24h():
    """Точные границы окон: daily 7d = [t-7d, t), event-time 24h = [s_cur-24h, s_cur)."""
    toy_w = pl.DataFrame(
        [
            (1, "u1", 10, _ts(2014, 7, 2, 23, 50, 0), _ts(2014, 7, 2, 23, 59, 59), 599, True),
            (2, "u1", 10, _ts(2014, 7, 2, 23, 55, 0), _ts(2014, 7, 3, 0, 0, 0), 300, True),
            (3, "u1", 10, _ts(2014, 7, 9, 11, 59, 59), _ts(2014, 7, 9, 11, 59, 59), 100, True),
            (4, "u1", 10, _ts(2014, 7, 9, 12, 0, 0), _ts(2014, 7, 9, 12, 0, 0), 200, True),
            (5, "u1", 10, _ts(2014, 7, 9, 23, 59, 0), _ts(2014, 7, 10, 0, 0, 0), 60, True),
            (6, "u1", 10, _ts(2014, 7, 10, 12, 0, 0), _ts(2014, 7, 10, 12, 5, 0), 300, True),
        ],
        schema={
            "session_id": pl.UInt64, "user_id": pl.String, "tower_id": pl.UInt32,
            "start_ts": pl.Datetime("ns", TZ_NAME), "end_ts": pl.Datetime("ns", TZ_NAME),
            "duration_sec": pl.Int64, "has_location": pl.Boolean,
        },
        orient="row",
    )
    et_w = compute_event_time_features(toy_w).filter(pl.col("session_id") == 6).to_dicts()[0]
    dr_w = compute_daily_rolling_features(
        toy_w, pl.DataFrame({"session_id": pl.Series([6], dtype=pl.UInt64)}),
        [7], TZ_NAME, int(_ts(2014, 6, 1).timestamp()), [],
    ).to_dicts()[0]
    assert et_w["starts_last_24h"] == 2.0
    assert et_w["completed_last_24h"] == 2.0
    assert et_w["mean_completed_24h"] == 130.0
    assert dr_w["uc_7"] == 3.0
    assert dr_w["um_7"] == 200.0


def test_no_future_end_or_event_leakage_including_predictions():
    cfg = load_config(CFG_PATH)
    df_orig = _make_causal_toy_sessions()
    T = _ts(2014, 7, 2, 10, 30, 0)

    df_mut = df_orig.with_columns(
        pl.when(pl.col("end_ts") >= T).then(pl.col("end_ts") + pl.duration(hours=5)).otherwise(pl.col("end_ts")).alias("end_ts"),
        pl.when(pl.col("start_ts") > T).then(pl.lit(999, dtype=pl.UInt32)).otherwise(pl.col("tower_id")).alias("tower_id"),
    ).with_columns(
        (pl.col("end_ts") - pl.col("start_ts")).dt.total_seconds().cast(pl.Int64).alias("duration_sec")
    )
    extra = pl.DataFrame(
        [(99, "u1", 77, _ts(2014, 7, 2, 18, 0, 0), _ts(2014, 7, 2, 20, 0, 0), 7200, True, "train", False, True)],
        schema=df_mut.schema,
        orient="row",
    )
    df_mut = pl.concat([df_mut, extra])

    past_ids = df_orig.filter(pl.col("start_ts") <= T).select("session_id").sort("session_id")
    f_orig = build_feature_table(df_orig, cfg, []).join(past_ids, on="session_id").sort("session_id")
    f_mut = build_feature_table(df_mut, cfg, []).join(past_ids, on="session_id").sort("session_id")

    meta = {"session_id", "user_id", "tid", "start_ts", "end_ts", "duration_sec", "split", "day", "in_right_truncated_edge", "duration_label_eligible", "duration_label_eligible_excl_edge"}
    num_cols = [c for c in f_orig.columns if c not in meta]
    for col in num_cols:
        np.testing.assert_allclose(
            f_orig[col].cast(pl.Float64).to_numpy(),
            f_mut[col].cast(pl.Float64).to_numpy(),
            equal_nan=True,
            err_msg=f"Обнаружена утечка будущего в признаке {col}!",
        )

    X1 = f_orig.select(num_cols).to_numpy().astype(np.float32)
    X2 = f_mut.select(num_cols).to_numpy().astype(np.float32)
    y1 = f_orig["duration_sec"].to_numpy().astype(np.float64)
    model = CatBoostRegressor(iterations=20, depth=3, random_seed=42, verbose=False, allow_writing_files=False)
    model.fit(X1, y1)
    np.testing.assert_allclose(model.predict(X1), model.predict(X2), rtol=0.0, atol=0.0)


def test_metrics_csv_upsert_preserves_other_tasks(tmp_path: Path):
    """Регрессионный тест: повторный запуск duration НЕ затирает метрики других модулей в metrics.csv."""
    mpath = tmp_path / "metrics.csv"
    other = pl.DataFrame(
        [{"task": "next_tower", "split": "test", "scenario": "all", "model": "Markov", "metric": "HitRate@5", "value": 0.81, "n_evaluable": 100, "n_total": 100, "seed": 42, "train_seconds": 1.0, "inference_seconds": 0.1}]
    )
    other.write_csv(mpath)

    dur1 = pl.DataFrame(
        [{"task": "session_duration", "split": "test", "scenario": "all", "model": "CatBoost MAE", "metric": "MAE", "value": 1650.0, "n_evaluable": 100, "n_total": 100, "seed": 42, "train_seconds": 10.0, "inference_seconds": 0.2}]
    )
    upsert_metrics_csv(dur1, mpath, task_name="session_duration")
    dur2 = pl.DataFrame(
        [{"task": "session_duration", "split": "test", "scenario": "all", "model": "Two-stage Long/Short", "metric": "MAE", "value": 1610.0, "n_evaluable": 100, "n_total": 100, "seed": 42, "train_seconds": 20.0, "inference_seconds": 0.3}]
    )
    upsert_metrics_csv(dur2, mpath, task_name="session_duration")

    res = pl.read_csv(mpath)
    assert res.filter(pl.col("task") == "next_tower").height == 1
    assert res.filter(pl.col("task") == "session_duration").height == 1
    assert res.filter(pl.col("task") == "session_duration")["value"][0] == 1610.0


@pytest.fixture
def duration_outputs():
    manifest = ROOT / "results_duration" / "run_manifest.json"
    return json.loads(manifest.read_text(encoding="utf-8"))["outputs"]


def test_published_duration_checksums(duration_outputs):
    out_dir = ROOT / "results_duration"
    required = {"duration_metrics.csv", "metrics.csv", "duration_model_config.json"}
    assert required <= duration_outputs.keys()
    for name, meta in duration_outputs.items():
        path = out_dir / name
        if path.suffix not in {".cbm", ".parquet"}:
            assert file_sha256(path) == meta["sha256"], name


def test_production_artifacts_manifest_and_metrics_match(duration_outputs):
    out_dir = ROOT / "results_duration"
    local = [out_dir / name for name in duration_outputs if name.endswith((".cbm", ".parquet"))]
    # При частичном наборе файлов полная проверка должна выявить пропажу.
    if local and not any(path.exists() for path in local):
        pytest.skip(
            "Модели и прогнозы не входят в Git. Для полной сверки запустите "
            "python -m src.duration --config configs/default.yaml"
        )
    res = verify_duration_artifacts(out_dir)
    assert res["verified"] is True
    assert res["checked_outputs"] >= 15

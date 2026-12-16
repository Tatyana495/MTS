"""Автотесты модуля обнаружения аномальных перемещений (часть 4б)."""

from __future__ import annotations

import os
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest
import yaml

from src import anomalies as a


# =========================================================
# 1. ТЕСТЫ ДЛЯ ФОРМИРОВАНИЯ ПЕРЕХОДОВ
# =========================================================
def test_build_transitions_basic():
    """Проверка, что переходы строятся как пары последовательных сессий (A -> B)."""
    now = datetime(2014, 10, 1, 10, 0)
    data = {
        "user_id": ["u1", "u1", "u1"],
        "session_id": ["s1", "s2", "s3"],
        "start_ts": [now, now + timedelta(hours=1), now + timedelta(hours=3)],
        "end_ts": [
            now + timedelta(minutes=10),
            now + timedelta(hours=1, minutes=10),
            now + timedelta(hours=3, minutes=10),
        ],
        "tower_id": ["t1", "t2", "t3"],
        "lat": [30.8, 31.2, 31.6],
        "lon": [121.0, 121.4, 121.8],
        "split": ["train", "train", "train"],
        "touches_suspected_gap": [False, False, False],
        "in_right_truncated_edge": [False, False, False],
    }
    df = pl.DataFrame(data)
    transitions = a.build_transitions(df, max_gap_hours=48)

    assert transitions.height == 2
    row0 = transitions.row(0, named=True)
    assert row0["session_id"] == "s2"
    assert row0["prev_session_id"] == "s1"
    assert row0["tower_id"] == "t2"
    assert row0["prev_tower_id"] == "t1"
    assert row0["dist_km"] > 50


def test_build_transitions_filters():
    """Проверка фильтрации невалидных переходов (gap, split, отсутствие вышек)."""
    now = datetime(2014, 10, 1, 10, 0)
    data = {
        "user_id": ["u1", "u1", "u1", "u1"],
        "session_id": ["s1", "s2", "s3", "s4"],
        "start_ts": [now, now + timedelta(hours=1), now + timedelta(hours=2), now + timedelta(hours=50)],
        "end_ts": [
            now + timedelta(minutes=10),
            now + timedelta(hours=1, minutes=10),
            now + timedelta(hours=2, minutes=10),
            now + timedelta(hours=50, minutes=10),
        ],
        "tower_id": ["t1", None, "t3", "t4"],
        "lat": [31.0, 31.1, 31.2, 31.3],
        "lon": [121.0, 121.1, 121.2, 121.3],
        "split": ["train", "train", "validation", "train"],
        "touches_suspected_gap": [False, False, False, False],
        "in_right_truncated_edge": [False, False, False, False],
    }
    df = pl.DataFrame(data)
    transitions = a.build_transitions(df, max_gap_hours=48)
    assert transitions.height == 0


def test_build_transitions_no_gap_bridging_and_simultaneous_timestamps():
    """Проверка: нет склейки через сбой журнала и одинаковые timestamps не дают валидный gap > 0."""
    now = datetime(2014, 10, 11, 20, 0)
    data = {
        "user_id": ["u1", "u1", "u1", "u2", "u2"],
        "session_id": ["s1", "s2_gap", "s3_after", "s4_tie1", "s5_tie2"],
        "start_ts": [
            now,
            now + timedelta(hours=4),
            now + timedelta(hours=10),
            now,
            now,
        ],
        "end_ts": [
            now + timedelta(minutes=15),
            now + timedelta(hours=4, minutes=15),
            now + timedelta(hours=10, minutes=15),
            now + timedelta(minutes=10),
            now + timedelta(minutes=20),
        ],
        "tower_id": ["t1", "t2", "t3", "t1", "t2"],
        "lat": [31.1, 31.2, 31.3, 31.1, 31.2],
        "lon": [121.1, 121.2, 121.3, 121.1, 121.2],
        "split": ["validation"] * 5,
        "touches_suspected_gap": [False, True, False, False, False],
        "in_right_truncated_edge": [False] * 5,
    }
    t = a.build_transitions(pl.DataFrame(data), max_gap_hours=48)
    # s1->s2_gap и s2_gap->s3_after отброшены из-за сбоя; s4_tie1->s5_tie2 отброшен (start <= prev_end)
    assert t.height == 0


def test_build_transitions_empty_dataframe():
    """Пустая таблица сессий обрабатывается корректно без исключений."""
    empty = pl.DataFrame(
        schema={
            "user_id": pl.String,
            "session_id": pl.String,
            "start_ts": pl.Datetime("ns"),
            "end_ts": pl.Datetime("ns"),
            "tower_id": pl.String,
            "lat": pl.Float64,
            "lon": pl.Float64,
            "split": pl.String,
            "touches_suspected_gap": pl.Boolean,
            "in_right_truncated_edge": pl.Boolean,
        }
    )
    t = a.build_transitions(empty, max_gap_hours=48)
    assert t.height == 0
    tf = a.add_transition_features(t)
    assert tf.height == 0
    syn, y, cls = a.inject_synthetic_anomalies(tf, seed=42, history=tf)
    assert syn.height == 0 and len(y) == 0 and len(cls) == 0


# =========================================================
# 2. ТЕСТЫ ДЛЯ ПРИЗНАКОВ (ПРИЧИННОСТЬ И КОРРЕКТНОСТЬ)
# =========================================================
def test_add_transition_features_causality():
    """Проверка, что transition_rarity и hour_rarity строго причинны (не зависят от будущих переходов)."""
    now = datetime(2014, 10, 1, 10, 0)
    data = {
        "user_id": ["u1"] * 3,
        "session_id": ["s1", "s2", "s3"],
        "start_ts": [now, now + timedelta(minutes=30), now + timedelta(hours=1)],
        "prev_tower_id": [None, "t1", "t2"],
        "tower_id": ["t1", "t2", "t3"],
        "dist_km": [0.0, 1.0, 2.0],
        "gap_sec": [0.0, 3600.0, 3600.0],
    }
    df = pl.DataFrame(data)
    t = a.add_transition_features(df, alpha=1.0)

    row0 = t.filter(pl.col("session_id") == "s1").row(0, named=True)
    assert row0["transition_rarity"] == pytest.approx(1.0 / 2.0)
    assert row0["hour_rarity"] == pytest.approx(1.0 / 2.0)

    row1 = t.filter(pl.col("session_id") == "s2").row(0, named=True)
    assert row1["transition_rarity"] == pytest.approx(1.0 / 3.0)
    assert row1["hour_rarity"] == pytest.approx(2.0 / 3.0)

    row2 = t.filter(pl.col("session_id") == "s3").row(0, named=True)
    assert row2["transition_rarity"] == pytest.approx(1.0 / 4.0)
    assert row2["hour_rarity"] == pytest.approx(1.0 / 4.0)

    # Мутационный тест причинности: добавление будущих переходов не меняет прошлые значения
    future = pl.DataFrame(
        {
            "user_id": ["u1"] * 5,
            "session_id": [f"f{i}" for i in range(5)],
            "start_ts": [now + timedelta(days=10 + i) for i in range(5)],
            "prev_tower_id": ["t3"] * 5,
            "tower_id": ["t9"] * 5,
            "dist_km": [5.0] * 5,
            "gap_sec": [1200.0] * 5,
        }
    )
    t_ext = a.add_transition_features(pl.concat([df, future]), alpha=1.0).filter(
        pl.col("session_id").is_in(["s1", "s2", "s3"])
    )
    assert t_ext["transition_rarity"].to_list() == pytest.approx(t["transition_rarity"].to_list())
    assert t_ext["hour_rarity"].to_list() == pytest.approx(t["hour_rarity"].to_list())


def test_add_transition_features_correctness():
    """Проверка корректности всех признаков через ручной расчет на маленьком датасете."""
    now = datetime(2014, 10, 1, 10, 0)
    data = {
        "user_id": ["u1"] * 5,
        "session_id": ["s1", "s2", "s3", "s4", "s5"],
        "start_ts": [
            now,
            now + timedelta(hours=2),
            now + timedelta(hours=4),
            now + timedelta(hours=5),
            now + timedelta(hours=6),
        ],
        "prev_tower_id": [None, "t1", "t2", "t3", "t4"],
        "tower_id": ["t1", "t2", "t3", "t4", "t5"],
        "dist_km": [0.0, 0.5, 5.0, 0.5, 10.0],
        "gap_sec": [0.0, 120.0, 7200.0, 60.0, 30.0],
    }
    t = a.add_transition_features(pl.DataFrame(data), alpha=1.0)
    t_valid = t.filter(pl.col("prev_tower_id").is_not_null())

    assert t_valid["is_moved"].to_list() == [0, 1, 0, 1]
    assert t_valid["transition_rarity"].to_list() == pytest.approx([1 / 3, 1 / 4, 1 / 5, 1 / 6])
    assert t_valid["hour_rarity"].to_list() == pytest.approx([1 / 3, 1 / 4, 1 / 5, 1 / 6])

    speed_actual = t_valid["speed_kmh"].to_list()
    assert speed_actual[0] == pytest.approx(15.0)
    assert speed_actual[1] == pytest.approx(2.5)
    assert speed_actual[2] == pytest.approx(30.0)
    assert speed_actual[3] is None

    assert t_valid["log_dist"].to_list() == pytest.approx([np.log(1.5), np.log(6.0), np.log(1.5), np.log(11.0)])
    assert t_valid["log_gap"].to_list() == pytest.approx([np.log(121), np.log(7201), np.log(61), np.log(31)])


# =========================================================
# 3. ТЕСТЫ ДЛЯ BASELINE, НЕПРЕРЫВНОГО SCORE И AP
# =========================================================
def test_baseline_thresholds_and_rule():
    """Проверка, что пороги считаются по октябрю, а правило корректно срабатывает."""
    n = 1000
    data = {
        "split": ["train"] * n + ["validation"] * n,
        "dist_km": [0.5] * n + [0.5] * n,
        "gap_sec": [500.0] * n + [500.0] * n,
        "transition_rarity": [0.5] * n + [0.5] * n,
        "hour_rarity": [0.5] * n + [0.5] * n,
    }
    df = pl.DataFrame(data).with_columns(
        pl.when((pl.col("split") == "validation") & (pl.int_range(0, 2000) == 1500))
        .then(100.0)
        .otherwise(pl.col("dist_km"))
        .alias("dist_km")
    )
    thr = a.compute_baseline_thresholds(df, q=0.99, october_split="validation")
    df_with_alerts = a.baseline_rule_anomaly(df, thresholds=thr)
    assert df_with_alerts.filter(pl.col("dist_km") > 50)["is_alert_rule"].sum() == 1
    assert df_with_alerts.filter(pl.col("split") == "train")["is_alert_rule"].sum() == 0


def test_continuous_rule_score_direction_and_ap():
    """Проверка направления rule_score (выше = более аномально) и корректности AP."""
    rng = np.random.default_rng(42)
    n = 500
    train_df = pl.DataFrame(
        {
            "dist_km": rng.uniform(0.0, 5.0, n),
            "gap_sec": rng.uniform(60.0, 3600.0, n),
            "transition_rarity": rng.uniform(0.2, 0.8, n),
            "hour_rarity": rng.uniform(0.2, 0.8, n),
        }
    )
    ref = a.fit_rule_score_reference(train_df, seed=42)
    probe = pl.DataFrame(
        {
            "dist_km": [1.0, 50.0, 1.0, 1.0],
            "gap_sec": [600.0, 600.0, 150000.0, 600.0],
            "transition_rarity": [0.5, 0.5, 0.5, 0.001],
            "hour_rarity": [0.5, 0.5, 0.5, 0.5],
        }
    )
    scores = a.compute_rule_continuous_score(probe, ref)
    # Аномальные строки (1, 2, 3) должны иметь строго более высокий score, чем норма (0)
    assert scores[1] > scores[0]
    assert scores[2] > scores[0]
    assert scores[3] > scores[0]

    y = np.array([False, True, True, True])
    cls = np.array([0, 1, 2, 3], dtype=np.int8)
    res = a.evaluate_detector_metrics(y, cls, scores, scores > scores[0])
    assert res["AP"] == pytest.approx(1.0)
    assert res["precision"] == pytest.approx(1.0)
    assert res["recall"] == pytest.approx(1.0)


# =========================================================
# 4. ТЕСТЫ ДЛЯ СИНТЕТИЧЕСКИХ АНОМАЛИЙ (ДОМЕН И СОГЛАСОВАННОСТЬ)
# =========================================================
def _history():
    rows = []
    for u, x in enumerate([31., 31.02, 31.1, 31.4]):
        for i in range(150):
            start = datetime(2014, 6, 1, 10) + timedelta(days=i)
            rows.append((u, u * 150 + i, start, start + timedelta(hours=1),
                         u, x, 121.4, "train" if i < 50 else "test", False, False))
    sessions = pl.DataFrame(rows, schema=[
        "user_id", "session_id", "start_ts", "end_ts", "tower_id", "lat", "lon",
        "split", "touches_suspected_gap", "in_right_truncated_edge",
    ], orient="row")
    return a.add_transition_features(a.build_transitions(sessions))


def test_no_fabricated_history_on_first_transition():
    h = _history()
    cold = h.filter(pl.col("user_cnt_cum") == 1).with_columns(pl.lit("test").alias("split"))
    syn, _, cls = a.inject_synthetic_anomalies(cold, history=h, rate=1)
    assert not np.isin(cls, [3, 4, 5]).any()
    assert syn["user_cnt_cum"].to_list() == [1] * cold.height
    assert syn["transition_rarity"].to_list() == syn["hour_rarity"].to_list() == [0.5] * cold.height


def test_synthetic_prefix_is_independent_of_later_events():
    h = _history()
    t = h.filter((pl.col("split") == "test") & (pl.col("user_cnt_cum") <= 90))
    mutated = h.with_columns(pl.when(pl.col("user_cnt_cum") > 90)
                             .then(999).otherwise(pl.col("tower_id")).alias("tower_id"))
    original, y, cls = a.inject_synthetic_anomalies(t, history=h, rate=0.25)
    other, y2, cls2 = a.inject_synthetic_anomalies(t, history=mutated, rate=0.25)
    assert y.any() and original.equals(other)
    assert np.array_equal(y, y2) and np.array_equal(cls, cls2)


def test_synthetic_anomalies_domain_validity_consistency_and_reproducibility():
    h = _history()
    df = h.filter(pl.col("split") == "test")
    gb = a.DEFAULT_GEO_BOX
    syn1, y1, cls1 = a.inject_synthetic_anomalies(df, history=h, rate=0.05)
    syn2, y2, cls2 = a.inject_synthetic_anomalies(df, history=h, rate=0.05)
    assert syn1.filter(~y1).equals(df.filter(~y1))
    assert syn1["user_cnt_cum"].equals(df["user_cnt_cum"])
    for row in syn1.filter(y1).iter_rows(named=True):
        prefix = h.filter((pl.col("user_id") == row["user_id"])
                          & (pl.col("start_ts") < row["start_ts"]))
        assert prefix.height + 1 == row["user_cnt_cum"]
        assert row["hour"] == row["start_ts"].hour
        assert row["prev_start_ts"] <= row["prev_end_ts"] < row["start_ts"]
        assert row["gap_sec"] == (row["start_ts"] - row["prev_end_ts"]).total_seconds()
        pc = 1 + prefix.filter((pl.col("prev_tower_id") == row["prev_tower_id"])
                               & (pl.col("tower_id") == row["tower_id"])).height
        hc = 1 + prefix.filter(pl.col("hour") == row["hour"]).height
        assert (pc, hc) == (row["pair_cnt_cum"], row["hour_cnt_cum"])
        assert row["transition_rarity"] == pytest.approx(pc / (prefix.height + 2))
        assert row["hour_rarity"] == pytest.approx(hc / (prefix.height + 2))
        assert h.filter((pl.col("split") == "train") & (pl.col("tower_id") == row["tower_id"])
                        & (pl.col("lat") == row["lat"]) & (pl.col("lon") == row["lon"])).height
        d = a._haversine_np(row["prev_lat"], row["prev_lon"], row["lat"], row["lon"])
        assert row["dist_km"] == pytest.approx(d)
        speed = d * 3600 / row["gap_sec"]
        assert row["speed_kmh"] == (pytest.approx(speed) if speed <= 1000 else None)

    # Воспроизводимость
    assert np.array_equal(y1, y2)
    assert np.array_equal(cls1, cls2)
    assert syn1.equals(syn2)

    # Есть и позитивы, и негативы, представлены все 5 классов
    assert y1.any() and (~y1).any()
    assert set(cls1[y1].tolist()) == {1, 2, 3, 4, 5}

    # Строгие доменные границы (никаких gap_sec = 864_000!)
    assert float(syn1["gap_sec"].max()) <= 48.0 * 3600.0
    assert float(syn1["gap_sec"].min()) > 0.0
    assert float(syn1["lat"].min()) >= gb["lat_min"] and float(syn1["lat"].max()) <= gb["lat_max"]
    assert float(syn1["lon"].min()) >= gb["lon_min"] and float(syn1["lon"].max()) <= gb["lon_max"]
    assert float(syn1["transition_rarity"].min()) > 0.0 and float(syn1["transition_rarity"].max()) <= 1.0
    assert float(syn1["hour_rarity"].min()) > 0.0 and float(syn1["hour_rarity"].max()) <= 1.0

    # Согласованность зависимых признаков
    expected_moved = (syn1["dist_km"].to_numpy() > 1.0).astype(np.int8)
    assert np.array_equal(syn1["is_moved"].to_numpy(), expected_moved)
    assert np.allclose(syn1["log_dist"].to_numpy(), np.log1p(syn1["dist_km"].to_numpy()))
    assert np.allclose(syn1["log_gap"].to_numpy(), np.log1p(syn1["gap_sec"].to_numpy()))


# =========================================================
# 5. ТЕСТЫ ДЛЯ IF И REASON_CODE
# =========================================================
def test_isolation_forest_fit_and_threshold():
    """Проверка, что IF обучается, выдает скор в правильном направлении и порог для бюджета 1%."""
    rng = np.random.default_rng(42)
    n = 1000
    df = pl.DataFrame(
        {
            "split": ["train"] * 800 + ["validation"] * 200,
            "feature1": rng.normal(0, 1, n).tolist(),
            "feature2": rng.normal(0, 1, n).tolist(),
        }
    )
    df_out, iso_model, threshold = a.run_isolation_forest(
        df, features=["feature1", "feature2"], alert_budget=0.01, n_estimators=20, max_samples=256
    )
    assert "iso_score" in df_out.columns and "iso_alert" in df_out.columns
    assert threshold is not None
    val_alerts = df_out.filter(pl.col("split") == "validation")["iso_alert"].sum()
    assert val_alerts <= 5
    # Направление score: далёкий выброс должен иметь более высокий score, чем центр (0, 0)
    sc_center = -iso_model.score_samples(np.array([[0.0, 0.0]]))[0]
    sc_outlier = -iso_model.score_samples(np.array([[15.0, 15.0]]))[0]
    assert sc_outlier > sc_center


def test_assign_reason_code():
    """Проверка, что reason_code присваивается корректно по правилам."""
    now = datetime(2014, 10, 1, 10, 0)
    data = {
        "split": ["validation"] * 5 + ["test"] * 5,
        "dist_km": [5.0] * 5 + [20.0, 5.0, 5.0, 5.0, 5.0],
        "gap_sec": [500.0] * 5 + [500.0, 2000.0, 500.0, 500.0, 500.0],
        "transition_rarity": [0.5] * 5 + [0.5, 0.5, 0.01, 0.5, 0.5],
        "hour_rarity": [0.5] * 5 + [0.5, 0.5, 0.5, 0.01, 0.5],
        "start_ts": [now] * 10,
    }
    df_out = a.assign_reason_code(
        pl.DataFrame(data),
        october_split="validation",
        q={"far_jump": 0.9, "long_gap": 0.9, "rare_transition": 0.1, "unusual_hour": 0.1},
    )
    test = df_out.filter(pl.col("split") == "test")
    assert test["reason_code"].to_list() == [
        "FAR_JUMP",
        "LONG_GAP",
        "RARE_TRANSITION",
        "UNUSUAL_HOUR",
        "MULTIVARIATE",
    ]


# =========================================================
# 6. ТЕСТ ИНТЕГРАЦИИ (RUN) — С ПОЗИТИВНЫМИ СИНТЕТИЧЕСКИМИ ПРИМЕРАМИ И БЕЗ WARNING
# =========================================================
def test_run_pipeline_smoke(tmp_path):
    """Smoke-тест полного пайплайна аномалий с гарантированными позитивными примерами (0 warning)."""
    now = datetime(2014, 6, 1, 10, 0)
    n_per_user = 40
    users = [f"u{i}" for i in range(10)]
    rows = []
    sid = 0
    for u_idx, u in enumerate(users):
        for step in range(n_per_user):
            split = "train" if step < 20 else ("validation" if step < 30 else "test")
            ts = now + timedelta(hours=step * 2 + u_idx * 0.1)
            rows.append(
                (
                    u,
                    f"s{sid}",
                    ts,
                    ts + timedelta(minutes=10),
                    f"t{step % 3}",
                    31.2 + 0.01 * (step % 3),
                    121.4 + 0.01 * (step % 3),
                    split,
                    False,
                    False,
                )
            )
            sid += 1

    sessions_df = pl.DataFrame(
        rows,
        schema=[
            "user_id",
            "session_id",
            "start_ts",
            "end_ts",
            "tower_id",
            "lat",
            "lon",
            "split",
            "touches_suspected_gap",
            "in_right_truncated_edge",
        ],
        orient="row",
    )
    sessions_path = tmp_path / "sessions.parquet"
    sessions_df.write_parquet(sessions_path)

    config = {
        "paths": {"data_dir": str(tmp_path), "metrics_csv": str(tmp_path / "metrics.csv")},
        "seed": 42,
        "anomalies": {
            "max_gap_hours": 48,
            "transition_alpha": 1.0,
            "october_split": "validation",
            "alert_budget": 0.01,
            "n_estimators": 10,
            "max_samples": 64,
            "synthetic_rate": 0.10,
            "synthetic_seeds": [42, 101],
            "eval_budgets": [0.01, 0.05],
            "run_sensitivity": False,
        },
    }
    config_path = tmp_path / "config.yaml"
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f)

    out_dir = tmp_path / "results"
    manifest = a.run(str(config_path), sessions_path=str(sessions_path), out_dir=str(out_dir))

    assert os.path.exists(out_dir / "anomalies.parquet")
    assert os.path.exists(out_dir / "isolation_forest.pkl")
    assert os.path.exists(out_dir / "run_manifest.json")
    assert os.path.exists(tmp_path / "metrics.csv")

    df_out = pl.read_parquet(out_dir / "anomalies.parquet")
    for col in ("is_alert", "iso_alert", "anomaly_score", "rule_score", "iso_score", "is_alert_rule", "rule_alert_budget", "reason_code"):
        assert col in df_out.columns
    assert manifest["benchmark_version"] == "v3_clean_prefix"
    assert manifest["primary_detector"] == manifest["primary_detector_by_val_ap"]
    assert "stability_mean_std" in manifest
    assert "budget_comparison" in manifest
    assert "budget_comparison_equal_k" in manifest


# =========================================================
# 7. РЕГРЕССИОННЫЕ ТЕСТЫ ПРОПУСКОВ ПОКРЫТИЯ, NaN И EQUAL-K
# =========================================================
def _make_session_row(
    uid: str,
    sid: str,
    start_ts: datetime,
    end_ts: datetime,
    tid: str,
    lat: float,
    lon: float,
    split: str = "validation",
    touches_gap: bool = False,
    right_edge: bool = False,
) -> dict:
    return {
        "user_id": uid,
        "session_id": sid,
        "start_ts": start_ts,
        "end_ts": end_ts,
        "tower_id": tid,
        "lat": lat,
        "lon": lon,
        "split": split,
        "touches_suspected_gap": touches_gap,
        "in_right_truncated_edge": right_edge,
    }


def test_build_transitions_gap_completely_between_valid_sessions():
    """Воспроизведение ошибки 10.1: пропуск полностью между двумя валидными сессиями."""
    gap = (datetime(2014, 10, 11, 23, 45), datetime(2014, 10, 12, 23, 0))
    df = pl.DataFrame(
        [
            _make_session_row("u1", "s1", datetime(2014, 10, 11, 23, 0), datetime(2014, 10, 11, 23, 30), "t1", 31.1, 121.1),
            _make_session_row("u1", "s2", datetime(2014, 10, 12, 23, 15), datetime(2014, 10, 12, 23, 45), "t2", 31.2, 121.2),
        ]
    )
    # Без передачи gap_intervals старая логика пропускала пару с gap_sec = 85500
    assert a.build_transitions(df, max_gap_hours=48.0, gap_intervals=None).height == 1
    # С учётом зарегистрированного пропуска пара исключается
    assert a.build_transitions(df, max_gap_hours=48.0, gap_intervals=[gap]).height == 0


def test_build_transitions_gap_overlap_first_and_second_session():
    """Пересечение первой или второй сессии с пропуском исключает переход."""
    gap = (datetime(2014, 10, 11, 23, 45), datetime(2014, 10, 12, 23, 0))
    df = pl.DataFrame(
        [
            # u1: первая сессия пересекает начало пропуска
            _make_session_row("u1", "s1", datetime(2014, 10, 11, 23, 30), datetime(2014, 10, 12, 0, 15), "t1", 31.1, 121.1, touches_gap=True),
            _make_session_row("u1", "s2", datetime(2014, 10, 12, 23, 30), datetime(2014, 10, 12, 23, 50), "t2", 31.2, 121.2, touches_gap=False),
            # u2: вторая сессия пересекает конец пропуска
            _make_session_row("u2", "s3", datetime(2014, 10, 11, 22, 0), datetime(2014, 10, 11, 22, 30), "t1", 31.1, 121.1, touches_gap=False),
            _make_session_row("u2", "s4", datetime(2014, 10, 12, 22, 45), datetime(2014, 10, 12, 23, 15), "t2", 31.2, 121.2, touches_gap=True),
        ]
    )
    assert a.build_transitions(df, max_gap_hours=48.0, gap_intervals=[gap]).height == 0


def test_build_transitions_touching_gap_boundary_without_overlap():
    """Касание границ пропуска без строгого пересечения допустимо."""
    gap = (datetime(2014, 10, 11, 23, 45), datetime(2014, 10, 12, 23, 0))
    df = pl.DataFrame(
        [
            # Пара ДО пропуска: заканчивается ровно на gs (23:45)
            _make_session_row("u1", "s1", datetime(2014, 10, 11, 22, 0), datetime(2014, 10, 11, 22, 30), "t1", 31.1, 121.1),
            _make_session_row("u1", "s2", datetime(2014, 10, 11, 23, 45), datetime(2014, 10, 11, 23, 45), "t2", 31.2, 121.2),
            # Пара ПОСЛЕ пропуска: начинается ровно с ge (23:00)
            _make_session_row("u2", "s3", datetime(2014, 10, 12, 22, 30), datetime(2014, 10, 12, 23, 0), "t1", 31.1, 121.1),
            _make_session_row("u2", "s4", datetime(2014, 10, 12, 23, 30), datetime(2014, 10, 12, 23, 45), "t2", 31.2, 121.2),
        ]
    )
    tr = a.build_transitions(df, max_gap_hours=48.0, gap_intervals=[gap])
    assert tr.height == 2
    assert set(tr["session_id"].to_list()) == {"s2", "s4"}


def test_build_transitions_multiple_gaps_no_gaps_and_split_boundaries():
    """Несколько пропусков, отсутствие пропусков и переходы через границы train/validation/test."""
    gaps = [
        (datetime(2014, 7, 5, 1, 0), datetime(2014, 7, 5, 4, 0)),
        (datetime(2014, 10, 11, 23, 45), datetime(2014, 10, 12, 23, 0)),
    ]
    df = pl.DataFrame(
        [
            # Пересекает первый пропуск (train)
            _make_session_row("u1", "s1", datetime(2014, 7, 5, 0, 0), datetime(2014, 7, 5, 0, 30), "t1", 31.1, 121.1, "train"),
            _make_session_row("u1", "s2", datetime(2014, 7, 5, 4, 30), datetime(2014, 7, 5, 5, 0), "t2", 31.2, 121.2, "train"),
            # Валидный переход в train без пропуска
            _make_session_row("u1", "s3", datetime(2014, 7, 5, 6, 0), datetime(2014, 7, 5, 6, 30), "t3", 31.3, 121.3, "train"),
            # Граница train -> validation (исключается)
            _make_session_row("u2", "s4", datetime(2014, 9, 30, 23, 0), datetime(2014, 9, 30, 23, 30), "t1", 31.1, 121.1, "train"),
            _make_session_row("u2", "s5", datetime(2014, 10, 1, 0, 30), datetime(2014, 10, 1, 1, 0), "t2", 31.2, 121.2, "validation"),
            # Пересекает второй пропуск (validation)
            _make_session_row("u3", "s6", datetime(2014, 10, 11, 22, 0), datetime(2014, 10, 11, 22, 30), "t1", 31.1, 121.1, "validation"),
            _make_session_row("u3", "s7", datetime(2014, 10, 13, 0, 0), datetime(2014, 10, 13, 0, 30), "t2", 31.2, 121.2, "validation"),
            # Граница validation -> test (исключается)
            _make_session_row("u4", "s8", datetime(2014, 10, 31, 23, 0), datetime(2014, 10, 31, 23, 30), "t1", 31.1, 121.1, "validation"),
            _make_session_row("u4", "s9", datetime(2014, 11, 1, 0, 30), datetime(2014, 11, 1, 1, 0), "t2", 31.2, 121.2, "test"),
        ]
    )
    # С пропусками остаётся только s2 -> s3
    tr_g = a.build_transitions(df, max_gap_hours=48.0, gap_intervals=gaps)
    assert tr_g["session_id"].to_list() == ["s3"]
    # При пустом списке пропусков остаются 3 внутрисплитовых пары (s2, s3, s7), межсплитовые s5/s9 всё равно отброшены
    tr_no_g = a.build_transitions(df, max_gap_hours=48.0, gap_intervals=[])
    assert set(tr_no_g["session_id"].to_list()) == {"s2", "s3", "s7"}


def test_load_gap_intervals_from_coverage_parquet_and_quality_json(tmp_path):
    """Загрузка интервалов пропусков из coverage_15min.parquet и fallback на data_quality.json."""
    t0 = datetime(2014, 10, 11, 23, 30)
    cov = pl.DataFrame(
        {
            "bin_start": [t0 + timedelta(minutes=15 * i) for i in range(6)],
            "is_suspected_gap": [False, True, True, False, True, False],
        }
    )
    cov_path = tmp_path / "coverage_15min.parquet"
    cov.write_parquet(cov_path)
    ivs = a.load_gap_intervals(data_dir=tmp_path)
    assert ivs == [
        (t0 + timedelta(minutes=15), t0 + timedelta(minutes=45)),
        (t0 + timedelta(minutes=60), t0 + timedelta(minutes=75)),
    ]

    cov_path.unlink()
    dq_path = tmp_path / "data_quality.json"
    dq_path.write_text(
        '{"detected_gap_intervals": [{"start": "2014-10-11T23:45:00", "end": "2014-10-12T23:00:00"}]}',
        encoding="utf-8",
    )
    ivs_json = a.load_gap_intervals(data_dir=tmp_path)
    assert ivs_json == [(datetime(2014, 10, 11, 23, 45), datetime(2014, 10, 12, 23, 0))]


def test_isolation_forest_handles_nan_and_inf_speed():
    """NaN и inf в speed_kmh не вызывают ошибок и дают конечные скоры."""
    rng = np.random.default_rng(42)
    n = 400
    speed = rng.uniform(0.0, 60.0, n).tolist()
    speed[0] = None
    speed[1] = float("nan")
    speed[2] = float("inf")
    speed[300] = None
    df = pl.DataFrame(
        {
            "split": ["train"] * 300 + ["validation"] * 100,
            "is_moved": rng.integers(0, 2, n).tolist(),
            "speed_kmh": speed,
            "log_dist": rng.uniform(0.0, 3.0, n).tolist(),
        }
    )
    out, _, thr = a.run_isolation_forest(
        df, features=["is_moved", "speed_kmh", "log_dist"], n_estimators=10, max_samples=64
    )
    assert np.isfinite(thr)
    assert np.all(np.isfinite(out["iso_score"].to_numpy()))


def test_equal_k_budget_identical_alert_count():
    """Equal-K сравнение гарантирует строго одинаковое число алертов K для всех детекторов."""
    rng = np.random.default_rng(7)
    n = 1000
    y = np.zeros(n, dtype=bool)
    y[:10] = True
    cls = np.zeros(n, dtype=np.int8)
    cls[:10] = 1
    s1 = rng.uniform(0, 1, n)
    s2 = rng.uniform(0, 1, n)
    r1 = a.evaluate_equal_k_budget(y, cls, s1, budget=0.01)
    r2 = a.evaluate_equal_k_budget(y, cls, s2, budget=0.01)
    assert r1["n_alerts"] == r2["n_alerts"] == 10
    assert r1["k"] == r2["k"] == 10


def test_synthetic_time_preserves_shanghai_timezone_and_hours():
    h = _history().with_columns(
        pl.col("start_ts", "prev_start_ts", "prev_end_ts")
        .dt.replace_time_zone("Asia/Shanghai").dt.cast_time_unit("ns")
    )
    part = h.filter(pl.col("split") == "test")
    syn, _, cls = a.inject_synthetic_anomalies(part, history=h, rate=0.05)
    assert (cls == 4).any()
    assert syn.schema == part.schema
    assert syn["hour"].equals(syn["start_ts"].dt.hour())
    assert np.array_equal(syn["gap_sec"], (syn["start_ts"] - syn["prev_end_ts"]).dt.total_seconds())

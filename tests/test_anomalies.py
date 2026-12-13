import pytest
import polars as pl
import numpy as np
import os
import json
from datetime import datetime, timedelta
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
        "end_ts": [now + timedelta(minutes=10), now + timedelta(hours=1, minutes=10), now + timedelta(hours=3, minutes=10)],
        "tower_id": ["t1", "t2", "t3"],
        "lat": [30.0, 31.0, 32.0],
        "lon": [120.0, 121.0, 122.0],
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
    assert row0["dist_km"] > 100 

def test_build_transitions_filters():
    """Проверка фильтрации невалидных переходов (gap, split, отсутствие вышек)."""
    now = datetime(2014, 10, 1, 10, 0)
    data = {
        "user_id": ["u1", "u1", "u1", "u1"],
        "session_id": ["s1", "s2", "s3", "s4"],
        "start_ts": [now, now + timedelta(hours=1), now + timedelta(hours=2), now + timedelta(hours=50)],
        "end_ts": [now + timedelta(minutes=10), now + timedelta(hours=1, minutes=10), now + timedelta(hours=2, minutes=10), now + timedelta(hours=50, minutes=10)],
        "tower_id": ["t1", None, "t3", "t4"],
        "lat": [30.0, 31.0, 32.0, 33.0],
        "lon": [120.0, 121.0, 122.0, 123.0],
        "split": ["train", "train", "validation", "train"],
        "touches_suspected_gap": [False, False, False, False],
        "in_right_truncated_edge": [False, False, False, False],
    }
    df = pl.DataFrame(data)
    transitions = a.build_transitions(df, max_gap_hours=48)
    assert transitions.height == 0

# =========================================================
# 2. ТЕСТЫ ДЛЯ ПРИЗНАКОВ (ПРИЧИННОСТЬ)
# =========================================================
def test_add_transition_features_causality():
    """Проверка, что transition_rarity и hour_rarity строго причинны (не зависят от будущих переходов)."""
    now = datetime(2014, 10, 1, 10, 0)
    data = {
        "user_id": ["u1"] * 3,
        "session_id": ["s1", "s2", "s3"],
        # s1 и s2 в один час (10), s3 в другой (11)
        "start_ts": [now, now + timedelta(minutes=30), now + timedelta(hours=1)],
        "prev_tower_id": [None, "t1", "t2"],
        "tower_id": ["t1", "t2", "t3"],
        "dist_km": [0.0, 1.0, 2.0],
        "gap_sec": [0, 3600, 3600],
    }
    df = pl.DataFrame(data)
    t = a.add_transition_features(df, alpha=1.0)

    # Строго причинный знаменатель user_cnt_cum (без будущего user_total):
    # s1 (user_cnt=1, pair_cnt=1, hour_cnt=1): 1/(1+1)=0.5, 1/(1+1)=0.5
    # s2 (user_cnt=2, pair_cnt=1, hour_cnt=2): 1/(2+1)=1/3, 2/(2+1)=2/3
    # s3 (user_cnt=3, pair_cnt=1, hour_cnt=1): 1/(3+1)=0.25, 1/(3+1)=0.25
    row0 = t.filter(pl.col("session_id") == "s1").row(0, named=True)
    assert row0["transition_rarity"] == pytest.approx(1.0 / 2.0)
    assert row0["hour_rarity"] == pytest.approx(1.0 / 2.0)

    row1 = t.filter(pl.col("session_id") == "s2").row(0, named=True)
    assert row1["transition_rarity"] == pytest.approx(1.0 / 3.0)
    assert row1["hour_rarity"] == pytest.approx(2.0 / 3.0)

    row2 = t.filter(pl.col("session_id") == "s3").row(0, named=True)
    assert row2["transition_rarity"] == pytest.approx(1.0 / 4.0)
    assert row2["hour_rarity"] == pytest.approx(1.0 / 4.0)

    # Мутационный тест причинности: добавление будущих переходов не меняет прошлые значения!
    future = pl.DataFrame({
        "user_id": ["u1"] * 5,
        "session_id": [f"f{i}" for i in range(5)],
        "start_ts": [now + timedelta(days=10 + i) for i in range(5)],
        "prev_tower_id": ["t3"] * 5,
        "tower_id": ["t9"] * 5,
        "dist_km": [5.0] * 5,
        "gap_sec": [1200] * 5,
    })
    t_ext = a.add_transition_features(pl.concat([df, future]), alpha=1.0).filter(
        pl.col("session_id").is_in(["s1", "s2", "s3"])
    )
    assert t_ext["transition_rarity"].to_list() == pytest.approx(t["transition_rarity"].to_list())
    assert t_ext["hour_rarity"].to_list() == pytest.approx(t["hour_rarity"].to_list())
        
# =========================================================
# 3. ТЕСТЫ ДЛЯ BASELINE
# =========================================================
def test_baseline_thresholds_and_rule():
    """Проверка, что пороги считаются по октябрю, а правило корректно срабатывает."""
    n = 1000
    # Все значения одинаковые, чтобы q99 был предсказуем
    data = {
        "split": ["train"] * n + ["validation"] * n,
        "dist_km": [0.5] * n + [0.5] * n,
        "gap_sec": [500.0] * n + [500.0] * n,
        "transition_rarity": [0.5] * n + [0.5] * n,
    }
    df = pl.DataFrame(data)
    
    # Добавляем аномалию в validation (одна строка на 1500-й позиции)
    df = df.with_columns(
        pl.when((pl.col("split") == "validation") & (pl.arange(0, 2000) == 1500))
          .then(1000.0)
          .otherwise(pl.col("dist_km"))
          .alias("dist_km")
    )
    
    thr = a.compute_baseline_thresholds(df, q=0.99, october_split="validation")
    assert "thr_dist" in thr
    
    df_with_alerts = a.baseline_rule_anomaly(df, thresholds=thr)
    
    # Аномалия найдена
    assert df_with_alerts.filter(pl.col("dist_km") > 900)["is_alert_rule"].sum() == 1
    # В train нет ложных срабатываний
    assert df_with_alerts.filter(pl.col("split") == "train")["is_alert_rule"].sum() == 0

# =========================================================
# 4. ТЕСТЫ ДЛЯ IF
# =========================================================
def test_isolation_forest_fit_and_threshold():
    """Проверка, что IF обучается, выдает скор и порог для бюджета 1%."""
    np.random.seed(42)
    n = 1000
    data = {
        "split": ["train"] * 800 + ["validation"] * 200,
        "feature1": np.random.normal(0, 1, n).tolist(),
        "feature2": np.random.normal(0, 1, n).tolist(),
    }
    df = pl.DataFrame(data)
    
    df_out, iso_model, threshold = a.run_isolation_forest(
        df, features=["feature1", "feature2"], alert_budget=0.01, n_estimators=10
    )
    
    assert "iso_score" in df_out.columns
    assert "iso_alert" in df_out.columns
    assert threshold is not None
    val_alerts = df_out.filter(pl.col("split") == "validation")["iso_alert"].sum()
    assert val_alerts <= 5 

# =========================================================
# 5. ТЕСТЫ ДЛЯ REASON_CODE
# =========================================================
def test_assign_reason_code():
    """Проверка, что reason_code присваивается корректно по правилам."""
    now = datetime(2014, 10, 1, 10, 0)
    data = {
        "split": ["validation"] * 5 + ["test"] * 5,
        "dist_km": [5.0] * 5 + [20.0, 5.0, 5.0, 5.0, 5.0],
        "gap_sec": [500] * 5 + [500, 2000, 500, 500, 500],
        "transition_rarity": [0.5] * 5 + [0.5, 0.5, 0.01, 0.5, 0.5],
        "hour_rarity": [0.5] * 5 + [0.5, 0.5, 0.5, 0.01, 0.5],
        "start_ts": [now] * 10,
    }
    df = pl.DataFrame(data)
    
    df_out = a.assign_reason_code(df, october_split="validation", q=dict(far_jump=0.9, long_gap=0.9, rare_transition=0.1, unusual_hour=0.1))
    
    test = df_out.filter(pl.col("split") == "test")
    assert test["reason_code"][0] == "FAR_JUMP"
    assert test["reason_code"][1] == "LONG_GAP"
    assert test["reason_code"][2] == "RARE_TRANSITION"
    assert test["reason_code"][3] == "UNUSUAL_HOUR"
    assert test["reason_code"][4] == "MULTIVARIATE"

# =========================================================
# 6. ТЕСТ ИНТЕГРАЦИИ (RUN)
# =========================================================
def test_run_pipeline_smoke(tmp_path):
    """Smoke-тест полного пайплайна на искусственных данных (без сессий)."""
    now = datetime(2014, 10, 1, 10, 0)
    n_sessions = 100
    users = [f"u{i}" for i in range(10)]
    sessions_data = {
        "user_id": [users[i % 10] for i in range(n_sessions)],
        "session_id": [f"s{i}" for i in range(n_sessions)],
        "start_ts": [now + timedelta(hours=i) for i in range(n_sessions)],
        "end_ts": [now + timedelta(hours=i, minutes=10) for i in range(n_sessions)],
        "tower_id": ["t1"] * n_sessions,
        "lat": [30.0] * n_sessions,
        "lon": [120.0] * n_sessions,
        "split": ["train"] * 50 + ["validation"] * 25 + ["test"] * 25,
        "touches_suspected_gap": [False] * n_sessions,
        "in_right_truncated_edge": [False] * n_sessions,
    }
    sessions_df = pl.DataFrame(sessions_data)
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
            "n_estimators": 5,
        }
    }
    config_path = tmp_path / "config.yaml"
    import yaml
    with open(config_path, "w") as f:
        yaml.dump(config, f)
        
    out_dir = tmp_path / "results"
    
    manifest = a.run(str(config_path), sessions_path=str(sessions_path), out_dir=str(out_dir))
    
    assert os.path.exists(out_dir / "anomalies.parquet")
    assert os.path.exists(out_dir / "isolation_forest.pkl")
    assert os.path.exists(out_dir / "run_manifest.json")
    assert os.path.exists(tmp_path / "metrics.csv")
    
    df_out = pl.read_parquet(out_dir / "anomalies.parquet")
    assert "is_alert" in df_out.columns
    assert "iso_alert" in df_out.columns
    assert "anomaly_score" in df_out.columns
    assert "reason_code" in df_out.columns
    assert manifest["primary_detector"] == "baseline_rule"

# =========================================================
# 2.1 ТЕСТ КОРРЕКТНОСТИ РАСЧЕТА ВСЕХ ПРИЗНАКОВ
# =========================================================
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
            now + timedelta(hours=6)
        ],
        "prev_tower_id": [None, "t1", "t2", "t3", "t4"],
        "tower_id": ["t1", "t2", "t3", "t4", "t5"],
        "dist_km": [0.0, 0.5, 5.0, 0.5, 10.0],
        "gap_sec": [0, 120, 7200, 60, 30],
    }
    df = pl.DataFrame(data)
    
    t = a.add_transition_features(df, alpha=1.0)
    
    # Отфильтровываем первую сессию (s1), у которой нет перехода
    t_valid = t.filter(pl.col("prev_tower_id").is_not_null())
    
    # --- Проверка is_moved ---
    is_moved_expected = [0, 1, 0, 1]
    is_moved_actual = t_valid["is_moved"].to_list()
    assert is_moved_actual == is_moved_expected
    
    # --- Проверка transition_rarity (строго причинно: pair_cnt_cum / (user_cnt_cum + alpha)) ---
    # s2..s5 имеют user_cnt_cum = 2, 3, 4, 5 и уникальные пары (pair_cnt_cum = 1), alpha = 1.0:
    tr_expected = [1.0 / 3.0, 1.0 / 4.0, 1.0 / 5.0, 1.0 / 6.0]
    tr_actual = t_valid["transition_rarity"].to_list()
    for exp, act in zip(tr_expected, tr_actual):
        assert act == pytest.approx(exp)
        
    # --- Проверка hour_rarity (строго причинно: hour_cnt_cum / (user_cnt_cum + alpha)) ---
    # s2 (час 12), s3 (час 14), s4 (час 15), s5 (час 16) — все уникальные часы (hour_cnt_cum = 1):
    hr_expected = [1.0 / 3.0, 1.0 / 4.0, 1.0 / 5.0, 1.0 / 6.0]
    hr_actual = t_valid["hour_rarity"].to_list()
    for exp, act in zip(hr_expected, hr_actual):
        assert act == pytest.approx(exp)

    # --- Проверка speed_kmh ---
    # s1->s2: 0.5 / (120/3600) = 15.0
    # s2->s3: 5.0 / (7200/3600) = 2.5
    # s3->s4: 0.5 / (60/3600) = 30.0
    # s4->s5: gap=30 < 60 -> None
    speed_expected = [15.0, 2.5, 30.0, None]
    speed_actual = t_valid["speed_kmh"].to_list()
    for exp, act in zip(speed_expected, speed_actual):
        if exp is None:
            assert act is None
        else:
            assert act == pytest.approx(exp)
            
    # --- Проверка log-преобразований ---
    log_dist_expected = [np.log(1.5), np.log(6.0), np.log(1.5), np.log(11.0)]
    log_dist_actual = t_valid["log_dist"].to_list()
    for exp, act in zip(log_dist_expected, log_dist_actual):
        assert act == pytest.approx(exp)
        
    log_gap_expected = [np.log(121), np.log(7201), np.log(61), np.log(31)]
    log_gap_actual = t_valid["log_gap"].to_list()
    for exp, act in zip(log_gap_expected, log_gap_actual):
        assert act == pytest.approx(exp)


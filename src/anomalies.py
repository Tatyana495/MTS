"""src/anomalies.py — Участник 4. Обнаружение необычных перемещений.

Запуск:
    python -m src.anomalies --config configs/default.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
import polars as pl
import yaml
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, precision_score, recall_score


# ---------------------------------------------------------------
# 1. Пары последовательных сессий
# ---------------------------------------------------------------
def build_transitions(sessions: pl.DataFrame, max_gap_hours: float = 48.0) -> pl.DataFrame:
    s = sessions.sort(["user_id", "start_ts"])

    # 1. Исключить prehistory (до июня)
    s = s.filter(pl.col("split") != "prehistory")

    # 2. shift(1).over(user_id) — предыдущая сессия ДО исключения сбоев покрытия,
    # чтобы переходы не склеивались через пропуск журнала (11-12 окт)
    s = s.with_columns([
        pl.col("session_id").shift(1).over("user_id").alias("prev_session_id"),
        pl.col("start_ts").shift(1).over("user_id").alias("prev_start_ts"),
        pl.col("end_ts").shift(1).over("user_id").alias("prev_end_ts"),
        pl.col("tower_id").shift(1).over("user_id").alias("prev_tower_id"),
        pl.col("lat").shift(1).over("user_id").alias("prev_lat"),
        pl.col("lon").shift(1).over("user_id").alias("prev_lon"),
        pl.col("split").shift(1).over("user_id").alias("prev_split"),
        pl.col("touches_suspected_gap").shift(1).over("user_id").alias("prev_touches_gap"),
        pl.col("in_right_truncated_edge").shift(1).over("user_id").alias("prev_in_right_edge"),
    ])

    # 3. Фильтр: только валидные переходы (без сбоя покрытия и правого усечения с обеих сторон)
    t = s.filter(
        pl.col("prev_session_id").is_not_null()
        & (~pl.col("touches_suspected_gap"))
        & (~pl.col("prev_touches_gap").fill_null(False))
        & (~pl.col("in_right_truncated_edge"))
        & (~pl.col("prev_in_right_edge").fill_null(False))
        & pl.col("tower_id").is_not_null()
        & pl.col("prev_tower_id").is_not_null()
        & (pl.col("start_ts") > pl.col("prev_end_ts"))
        & ((pl.col("start_ts") - pl.col("prev_end_ts")).dt.total_seconds() / 3600.0 <= max_gap_hours)
        & (pl.col("split") == pl.col("prev_split"))
    )

    # 6. Haversine
    R = 6371.0
    t = t.with_columns([
        ((pl.col("lat") - pl.col("prev_lat")) * np.pi / 360).alias("dlat_2"),
        ((pl.col("lon") - pl.col("prev_lon")) * np.pi / 360).alias("dlon_2"),
    ]).with_columns(
        (pl.col("dlat_2").sin() ** 2
         + pl.col("lat").cast(pl.Float64).mul(np.pi / 180).cos()
         * pl.col("prev_lat").cast(pl.Float64).mul(np.pi / 180).cos()
         * pl.col("dlon_2").sin() ** 2).alias("a")
    ).with_columns(
        (2 * R * pl.col("a").sqrt().arcsin()).alias("dist_km")
    ).with_columns(
        ((pl.col("start_ts") - pl.col("prev_end_ts")).dt.total_seconds()).alias("gap_sec")
    )

    return t.select([
        "user_id", "session_id", "prev_session_id",
        "prev_tower_id", "tower_id", "start_ts", "prev_end_ts",
        "dist_km", "gap_sec", "split",
    ])


# ---------------------------------------------------------------
# 2. Признаки перехода
# ---------------------------------------------------------------
def add_transition_features(transitions: pl.DataFrame, alpha: float = 1.0) -> pl.DataFrame:
    """Признаки перехода с причинностью (cum_count) и is_moved."""
    t = transitions.sort(["user_id", "start_ts"])

    # 1. is_moved — бинарный: пользователь сменил вышку
    t = t.with_columns(
        (pl.col("dist_km") > 1.0).cast(pl.Int8).alias("is_moved")
    )

    # 2. transition_rarity — строго причинно (только прошлые и текущий переход, без будущего user_total!)
    t = t.with_columns([
        pl.col("tower_id").cum_count().over("user_id").alias("user_cnt_cum"),
        pl.col("tower_id").cum_count().over(["user_id", "prev_tower_id", "tower_id"]).alias("pair_cnt_cum"),
    ]).with_columns(
        (pl.col("pair_cnt_cum") / (pl.col("user_cnt_cum") + alpha)).alias("transition_rarity")
    )

    # 3. hour_rarity — строго причинно (накопленный знаменатель user_cnt_cum без будущего)
    t = t.with_columns(pl.col("start_ts").dt.hour().alias("hour")).with_columns(
        pl.col("hour").cum_count().over(["user_id", "hour"]).alias("hour_cnt_cum")
    ).with_columns(
        (pl.col("hour_cnt_cum") / (pl.col("user_cnt_cum") + alpha)).alias("hour_rarity")
    )

    # 4. speed_kmh — эвристика (оставляем для анализа и reason_code, но в модель не включаем)
    speed_raw = pl.col("dist_km") / (pl.col("gap_sec") / 3600.0)
    t = t.with_columns(
        pl.when((pl.col("gap_sec") >= 60) & (speed_raw <= 1000))
          .then(speed_raw)
          .otherwise(None)
          .alias("speed_kmh")
    )

    # 5. Логарифмы — для отчёта/EDA (в модель не входят)
    t = t.with_columns([
        (pl.col("dist_km") + 1).log().alias("log_dist"),
        (pl.col("gap_sec") + 1).log().alias("log_gap"),
    ])

    return t


# ---------------------------------------------------------------
# 3. Baseline: правило на квантилях (пороги — с октября)
# ---------------------------------------------------------------
def compute_baseline_thresholds(
    t: pl.DataFrame,
    q: float = 0.99,
    october_split: str = "validation",
) -> dict:
    """Пороги baseline — по октябрю. Считаем ОДИН раз на полном transitions."""
    oct_ = t.filter(pl.col("split") == october_split)
    if oct_.height == 0:
        raise ValueError(f"Нет строк для split='{october_split}' — проверь имя сплита")
    return dict(
        thr_dist=float(oct_["dist_km"].quantile(q)),
        thr_gap=float(oct_["gap_sec"].quantile(q)),
        thr_rarity=float(oct_["transition_rarity"].quantile(1 - q)),
    )


def baseline_rule_anomaly(
    t: pl.DataFrame,
    thresholds: dict | None = None,
    q: float = 0.99,
    october_split: str = "validation",
) -> pl.DataFrame:
    """Baseline: правило на квантилях. Если thresholds не переданы —
    считает их по октябрю (требует, чтобы в t был октябрь)."""
    if thresholds is None:
        thresholds = compute_baseline_thresholds(t, q=q, october_split=october_split)

    return t.with_columns(
        (
            (pl.col("dist_km") > thresholds["thr_dist"])
            | (pl.col("gap_sec") > thresholds["thr_gap"])
            | (pl.col("transition_rarity") < thresholds["thr_rarity"])
        ).alias("is_alert_rule")
    )


# ---------------------------------------------------------------
# 4. Isolation Forest: обучение на train, порог на октябре
# ---------------------------------------------------------------
def run_isolation_forest(
    t: pl.DataFrame,
    features: list[str] | None = None,
    october_split: str = "validation",
    alert_budget: float = 0.01,
    n_estimators: int = 50,
    seed: int = 42,
) -> tuple[pl.DataFrame, IsolationForest, float]:
    """IF: обучение на train, порог — квантиль anomaly_score на октябре,
    применение ко всем строкам. Возвращает (df, model, threshold)."""
    if features is None:
        features = ["is_moved", "dist_km", "gap_sec", "transition_rarity", "hour_rarity"]

    train = t.filter(pl.col("split") == "train")
    X_train = train.select(features).to_numpy()
    iso = IsolationForest(n_estimators=n_estimators, contamination="auto", random_state=seed)
    iso.fit(X_train)

    oct_ = t.filter(pl.col("split") == october_split)
    scores_oct = -iso.score_samples(oct_.select(features).to_numpy())
    threshold = float(np.quantile(scores_oct, 1.0 - alert_budget))

    scores_all = -iso.score_samples(t.select(features).to_numpy())
    return t.with_columns([
        pl.Series("iso_score", scores_all),
        pl.Series("iso_alert", scores_all > threshold),
    ]), iso, threshold


# ---------------------------------------------------------------
# 5. reason_code по ТЗ
# ---------------------------------------------------------------
def assign_reason_code(
    t: pl.DataFrame,
    october_split: str = "validation",
    q: dict | None = None,
) -> pl.DataFrame:
    """reason_code: FAR_JUMP / LONG_GAP / RARE_TRANSITION / UNUSUAL_HOUR /
    IMPOSSIBLE_SPEED / MULTIVARIATE. Пороги — с октября."""
    if q is None:
        q = dict(far_jump=0.99, long_gap=0.99, rare_transition=0.01, unusual_hour=0.01)
    oct_ = t.filter(pl.col("split") == october_split)
    thr = dict(
        far_jump=float(oct_["dist_km"].quantile(q["far_jump"])),
        long_gap=float(oct_["gap_sec"].quantile(q["long_gap"])),
        rare_transition=float(oct_["transition_rarity"].quantile(q["rare_transition"])),
        unusual_hour=float(oct_["hour_rarity"].quantile(q["unusual_hour"])),
    )
    return t.with_columns(
        pl.when(pl.col("dist_km") > thr["far_jump"]).then(pl.lit("FAR_JUMP"))
          .when(pl.col("gap_sec") > thr["long_gap"]).then(pl.lit("LONG_GAP"))
          .when(pl.col("transition_rarity") < thr["rare_transition"]).then(pl.lit("RARE_TRANSITION"))
          .when(pl.col("hour_rarity") < thr["unusual_hour"]).then(pl.lit("UNUSUAL_HOUR"))
          .when((pl.col("gap_sec") >= 60)
                & (pl.col("dist_km") / (pl.col("gap_sec") / 3600.0) > 1000))
          .then(pl.lit("IMPOSSIBLE_SPEED"))
          .otherwise(pl.lit("MULTIVARIATE"))
          .alias("reason_code")
    )


# ---------------------------------------------------------------
# 6. Синтетические аномалии
# ---------------------------------------------------------------
def inject_synthetic_anomalies(
    t: pl.DataFrame,
    seed: int = 42,
    rate: float = 0.01,
    oct_q: dict | None = None,
) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    """Внедряет 4 класса синтетических аномалий.

    anomaly_class:
      0 = норма
      1 = скорость (одномерный выброс)
      2 = разрыв (одномерный выброс)
      3 = редкость (одномерный выброс)
      4 = комбинация (многомерная: все признаки умеренные, но вместе невозможны)

    oct_q — октябрьские квантили, по которым калибруется класс 4:
      q99_dist, q99_gap, q05_gap, q01_rar, q01_hour.
    """
    if oct_q is None:
        oct_q = dict(q99_dist=500.0, q99_gap=864000.0, q05_gap=60.0, q01_rar=0.5, q01_hour=0.5)

    # значения класса 4: ниже одномерных порогов, но вместе невозможны
    combo_dist = 0.95 * oct_q["q99_dist"]
    combo_gap  = oct_q["q05_gap"]
    combo_rar  = 10.0 * oct_q["q01_rar"]
    combo_hour = 10.0 * oct_q["q01_hour"]

    rng = np.random.default_rng(seed)
    n = t.height
    n_syn = int(n * rate)
    n_per_class = n_syn // 4

    all_idx = rng.choice(n, size=n_syn, replace=False)
    idx_speed = all_idx[:n_per_class]
    idx_gap = all_idx[n_per_class:2 * n_per_class]
    idx_rarity = all_idx[2 * n_per_class:3 * n_per_class]
    idx_combo = all_idx[3 * n_per_class:]

    is_synthetic = np.zeros(n, dtype=bool)
    anomaly_class = np.zeros(n, dtype=np.int8)
    for idx, cls in [(idx_speed, 1), (idx_gap, 2), (idx_rarity, 3), (idx_combo, 4)]:
        is_synthetic[idx] = True
        anomaly_class[idx] = cls

    syn = t.with_row_index("_i").with_columns([
        # dist_km
        pl.when(pl.col("_i").is_in(idx_speed.tolist()))
          .then(pl.col("dist_km") * 10 + 1000)
          .when(pl.col("_i").is_in(idx_combo.tolist()))
          .then(combo_dist)
          .otherwise(pl.col("dist_km")).alias("dist_km"),

        # gap_sec
        pl.when(pl.col("_i").is_in(idx_speed.tolist()))
          .then(120)
          .when(pl.col("_i").is_in(idx_gap.tolist()))
          .then(864_000)
          .when(pl.col("_i").is_in(idx_combo.tolist()))
          .then(combo_gap)
          .otherwise(pl.col("gap_sec")).alias("gap_sec"),

        # transition_rarity
        pl.when(pl.col("_i").is_in(idx_rarity.tolist()))
          .then(0.000001)
          .when(pl.col("_i").is_in(idx_combo.tolist()))
          .then(combo_rar)
          .otherwise(pl.col("transition_rarity")).alias("transition_rarity"),

        # hour_rarity
        pl.when(pl.col("_i").is_in(idx_rarity.tolist()))
          .then(0.000001)
          .when(pl.col("_i").is_in(idx_combo.tolist()))
          .then(combo_hour)
          .otherwise(pl.col("hour_rarity")).alias("hour_rarity"),
    ]).with_columns([
        (pl.col("dist_km") > 1.0).cast(pl.Int8).alias("is_moved"),
    ]).drop("_i")

    return syn, is_synthetic, anomaly_class


# ---------------------------------------------------------------
# 7. Основной запуск
# ---------------------------------------------------------------
DEFAULT_FEATURES = ["is_moved", "dist_km", "gap_sec", "transition_rarity", "hour_rarity"]


def run(
    config_path: str,
    sessions_path: str | None = None,
    out_dir: str | None = None,
) -> dict[str, Any]:
    cfg = yaml.safe_load(open(config_path, encoding="utf-8"))
    an = cfg.get("anomalies", {})
    seed = int(cfg.get("seed", 42))
    sessions_path = sessions_path or f"{cfg['paths']['data_dir']}/sessions.parquet"
    out_dir = out_dir or "results_anomalies"
    os.makedirs(out_dir, exist_ok=True)

    features = an.get("features") or DEFAULT_FEATURES
    october_split = an.get("october_split", "validation")
    alert_budget = float(an.get("alert_budget", 0.01))
    n_estimators = int(an.get("n_estimators", 50))

    s = pl.read_parquet(sessions_path)

    transitions = build_transitions(s, max_gap_hours=an.get("max_gap_hours", 48))
    transitions = add_transition_features(transitions, alpha=an.get("transition_alpha", 1.0))

    # baseline — пороги с октября
    transitions = baseline_rule_anomaly(transitions, october_split=october_split)

    # IF — обучение на train, порог на октябре
    t0 = time.time()
    transitions, iso_model, threshold = run_isolation_forest(
        transitions,
        features=features,
        october_split=october_split,
        alert_budget=alert_budget,
        n_estimators=n_estimators,
        seed=seed,
    )
    train_sec = time.time() - t0
    joblib.dump(iso_model, os.path.join(out_dir, "isolation_forest.pkl"))

    # reason_code
    transitions = assign_reason_code(
        transitions,
        october_split=october_split,
        q=an.get("reason_quantiles"),
    )

    # --- СИНТЕТИКА (только val/test) ---
    oct_ = transitions.filter(pl.col("split") == october_split)
    oct_q = dict(
        q99_dist=float(oct_["dist_km"].quantile(0.99)),
        q99_gap=float(oct_["gap_sec"].quantile(0.99)),
        q05_gap=float(oct_["gap_sec"].quantile(0.05)),
        q01_rar=float(oct_["transition_rarity"].quantile(0.01)),
        q01_hour=float(oct_["hour_rarity"].quantile(0.01)),
    )

    syn_rows: list[dict] = []
    # Пороги baseline — один раз на полном transitions (там есть октябрь)
    baseline_thr = compute_baseline_thresholds(
        transitions, q=0.99, october_split=october_split
    )  
    for split_name in ("validation", "test"):
        part = transitions.filter(pl.col("split") == split_name)
        if part.height == 0:
            continue
        syn, y, cls = inject_synthetic_anomalies(part, seed=seed, oct_q=oct_q)

        # пересчёт признаков после мутации
        syn = syn.with_columns([
            (pl.col("dist_km") > 1.0).cast(pl.Int8).alias("is_moved"),
        ])

        X_syn = syn.select(features).to_numpy()
        score_if = -iso_model.score_samples(X_syn)
        pred_if = score_if > threshold

        syn = baseline_rule_anomaly(syn, thresholds=baseline_thr)
        pred_rule = syn["is_alert_rule"].to_numpy()
        for model_name, pred, score in (
            ("rule", pred_rule, pred_rule.astype(float)),
            ("isolation_forest", pred_if, score_if),
        ):
            for metric_name, value in (
                ("precision", precision_score(y, pred, zero_division=0)),
                ("recall", recall_score(y, pred, zero_division=0)),
                ("AP", average_precision_score(y, score)),
            ):
                syn_rows.append(dict(
                    task="anomalies", split=split_name, scenario="synthetic",
                    model=model_name, metric=metric_name,
                    value=float(value),
                    n_evaluable=int(len(y)), n_total=int(len(y)),
                    seed=seed, train_seconds=train_sec, inference_seconds=0.0,
                ))

    # --- ВЫГРУЗКА anomalies.parquet: baseline — ОСНОВНОЙ детектор ---
    out = transitions.select([
        "user_id", "session_id",
        pl.col("start_ts").alias("event_ts"),
        pl.col("iso_score").alias("anomaly_score"),
        pl.col("is_alert_rule").alias("is_alert"),      # ← BASELINE как основной
        pl.col("iso_alert").alias("iso_alert"),         # ← IF для сравнения
        "reason_code",
        "dist_km", "gap_sec", "speed_kmh",
        "transition_rarity", "hour_rarity", "log_dist", "log_gap",
        "split",
    ])
    out_path = os.path.join(out_dir, "anomalies.parquet")
    out.write_parquet(out_path)

    # --- OBSERVED-метрики ---
    observed_rows: list[dict] = []
    for split_name in ("validation", "test"):
        part = out.filter(pl.col("split") == split_name)
        if part.height == 0:
            continue
        for model_name, col in (("rule", "is_alert"), ("isolation_forest", "iso_alert")):
            observed_rows.append(dict(
                task="anomalies", split=split_name, scenario="observed",
                model=model_name, metric="alert_rate",
                value=float(part[col].mean()),
                n_evaluable=int(part.height), n_total=int(part.height),
                seed=seed, train_seconds=train_sec, inference_seconds=0.0,
            ))
    observed_rows.append(dict(
        task="anomalies", split=october_split, scenario="observed",
        model="isolation_forest", metric="threshold",
        value=float(threshold),
        n_evaluable=int(transitions.filter(pl.col("split") == october_split).height),
        n_total=int(transitions.height),
        seed=seed, train_seconds=train_sec, inference_seconds=0.0,
    ))

    # --- metrics.csv (атомарно; не перезаписываем results_duration/metrics.csv) ---
    all_rows = pd.DataFrame(syn_rows + observed_rows)
    local_metrics_path = os.path.join(out_dir, "metrics.csv")
    tmp_local = local_metrics_path + ".tmp"
    all_rows.to_csv(tmp_local, index=False)
    os.replace(tmp_local, local_metrics_path)

    metrics_path = cfg["paths"].get("metrics_csv", "metrics.csv")
    norm_metrics = os.path.normpath(metrics_path).replace("\\", "/")
    if norm_metrics.endswith("results_duration/metrics.csv"):
        metrics_path = "metrics.csv"
    if os.path.abspath(metrics_path) != os.path.abspath(local_metrics_path):
        os.makedirs(os.path.dirname(metrics_path) or ".", exist_ok=True)
        if os.path.exists(metrics_path):
            old = pd.read_csv(metrics_path)
            old = old[old["task"] != "anomalies"]
            merged = pd.concat([old, all_rows], ignore_index=True)
        else:
            merged = all_rows
        tmp_shared = metrics_path + ".tmp"
        merged.to_csv(tmp_shared, index=False)
        os.replace(tmp_shared, metrics_path)

    # --- manifest ---
    val_ = transitions.filter(pl.col("split") == october_split)
    test_ = transitions.filter(pl.col("split") == "test")
    manifest = {
        "module": "anomalies",
        "primary_detector": "baseline_rule",
        "n_transitions": int(transitions.height),
        "threshold_october_q99": threshold,
        "alert_rate_rule_val": float(val_["is_alert_rule"].mean()) if val_.height else None,
        "alert_rate_if_val": float(val_["iso_alert"].mean()) if val_.height else None,
        "alert_rate_rule_test": float(test_["is_alert_rule"].mean()) if test_.height else None,
        "alert_rate_if_test": float(test_["iso_alert"].mean()) if test_.height else None,
        "n_both_test": int((test_["is_alert_rule"] & test_["iso_alert"]).sum()) if test_.height else 0,
        "features_if": features,
        "n_estimators": n_estimators,
        "artifacts": [out_path, os.path.join(out_dir, "isolation_forest.pkl")],
    }
    with open(os.path.join(out_dir, "run_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--sessions", default=None)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    run(args.config, args.sessions, args.out_dir)


if __name__ == "__main__":
    main()

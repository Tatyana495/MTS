"""src/anomalies.py — Участник 4. Обнаружение необычных перемещений.

Запуск:
    python -m src.anomalies --config configs/default.yaml
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import polars as pl
from src.prepare_data import load_config
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)

DEFAULT_FEATURES = ["is_moved", "dist_km", "gap_sec", "transition_rarity", "hour_rarity"]
DEFAULT_GEO_BOX = {"lat_min": 30.6, "lat_max": 31.9, "lon_min": 120.8, "lon_max": 122.1}
DEFAULT_BUDGETS = [0.005, 0.01, 0.02, 0.05]
DEFAULT_SYNTHETIC_SEEDS = [42, 101, 202, 303, 404]

SYNTHETIC_CLASS_NAMES = {
    1: "fast_jump",
    2: "unusual_gap",
    3: "rare_route",
    4: "unusual_hour",
    5: "multivariate_combo",
}


# 1. Пары последовательных сессий
def load_gap_intervals(
    data_dir: str | Path | None = None,
    coverage_15min_path: str | Path | None = None,
    data_quality_path: str | Path | None = None,
) -> list[tuple[dt.datetime, dt.datetime]]:
    """Загружает зарегистрированные интервалы сбоя покрытия из coverage_15min.parquet
    или data_quality.json без жёсткого указания конкретных дат."""
    cov_path = Path(coverage_15min_path) if coverage_15min_path else (
        Path(data_dir) / "coverage_15min.parquet" if data_dir else None
    )
    if cov_path is not None and cov_path.exists():
        cov = pl.read_parquet(cov_path).sort("bin_start")
        if "is_suspected_gap" in cov.columns:
            gap_mask = pl.col("is_suspected_gap").fill_null(False)
        elif "observation_status" in cov.columns:
            gap_mask = pl.col("observation_status") == "suspected_data_gap"
        else:
            gap_mask = pl.lit(False)
        gap_bins = cov.filter(gap_mask)["bin_start"].to_list()
        if not gap_bins:
            return []
        if cov.height >= 2:
            diffs = cov["bin_start"].diff().drop_nulls()
            step = diffs.min() if diffs.len() > 0 else dt.timedelta(minutes=15)
            if not isinstance(step, dt.timedelta) or step <= dt.timedelta(0):
                step = dt.timedelta(minutes=15)
        else:
            step = dt.timedelta(minutes=15)
        intervals: list[tuple[dt.datetime, dt.datetime]] = []
        cur_s = gap_bins[0]
        cur_e = cur_s + step
        for b in gap_bins[1:]:
            if b == cur_e:
                cur_e = b + step
            else:
                intervals.append((cur_s, cur_e))
                cur_s = b
                cur_e = b + step
        intervals.append((cur_s, cur_e))
        return intervals

    dq_path = Path(data_quality_path) if data_quality_path else (
        Path(data_dir) / "data_quality.json" if data_dir else None
    )
    if dq_path is not None and dq_path.exists():
        dq = json.loads(dq_path.read_text(encoding="utf-8"))
        out: list[tuple[dt.datetime, dt.datetime]] = []
        for item in dq.get("detected_gap_intervals", []):
            out.append((dt.datetime.fromisoformat(item["start"]), dt.datetime.fromisoformat(item["end"])))
        return out
    return []


def _align_ts_to_dtype(ts: dt.datetime, dtype: pl.DataType) -> pl.Expr:
    """Приводит Python datetime к точному типу (unit + tz) столбца Polars."""
    tz = getattr(dtype, "time_zone", None)
    if tz is None:
        if ts.tzinfo is not None:
            ts = ts.replace(tzinfo=None)
    else:
        if ts.tzinfo is None:
            from zoneinfo import ZoneInfo

            ts = ts.replace(tzinfo=ZoneInfo(tz))
    return pl.lit(ts).cast(dtype)


def build_transitions(
    sessions: pl.DataFrame,
    max_gap_hours: float = 48.0,
    gap_intervals: list[tuple[dt.datetime, dt.datetime]] | None = None,
) -> pl.DataFrame:
    """Строит валидные последовательные переходы пользователя (prev -> curr)
    внутри одного сплита без склейки через сбои покрытия и правый край.

    Если переданы gap_intervals (из coverage_15min.parquet / data_quality.json),
    дополнительно исключаются пары, у которых межусессионный интервал
    (prev_end_ts, start_ts) строго пересекается с любым зарегистрированным
    пропуском покрытия (prev_end_ts < gap_end и start_ts > gap_start).
    """
    if sessions.height == 0:
        return pl.DataFrame(
            schema={
                "user_id": pl.String,
                "session_id": pl.String,
                "prev_session_id": pl.String,
                "prev_tower_id": pl.String,
                "tower_id": pl.String,
                "start_ts": pl.Datetime("ns"),
                "prev_end_ts": pl.Datetime("ns"),
                "lat": pl.Float64,
                "lon": pl.Float64,
                "prev_lat": pl.Float64,
                "prev_lon": pl.Float64,
                "dist_km": pl.Float64,
                "gap_sec": pl.Float64,
                "split": pl.String,
            }
        )

    s = sessions.sort(["user_id", "start_ts"])

    # 1. Исключить prehistory (до июня)
    s = s.filter(pl.col("split") != "prehistory")

    # 2. shift(1).over(user_id) — предыдущая сессия ДО исключения сбоев покрытия,
    # чтобы переходы не склеивались через пропуск журнала (11-12 окт)
    s = s.with_columns(
        [
            pl.col("session_id").shift(1).over("user_id").alias("prev_session_id"),
            pl.col("start_ts").shift(1).over("user_id").alias("prev_start_ts"),
            pl.col("end_ts").shift(1).over("user_id").alias("prev_end_ts"),
            pl.col("tower_id").shift(1).over("user_id").alias("prev_tower_id"),
            pl.col("lat").shift(1).over("user_id").alias("prev_lat"),
            pl.col("lon").shift(1).over("user_id").alias("prev_lon"),
            pl.col("split").shift(1).over("user_id").alias("prev_split"),
            pl.col("touches_suspected_gap").shift(1).over("user_id").alias("prev_touches_gap"),
            pl.col("in_right_truncated_edge").shift(1).over("user_id").alias("prev_in_right_edge"),
        ]
    )

    # 3. Фильтр: только валидные переходы (без сбоя покрытия и правого усечения с обеих сторон)
    t = s.filter(
        pl.col("prev_session_id").is_not_null()
        & (~pl.col("touches_suspected_gap"))
        & (~pl.col("prev_touches_gap").fill_null(False))
        & (~pl.col("in_right_truncated_edge"))
        & (~pl.col("prev_in_right_edge").fill_null(False))
        & pl.col("tower_id").is_not_null()
        & pl.col("prev_tower_id").is_not_null()
        & pl.col("lat").is_not_null()
        & pl.col("lon").is_not_null()
        & pl.col("prev_lat").is_not_null()
        & pl.col("prev_lon").is_not_null()
        & (pl.col("start_ts") > pl.col("prev_end_ts"))
        & ((pl.col("start_ts") - pl.col("prev_end_ts")).dt.total_seconds() / 3600.0 <= max_gap_hours)
        & (pl.col("split") == pl.col("prev_split"))
    )

    # 3б. Исключение пар, чей интервал (prev_end_ts, start_ts) пересекает зарегистрированный пропуск
    if gap_intervals and t.height > 0:
        dt_type = t.schema["start_ts"]
        crosses_gap = pl.lit(False)
        for gs, ge in gap_intervals:
            gs_lit = _align_ts_to_dtype(gs, dt_type)
            ge_lit = _align_ts_to_dtype(ge, dt_type)
            crosses_gap = crosses_gap | ((pl.col("prev_end_ts") < ge_lit) & (pl.col("start_ts") > gs_lit))
        t = t.filter(~crosses_gap)

    # 4. Haversine (с защитой clip(0, 1) от численной ошибки sqrt)
    r_earth = 6371.0
    t = (
        t.with_columns(
            [
                ((pl.col("lat") - pl.col("prev_lat")) * np.pi / 360.0).alias("dlat_2"),
                ((pl.col("lon") - pl.col("prev_lon")) * np.pi / 360.0).alias("dlon_2"),
            ]
        )
        .with_columns(
            (
                pl.col("dlat_2").sin() ** 2
                + pl.col("lat").cast(pl.Float64).mul(np.pi / 180.0).cos()
                * pl.col("prev_lat").cast(pl.Float64).mul(np.pi / 180.0).cos()
                * pl.col("dlon_2").sin() ** 2
            )
            .clip(0.0, 1.0)
            .alias("a")
        )
        .with_columns((2.0 * r_earth * pl.col("a").sqrt().arcsin()).alias("dist_km"))
        .with_columns(
            ((pl.col("start_ts") - pl.col("prev_end_ts")).dt.total_seconds().cast(pl.Float64)).alias(
                "gap_sec"
            )
        )
    )

    return t.select(
        [
            "user_id",
            "session_id",
            "prev_session_id",
            "prev_tower_id",
            "tower_id",
            "start_ts",
            "prev_end_ts",
            "lat",
            "lon",
            "prev_lat",
            "prev_lon",
            "dist_km",
            "gap_sec",
            "split",
        ]
    )


# 2. Признаки перехода (строго причинные)
def add_transition_features(transitions: pl.DataFrame, alpha: float = 1.0) -> pl.DataFrame:
    """Строго причинные признаки перехода (cum_count без утечки будущего user_total)."""
    if transitions.height == 0:
        return transitions.with_columns(
            [
                pl.lit(0, dtype=pl.Int8).alias("is_moved"),
                pl.lit(0, dtype=pl.UInt32).alias("user_cnt_cum"),
                pl.lit(0, dtype=pl.UInt32).alias("pair_cnt_cum"),
                pl.lit(0.0, dtype=pl.Float64).alias("transition_rarity"),
                pl.lit(0, dtype=pl.Int8).alias("hour"),
                pl.lit(0, dtype=pl.UInt32).alias("hour_cnt_cum"),
                pl.lit(0.0, dtype=pl.Float64).alias("hour_rarity"),
                pl.lit(None, dtype=pl.Float64).alias("speed_kmh"),
                pl.lit(0.0, dtype=pl.Float64).alias("log_dist"),
                pl.lit(0.0, dtype=pl.Float64).alias("log_gap"),
            ]
        )

    sort_cols = ["user_id", "start_ts"] + (
        ["session_id"] if "session_id" in transitions.columns else []
    )
    t = transitions.sort(sort_cols)

    # 1. is_moved — бинарный: перемещение > 1 км
    t = t.with_columns((pl.col("dist_km") > 1.0).cast(pl.Int8).alias("is_moved"))

    # 2. transition_rarity — строго причинно (накопленный знаменатель user_cnt_cum)
    t = t.with_columns(
        [
            pl.col("tower_id").cum_count().over("user_id").alias("user_cnt_cum"),
            pl.col("tower_id")
            .cum_count()
            .over(["user_id", "prev_tower_id", "tower_id"])
            .alias("pair_cnt_cum"),
        ]
    ).with_columns(
        (pl.col("pair_cnt_cum") / (pl.col("user_cnt_cum") + alpha)).alias("transition_rarity")
    )

    # 3. hour_rarity — строго причинно
    t = (
        t.with_columns(pl.col("start_ts").dt.hour().alias("hour"))
        .with_columns(pl.col("hour").cum_count().over(["user_id", "hour"]).alias("hour_cnt_cum"))
        .with_columns(
            (pl.col("hour_cnt_cum") / (pl.col("user_cnt_cum") + alpha)).alias("hour_rarity")
        )
    )

    # 4. speed_kmh — диагностическая эвристика (в модель не включаем)
    speed_raw = pl.col("dist_km") / (pl.col("gap_sec") / 3600.0)
    t = t.with_columns(
        pl.when((pl.col("gap_sec") >= 60) & (speed_raw <= 1000))
        .then(speed_raw)
        .otherwise(None)
        .alias("speed_kmh")
    )

    # 5. Логарифмы — для отчёта/EDA
    t = t.with_columns(
        [
            (pl.col("dist_km").clip(lower_bound=0.0) + 1.0).log().alias("log_dist"),
            (pl.col("gap_sec").clip(lower_bound=0.0) + 1.0).log().alias("log_gap"),
        ]
    )

    return t


# 3. Baseline: квантильное правило + непрерывный anomaly score
def compute_baseline_thresholds(
    t: pl.DataFrame,
    q: float = 0.99,
    october_split: str = "validation",
) -> dict[str, float]:
    """Пороги baseline — по октябрю (validation)."""
    oct_ = t.filter(pl.col("split") == october_split)
    if oct_.height == 0:
        raise ValueError(f"Нет строк для split='{october_split}' — проверь имя сплита")
    return {
        "thr_dist": float(oct_["dist_km"].quantile(q)),
        "thr_gap": float(oct_["gap_sec"].quantile(q)),
        "thr_rarity": float(oct_["transition_rarity"].quantile(1.0 - q)),
        "thr_hour_rarity": float(oct_["hour_rarity"].quantile(1.0 - q))
        if "hour_rarity" in oct_.columns
        else 0.0,
    }


def baseline_rule_anomaly(
    t: pl.DataFrame,
    thresholds: dict[str, float] | None = None,
    q: float = 0.99,
    october_split: str = "validation",
) -> pl.DataFrame:
    """Baseline: бинарное правило на квантилях (dist > q99 | gap > q99 | rarity < q01)."""
    if thresholds is None:
        thresholds = compute_baseline_thresholds(t, q=q, october_split=october_split)

    return t.with_columns(
        (
            (pl.col("dist_km") > thresholds["thr_dist"])
            | (pl.col("gap_sec") > thresholds["thr_gap"])
            | (pl.col("transition_rarity") < thresholds["thr_rarity"])
        ).alias("is_alert_rule")
    )


def fit_rule_score_reference(train_df: pl.DataFrame, max_ref_points: int = 200_000, seed: int = 42) -> dict[str, Any]:
    """Обучает эталонные эмпирические распределения (ECDF + IQR) СТРОГО на train
    для непрерывного anomaly score rule-based baseline."""
    if train_df.height == 0:
        raise ValueError("Пустой train_df для fit_rule_score_reference")
    rng = np.random.default_rng(seed)
    idx = (
        rng.choice(train_df.height, size=max_ref_points, replace=False)
        if train_df.height > max_ref_points
        else np.arange(train_df.height)
    )
    ref: dict[str, Any] = {}
    for col, direction in (
        ("dist_km", "high"),
        ("gap_sec", "high"),
        ("transition_rarity", "low"),
        ("hour_rarity", "low"),
    ):
        if col not in train_df.columns:
            continue
        vals = train_df[col].to_numpy().astype(np.float64)[idx]
        vals = vals[np.isfinite(vals)]
        vals.sort()
        q25, q75 = np.quantile(vals, [0.25, 0.75])
        iqr = max(float(q75 - q25), 1e-6)
        ref[col] = {
            "sorted": vals,
            "direction": direction,
            "iqr": iqr,
            "q99": float(np.quantile(vals, 0.99)),
            "q01": float(np.quantile(vals, 0.01)),
            "max": float(vals[-1]),
            "min": float(vals[0]),
        }
    return ref


def compute_rule_continuous_score(df: pl.DataFrame, ref: dict[str, Any]) -> np.ndarray:
    """Непрерывный anomaly score для rule-based baseline (выше = более аномально).

    Для каждого признака вычисляется хвостовая неожиданность -log(p_tail) по ECDF train
    плюс мягкая линейная добавка за пределами train, после чего берётся максимум по признакам
    (непрерывное обобщение дизъюнкции OR-правила).
    """
    n = df.height
    if n == 0:
        return np.empty(0, dtype=np.float64)
    eps = 1e-6
    scores = np.zeros(n, dtype=np.float64)
    for col, meta in ref.items():
        if col not in df.columns:
            continue
        x = df[col].to_numpy().astype(np.float64)
        s_ref = meta["sorted"]
        m = len(s_ref)
        if meta["direction"] == "high":
            # Доля train строго выше x (хвостовая вероятность справа)
            rank_hi = np.searchsorted(s_ref, x, side="right")
            p_tail = np.clip(1.0 - rank_hi / m, eps, 1.0)
            excess = np.maximum(0.0, (x - meta["q99"]) / meta["iqr"])
            comp = -np.log(p_tail) + 0.1 * np.log1p(excess)
        else:
            # Доля train <= x (хвостовая вероятность слева)
            rank_lo = np.searchsorted(s_ref, x, side="left")
            p_tail = np.clip((rank_lo + 1.0) / (m + 1.0), eps, 1.0)
            excess = np.maximum(0.0, (meta["q01"] - x) / meta["iqr"])
            comp = -np.log(p_tail) + 0.1 * np.log1p(excess)
        scores = np.maximum(scores, comp)
    return scores


# 4. Isolation Forest: обучение на train, порог на октябре
def _prepare_if_matrix(df: pl.DataFrame, features: list[str]) -> np.ndarray:
    """Формирует конечную float64-матрицу без NaN/inf для совместимости
    со всеми версиями scikit-learn (включая speed_kmh = null при gap < 60 с)."""
    x = df.select(features).to_numpy().astype(np.float64, copy=True)
    return np.nan_to_num(x, nan=0.0, posinf=1000.0, neginf=0.0)


def run_isolation_forest(
    t: pl.DataFrame,
    features: list[str] | None = None,
    october_split: str = "validation",
    alert_budget: float = 0.01,
    n_estimators: int = 100,
    max_samples: int | str = 2048,
    contamination: str | float = "auto",
    seed: int = 42,
) -> tuple[pl.DataFrame, IsolationForest, float]:
    """IF: обучение на train, порог — квантиль anomaly_score на октябре,
    применение ко всем строкам. Возвращает (df, model, threshold)."""
    if features is None:
        features = list(DEFAULT_FEATURES)

    train = t.filter(pl.col("split") == "train")
    if train.height == 0:
        raise ValueError("Нет строк для split='train' для обучения IsolationForest")
    eff_max_samples = (
        min(int(max_samples), train.height) if isinstance(max_samples, int) else max_samples
    )
    x_train = _prepare_if_matrix(train, features)
    iso = IsolationForest(
        n_estimators=n_estimators,
        max_samples=eff_max_samples,
        contamination=contamination,
        random_state=seed,
        n_jobs=-1,
    )
    iso.fit(x_train)

    oct_ = t.filter(pl.col("split") == october_split)
    if oct_.height == 0:
        raise ValueError(f"Нет строк для split='{october_split}' для калибровки порога IF")
    scores_oct = -iso.score_samples(_prepare_if_matrix(oct_, features))
    threshold = float(np.quantile(scores_oct, 1.0 - alert_budget))

    scores_all = -iso.score_samples(_prepare_if_matrix(t, features))
    return (
        t.with_columns(
            [
                pl.Series("iso_score", scores_all),
                pl.Series("iso_alert", scores_all > threshold),
            ]
        ),
        iso,
        threshold,
    )


# 5. reason_code по ТЗ
def assign_reason_code(
    t: pl.DataFrame,
    october_split: str = "validation",
    q: dict[str, float] | None = None,
) -> pl.DataFrame:
    """reason_code: FAR_JUMP / LONG_GAP / RARE_TRANSITION / UNUSUAL_HOUR /
    IMPOSSIBLE_SPEED / MULTIVARIATE. Пороги — с октября."""
    if q is None:
        q = {
            "far_jump": 0.99,
            "long_gap": 0.99,
            "rare_transition": 0.01,
            "unusual_hour": 0.01,
        }
    oct_ = t.filter(pl.col("split") == october_split)
    thr = {
        "far_jump": float(oct_["dist_km"].quantile(q["far_jump"])),
        "long_gap": float(oct_["gap_sec"].quantile(q["long_gap"])),
        "rare_transition": float(oct_["transition_rarity"].quantile(q["rare_transition"])),
        "unusual_hour": float(oct_["hour_rarity"].quantile(q["unusual_hour"])),
    }
    return t.with_columns(
        pl.when(pl.col("dist_km") > thr["far_jump"])
        .then(pl.lit("FAR_JUMP"))
        .when(pl.col("gap_sec") > thr["long_gap"])
        .then(pl.lit("LONG_GAP"))
        .when(pl.col("transition_rarity") < thr["rare_transition"])
        .then(pl.lit("RARE_TRANSITION"))
        .when(pl.col("hour_rarity") < thr["unusual_hour"])
        .then(pl.lit("UNUSUAL_HOUR"))
        .when(
            (pl.col("gap_sec") >= 60)
            & (pl.col("dist_km") / (pl.col("gap_sec") / 3600.0) > 1000)
        )
        .then(pl.lit("IMPOSSIBLE_SPEED"))
        .otherwise(pl.lit("MULTIVARIATE"))
        .alias("reason_code")
    )


# 6. Независимый доменно-валидный синтетический бенчмарк (5 классов)
def compute_train_domain_stats(
    train_df: pl.DataFrame,
    max_gap_hours: float = 48.0,
    geo_box: dict[str, float] | None = None,
) -> dict[str, float]:
    """Извлекает опорные статистики СТРОГО из train и предметных ограничений конфига.
    Не использует validation/test и не использует пороги детекторов."""
    gb = geo_box or DEFAULT_GEO_BOX
    # Максимальная диагональ geo_box (км)
    lat_span_km = (gb["lat_max"] - gb["lat_min"]) * 111.19
    lon_span_km = (
        (gb["lon_max"] - gb["lon_min"])
        * 111.19
        * float(np.cos(np.radians(0.5 * (gb["lat_min"] + gb["lat_max"]))))
    )
    max_box_dist_km = float(np.hypot(lat_span_km, lon_span_km))

    if train_df.height == 0:
        return {
            "max_gap_sec": float(max_gap_hours * 3600.0),
            "max_box_dist_km": max_box_dist_km,
            "tr_dist_p95": 15.0,
            "tr_dist_p98": 25.0,
            "tr_gap_p10": 180.0,
            "tr_gap_p95": 86400.0,
            "tr_rar_p05": 0.05,
            "tr_rar_p10": 0.10,
            "tr_hrar_p05": 0.05,
            "tr_hrar_p10": 0.10,
            "tr_user_cnt_p75": 100.0,
            "tr_user_cnt_p95": 500.0,
        }

    dist_nz = train_df.filter(pl.col("dist_km") > 0.1)["dist_km"]
    d_p95 = float(dist_nz.quantile(0.95)) if dist_nz.len() > 0 else 15.0
    d_p98 = float(dist_nz.quantile(0.98)) if dist_nz.len() > 0 else 25.0
    uc_col = train_df["user_cnt_cum"] if "user_cnt_cum" in train_df.columns else None
    return {
        "max_gap_sec": float(max_gap_hours * 3600.0),
        "max_box_dist_km": max_box_dist_km,
        "tr_dist_p95": min(d_p95, max_box_dist_km * 0.4),
        "tr_dist_p98": min(d_p98, max_box_dist_km * 0.6),
        "tr_gap_p10": max(60.0, float(train_df["gap_sec"].quantile(0.10))),
        "tr_gap_p95": min(float(train_df["gap_sec"].quantile(0.95)), float(max_gap_hours * 3600.0) * 0.85),
        "tr_rar_p05": float(train_df["transition_rarity"].quantile(0.05)),
        "tr_rar_p10": float(train_df["transition_rarity"].quantile(0.10)),
        "tr_hrar_p05": float(train_df["hour_rarity"].quantile(0.05)),
        "tr_hrar_p10": float(train_df["hour_rarity"].quantile(0.10)),
        "tr_user_cnt_p75": float(uc_col.quantile(0.75)) if uc_col is not None else 100.0,
        "tr_user_cnt_p95": float(uc_col.quantile(0.95)) if uc_col is not None else 500.0,
    }


def _haversine_np(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    r = 6371.0
    dlat = np.radians(lat2 - lat1) * 0.5
    dlon = np.radians(lon2 - lon1) * 0.5
    a = np.sin(dlat) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def inject_synthetic_anomalies(
    t: pl.DataFrame,
    seed: int = 42,
    rate: float = 0.01,
    train_stats: dict[str, float] | None = None,
    max_gap_hours: float = 48.0,
    geo_box: dict[str, float] | None = None,
    alpha: float = 1.0,
) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    """Доменно-валидный независимый генератор 5 классов аномалий с 2 уровнями выраженности
    (moderate / strong). Все значения строго внутри домена конфигурации (gap_sec <= max_gap_hours*3600,
    координаты внутри geo_box, rarity в (0, 1]), зависимые признаки пересчитываются согласованно.

    anomaly_class:
      0 = норма
      1 = fast_jump (большое перемещение внутри Шанхая за короткий интервал)
      2 = unusual_gap (длинный, но допустимый интервал <= max_gap_hours)
      3 = rare_route (редкий маршрут для активного пользователя)
      4 = unusual_hour (нетипичный час подключения для активного пользователя)
      5 = multivariate_combo (совместное умеренное отклонение по нескольким осям)
    """
    n = t.height
    if n == 0:
        return t.clone(), np.zeros(0, dtype=bool), np.zeros(0, dtype=np.int8)

    gb = geo_box or DEFAULT_GEO_BOX
    ts = train_stats or compute_train_domain_stats(t, max_gap_hours=max_gap_hours, geo_box=gb)
    max_gap_sec = min(float(max_gap_hours * 3600.0), float(ts["max_gap_sec"]))
    max_box_dist = float(ts["max_box_dist_km"])

    rng = np.random.default_rng(seed)
    n_classes = 5
    # Гарантируем хотя бы по 1 примеру на класс при достаточно большом n, если rate > 0
    n_syn = int(round(n * rate))
    if rate > 0 and n >= 10:
        n_syn = max(n_syn, min(n_classes, n // 2))
    n_syn = min(n_syn, n)
    if n_syn == 0:
        return t.clone(), np.zeros(n, dtype=bool), np.zeros(n, dtype=np.int8)

    all_idx = rng.choice(n, size=n_syn, replace=False)
    splits = np.array_split(all_idx, n_classes)

    is_synthetic = np.zeros(n, dtype=bool)
    anomaly_class = np.zeros(n, dtype=np.int8)

    dist = t["dist_km"].to_numpy().astype(np.float64).copy()
    gap = t["gap_sec"].to_numpy().astype(np.float64).copy()
    trar = t["transition_rarity"].to_numpy().astype(np.float64).copy()
    hrar = t["hour_rarity"].to_numpy().astype(np.float64).copy()
    has_coords = all(c in t.columns for c in ("lat", "lon", "prev_lat", "prev_lon"))
    if has_coords:
        lat = t["lat"].to_numpy().astype(np.float64).copy()
        lon = t["lon"].to_numpy().astype(np.float64).copy()
        prev_lat = t["prev_lat"].to_numpy().astype(np.float64)
        prev_lon = t["prev_lon"].to_numpy().astype(np.float64)

    # Вспомогательная функция мутации координат внутри geo_box с пересчётом Haversine
    def _mutate_coords_for_jump(idxs: np.ndarray, target_min_km: float, target_max_km: float) -> None:
        if len(idxs) == 0:
            return
        if has_coords:
            # Сдвигаем конечную точку внутри geo_box к противоположному краю города
            cand_lat = rng.uniform(gb["lat_min"] + 0.05, gb["lat_max"] - 0.05, size=len(idxs))
            cand_lon = rng.uniform(gb["lon_min"] + 0.05, gb["lon_max"] - 0.05, size=len(idxs))
            d_cand = _haversine_np(prev_lat[idxs], prev_lon[idxs], cand_lat, cand_lon)
            # Если случайная точка оказалась слишком близко, отражаем к дальнему углу geo_box
            too_close = d_cand < target_min_km
            if np.any(too_close):
                mid_lat = 0.5 * (gb["lat_min"] + gb["lat_max"])
                mid_lon = 0.5 * (gb["lon_min"] + gb["lon_max"])
                far_lat = np.where(
                    prev_lat[idxs[too_close]] < mid_lat,
                    rng.uniform(mid_lat + 0.15, gb["lat_max"] - 0.02, size=int(too_close.sum())),
                    rng.uniform(gb["lat_min"] + 0.02, mid_lat - 0.15, size=int(too_close.sum())),
                )
                far_lon = np.where(
                    prev_lon[idxs[too_close]] < mid_lon,
                    rng.uniform(mid_lon + 0.15, gb["lon_max"] - 0.02, size=int(too_close.sum())),
                    rng.uniform(gb["lon_min"] + 0.02, mid_lon - 0.15, size=int(too_close.sum())),
                )
                cand_lat[too_close] = far_lat
                cand_lon[too_close] = far_lon
                d_cand = _haversine_np(prev_lat[idxs], prev_lon[idxs], cand_lat, cand_lon)
            lat[idxs] = cand_lat
            lon[idxs] = cand_lon
            dist[idxs] = np.clip(d_cand, 0.0, max_box_dist)
        else:
            dist[idxs] = rng.uniform(target_min_km, min(target_max_km, max_box_dist), size=len(idxs))

    for cls_id, idxs in enumerate(splits, start=1):
        if len(idxs) == 0:
            continue
        is_synthetic[idxs] = True
        anomaly_class[idxs] = cls_id
        # 50% умеренные (moderate), 50% выраженные (strong)
        half = len(idxs) // 2
        mod_idx, str_idx = idxs[:half], idxs[half:]

        if cls_id == 1:
            # fast_jump: большое перемещение в пределах Шанхая за короткий интервал
            d_lo = max(15.0, ts["tr_dist_p95"])
            d_hi = min(max_box_dist * 0.85, max(55.0, ts["tr_dist_p98"] * 2.0))
            _mutate_coords_for_jump(mod_idx, d_lo, min(d_hi, 45.0))
            _mutate_coords_for_jump(str_idx, min(d_hi * 0.65, 45.0), d_hi)
            gap[mod_idx] = rng.uniform(120.0, 420.0, size=len(mod_idx))
            gap[str_idx] = rng.uniform(60.0, 180.0, size=len(str_idx))
        elif cls_id == 2:
            # unusual_gap: длинный интервал СТРОГО в пределах (0, max_gap_hours * 3600]
            hi_cap = max_gap_sec - 60.0
            lo_mod = min(max(ts["tr_gap_p95"], max_gap_sec * 0.55), hi_cap - 3600.0)
            lo_str = min(max_gap_sec * 0.80, hi_cap - 600.0)
            gap[mod_idx] = rng.uniform(max(60.0, lo_mod), max(120.0, lo_str), size=len(mod_idx))
            gap[str_idx] = rng.uniform(max(120.0, lo_str), max(180.0, hi_cap), size=len(str_idx))
        elif cls_id == 3:
            # rare_route: впервые наблюдаемый маршрут у активного пользователя (1 / (N_hist + alpha))
            n_mod = rng.uniform(max(30.0, ts["tr_user_cnt_p75"]), max(120.0, ts["tr_user_cnt_p95"]), size=len(mod_idx))
            n_str = rng.uniform(max(200.0, ts["tr_user_cnt_p95"]), max(800.0, ts["tr_user_cnt_p95"] * 3.0), size=len(str_idx))
            trar[mod_idx] = np.clip(1.0 / (n_mod + alpha), 1e-5, 0.5)
            trar[str_idx] = np.clip(1.0 / (n_str + alpha), 1e-5, 0.5)
            # Редкий маршрут предполагает реальное перемещение (не стояние на месте)
            _mutate_coords_for_jump(mod_idx, 3.0, 18.0)
            _mutate_coords_for_jump(str_idx, 6.0, 30.0)
        elif cls_id == 4:
            # unusual_hour: нетипичный час активности у активного пользователя
            n_mod = rng.uniform(max(40.0, ts["tr_user_cnt_p75"]), max(150.0, ts["tr_user_cnt_p95"]), size=len(mod_idx))
            n_str = rng.uniform(max(250.0, ts["tr_user_cnt_p95"]), max(1000.0, ts["tr_user_cnt_p95"] * 3.0), size=len(str_idx))
            hrar[mod_idx] = np.clip(1.0 / (n_mod + alpha), 1e-5, 0.5)
            hrar[str_idx] = np.clip(1.0 / (n_str + alpha), 1e-5, 0.5)
        elif cls_id == 5:
            # multivariate_combo: совместное умеренное отклонение по расстоянию, скорости и редкости
            # (не калибруется по validation-порогам детекторов)
            _mutate_coords_for_jump(mod_idx, max(8.0, ts["tr_dist_p95"] * 0.6), max(16.0, ts["tr_dist_p95"] * 1.1))
            _mutate_coords_for_jump(str_idx, max(14.0, ts["tr_dist_p95"] * 0.9), max(28.0, ts["tr_dist_p98"] * 1.1))
            gap[mod_idx] = rng.uniform(180.0, 600.0, size=len(mod_idx))
            gap[str_idx] = rng.uniform(90.0, 300.0, size=len(str_idx))
            trar[mod_idx] = np.clip(rng.uniform(ts["tr_rar_p05"], max(ts["tr_rar_p10"], ts["tr_rar_p05"] * 2.0), size=len(mod_idx)), 1e-5, 0.5)
            trar[str_idx] = np.clip(rng.uniform(ts["tr_rar_p05"] * 0.4, max(ts["tr_rar_p05"], 0.01), size=len(str_idx)), 1e-5, 0.5)
            hrar[mod_idx] = np.clip(rng.uniform(ts["tr_hrar_p05"], max(ts["tr_hrar_p10"], ts["tr_hrar_p05"] * 2.0), size=len(mod_idx)), 1e-5, 0.5)
            hrar[str_idx] = np.clip(rng.uniform(ts["tr_hrar_p05"] * 0.4, max(ts["tr_hrar_p05"], 0.01), size=len(str_idx)), 1e-5, 0.5)

    # Строгое соблюдение доменных инвариантов
    gap = np.clip(gap, 1.0, max_gap_sec)
    dist = np.clip(dist, 0.0, max_box_dist)
    trar = np.clip(trar, 1e-6, 1.0)
    hrar = np.clip(hrar, 1e-6, 1.0)

    # Полный согласованный пересчёт производных признаков
    is_moved = (dist > 1.0).astype(np.int8)
    speed_raw = dist / (gap / 3600.0)
    speed_kmh = np.where((gap >= 60.0) & (speed_raw <= 1000.0), speed_raw, np.nan)
    log_dist = np.log1p(dist)
    log_gap = np.log1p(gap)

    updates = [
        pl.Series("dist_km", dist),
        pl.Series("gap_sec", gap),
        pl.Series("transition_rarity", trar),
        pl.Series("hour_rarity", hrar),
        pl.Series("is_moved", is_moved),
        pl.Series("speed_kmh", speed_kmh).fill_nan(None),
        pl.Series("log_dist", log_dist),
        pl.Series("log_gap", log_gap),
    ]
    if has_coords:
        updates.extend([pl.Series("lat", lat), pl.Series("lon", lon)])

    return t.with_columns(updates), is_synthetic, anomaly_class


# 7. Единая честная оценка (сопоставимые непрерывные скоры + бюджеты)
def evaluate_detector_metrics(
    y_true: np.ndarray,
    cls: np.ndarray,
    score: np.ndarray,
    alert: np.ndarray,
) -> dict[str, Any]:
    """Считает AP строго по непрерывному score, Precision/Recall/F1/alert_rate по alert
    и recall по каждому из 5 классов синтетических аномалий."""
    has_pos = bool(y_true.any())
    ap = float(average_precision_score(y_true, score)) if has_pos else 0.0
    prec = float(precision_score(y_true, alert, zero_division=0)) if has_pos else 0.0
    rec = float(recall_score(y_true, alert, zero_division=0)) if has_pos else 0.0
    f1 = float(f1_score(y_true, alert, zero_division=0)) if has_pos else 0.0
    per_class: dict[str, float] = {}
    for cid, cname in SYNTHETIC_CLASS_NAMES.items():
        mask = cls == cid
        per_class[cname] = float(alert[mask].mean()) if mask.any() else 0.0
    return {
        "AP": ap,
        "precision": prec,
        "recall": rec,
        "F1": f1,
        "alert_rate": float(alert.mean()) if len(alert) else 0.0,
        "n_alerts": int(alert.sum()),
        "per_class_recall": per_class,
    }


def evaluate_equal_k_budget(
    y_true: np.ndarray,
    cls: np.ndarray,
    score: np.ndarray,
    budget: float,
) -> dict[str, Any]:
    """Оценка Precision@K, Recall@K, F1@K при строго одинаковом числе предупреждений K
    для всех сравниваемых детекторов (top-K по непрерывному score)."""
    n = len(score)
    if n == 0:
        return evaluate_detector_metrics(y_true, cls, score, np.zeros(0, dtype=bool))
    k = max(1, min(n, int(round(n * budget))))
    # Детерминированный выбор ровно K наибольших значений score
    order = np.argsort(-score, kind="mergesort")
    alert = np.zeros(n, dtype=bool)
    alert[order[:k]] = True
    res = evaluate_detector_metrics(y_true, cls, score, alert)
    res["k"] = int(k)
    return res


def _atomic_write_csv(df: pd.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


# 8. Основной запуск
def run(
    config_path: str,
    sessions_path: str | None = None,
    out_dir: str | None = None,
) -> dict[str, Any]:
    cfg = load_config(config_path)
    an = cfg.get("anomalies", {})
    seed = int(cfg.get("seed", 42))
    sessions_path = sessions_path or f"{cfg['paths']['data_dir']}/sessions.parquet"
    out_dir = out_dir or cfg.get("paths", {}).get("anomalies_out_dir", "results_anomalies")
    os.makedirs(out_dir, exist_ok=True)

    features = an.get("features") or list(DEFAULT_FEATURES)
    october_split = an.get("october_split", "validation")
    alert_budget = float(an.get("alert_budget", 0.01))
    max_gap_hours = float(an.get("max_gap_hours", 48.0))
    alpha = float(an.get("transition_alpha", 1.0))
    geo_box = cfg.get("data_preparation", {}).get("geo_box", DEFAULT_GEO_BOX)
    n_estimators = int(an.get("n_estimators", 100))
    max_samples = an.get("max_samples", 2048)
    budgets = [float(b) for b in an.get("eval_budgets", DEFAULT_BUDGETS)]
    syn_seeds = [int(s) for s in an.get("synthetic_seeds", DEFAULT_SYNTHETIC_SEEDS)]
    syn_rate = float(an.get("synthetic_rate", 0.01))
    run_sensitivity = bool(an.get("run_sensitivity", True))

    s = pl.read_parquet(sessions_path)
    data_dir = Path(cfg["paths"]["data_dir"])
    sess_dir = Path(sessions_path).resolve().parent
    gap_intervals = load_gap_intervals(data_dir=sess_dir)
    if not gap_intervals and sess_dir != data_dir.resolve():
        gap_intervals = load_gap_intervals(data_dir=data_dir)
    transitions_no_gap_check = build_transitions(s, max_gap_hours=max_gap_hours, gap_intervals=None)
    transitions = build_transitions(s, max_gap_hours=max_gap_hours, gap_intervals=gap_intervals)
    n_dropped_crossing_gap = int(transitions_no_gap_check.height - transitions.height)
    del transitions_no_gap_check
    transitions = add_transition_features(transitions, alpha=alpha)

    train_tr = transitions.filter(pl.col("split") == "train")
    oct_tr = transitions.filter(pl.col("split") == october_split)

    # 1. Baseline: бинарное квантильное правило (по октябрю) + непрерывный score (ECDF по train)
    baseline_thr = compute_baseline_thresholds(transitions, q=0.99, october_split=october_split)
    transitions = baseline_rule_anomaly(transitions, thresholds=baseline_thr)
    rule_ref = fit_rule_score_reference(train_tr, seed=seed)
    rule_scores_all = compute_rule_continuous_score(transitions, rule_ref)
    transitions = transitions.with_columns(pl.Series("rule_score", rule_scores_all))

    # Калибровка порогов rule_score на validation (октябрь) для бюджетов
    rule_scores_oct = transitions.filter(pl.col("split") == october_split)["rule_score"].to_numpy()
    rule_budget_thrs = {b: float(np.quantile(rule_scores_oct, 1.0 - b)) for b in budgets}
    rule_thr_work = rule_budget_thrs.get(
        alert_budget, float(np.quantile(rule_scores_oct, 1.0 - alert_budget))
    )
    transitions = transitions.with_columns(
        (pl.col("rule_score") > rule_thr_work).alias("rule_alert_budget")
    )

    # 2. Опциональная проверка чувствительности Isolation Forest СТРОГО на validation
    train_stats = compute_train_domain_stats(train_tr, max_gap_hours=max_gap_hours, geo_box=geo_box)
    sensitivity_rows: list[dict[str, Any]] = []
    chosen_if_params = {"n_estimators": n_estimators, "max_samples": max_samples}
    if run_sensitivity and oct_tr.height >= 200 and train_tr.height >= 500:
        syn_val_ref, y_val_ref, cls_val_ref = inject_synthetic_anomalies(
            oct_tr,
            seed=seed,
            rate=syn_rate,
            train_stats=train_stats,
            max_gap_hours=max_gap_hours,
            geo_box=geo_box,
            alpha=alpha,
        )
        x_val_syn = _prepare_if_matrix(syn_val_ref, features)
        x_oct_clean = _prepare_if_matrix(oct_tr, features)
        x_tr_np = _prepare_if_matrix(train_tr, features)
        # Ограниченная обоснованная сетка (без перебора по тесту!)
        grid_candidates = [
            (50, 256, "auto"),
            (100, 256, "auto"),
            (100, 2048, "auto"),
            (100, 8192, "auto"),
            (100, 2048, 0.01),
        ]
        best_val_ap = -1.0
        for ne, ms, cont in grid_candidates:
            t_s = time.time()
            eff_ms = min(ms, train_tr.height)
            cand_iso = IsolationForest(
                n_estimators=ne,
                max_samples=eff_ms,
                contamination=cont,
                random_state=seed,
                n_jobs=-1,
            ).fit(x_tr_np)
            sc_clean = -cand_iso.score_samples(x_oct_clean)
            thr_1pct = float(np.quantile(sc_clean, 1.0 - alert_budget))
            sc_syn = -cand_iso.score_samples(x_val_syn)
            res = evaluate_detector_metrics(y_val_ref, cls_val_ref, sc_syn, sc_syn > thr_1pct)
            sensitivity_rows.append(
                {
                    "n_estimators": ne,
                    "max_samples": eff_ms,
                    "contamination": str(cont),
                    "val_AP": round(res["AP"], 6),
                    "val_precision_1pct": round(res["precision"], 6),
                    "val_recall_1pct": round(res["recall"], 6),
                    "val_F1_1pct": round(res["F1"], 6),
                    "fit_seconds": round(time.time() - t_s, 2),
                }
            )
            if cont == "auto" and res["AP"] > best_val_ap:
                best_val_ap = res["AP"]
                chosen_if_params = {"n_estimators": ne, "max_samples": eff_ms}

    # 3. Финальное обучение Isolation Forest с выбранными на validation параметрами
    t0 = time.time()
    transitions, iso_model, threshold = run_isolation_forest(
        transitions,
        features=features,
        october_split=october_split,
        alert_budget=alert_budget,
        n_estimators=int(chosen_if_params["n_estimators"]),
        max_samples=chosen_if_params["max_samples"],
        seed=seed,
    )
    train_sec = time.time() - t0
    joblib.dump(iso_model, os.path.join(out_dir, "isolation_forest.pkl"))

    iso_scores_oct = transitions.filter(pl.col("split") == october_split)["iso_score"].to_numpy()
    iso_budget_thrs = {b: float(np.quantile(iso_scores_oct, 1.0 - b)) for b in budgets}

    # 4. reason_code
    transitions = assign_reason_code(
        transitions,
        october_split=october_split,
        q=an.get("reason_quantiles"),
    )

    # 5. Многосидовая оценка на доменно-валидном бенчмарке (validation + test)
    # Отдельно фиксируем: (а) рабочие пороги, откалиброванные на октябре;
    # (б) фиксированные октябрьские бюджеты; (в) строго одинаковое число алертов K (top-K).
    syn_rows: list[dict[str, Any]] = []
    budget_summary_oct: dict[str, Any] = {}
    budget_summary_equal_k: dict[str, Any] = {}
    per_class_summary: dict[str, Any] = {}
    stability_summary: dict[str, Any] = {}

    for split_name in ("validation", "test"):
        part = transitions.filter(pl.col("split") == split_name)
        if part.height == 0:
            continue

        seed_runs: dict[str, list[dict[str, Any]]] = {"rule": [], "isolation_forest": []}
        budget_runs_oct: dict[str, dict[float, list[dict[str, Any]]]] = {
            "rule": {b: [] for b in budgets},
            "isolation_forest": {b: [] for b in budgets},
        }
        budget_runs_eqk: dict[str, dict[float, list[dict[str, Any]]]] = {
            "rule": {b: [] for b in budgets},
            "isolation_forest": {b: [] for b in budgets},
        }

        for s_idx, s_val in enumerate(syn_seeds):
            syn, y, cls = inject_synthetic_anomalies(
                part,
                seed=s_val,
                rate=syn_rate,
                train_stats=train_stats,
                max_gap_hours=max_gap_hours,
                geo_box=geo_box,
                alpha=alpha,
            )
            syn = baseline_rule_anomaly(syn, thresholds=baseline_thr)
            sc_rule = compute_rule_continuous_score(syn, rule_ref)
            pred_rule_work = syn["is_alert_rule"].to_numpy()

            x_syn = _prepare_if_matrix(syn, features)
            sc_if = -iso_model.score_samples(x_syn)
            pred_if_work = sc_if > threshold

            m_rule = evaluate_detector_metrics(y, cls, sc_rule, pred_rule_work)
            m_if = evaluate_detector_metrics(y, cls, sc_if, pred_if_work)
            seed_runs["rule"].append(m_rule)
            seed_runs["isolation_forest"].append(m_if)

            for b in budgets:
                budget_runs_oct["rule"][b].append(
                    evaluate_detector_metrics(y, cls, sc_rule, sc_rule > rule_budget_thrs[b])
                )
                budget_runs_oct["isolation_forest"][b].append(
                    evaluate_detector_metrics(y, cls, sc_if, sc_if > iso_budget_thrs[b])
                )
                budget_runs_eqk["rule"][b].append(
                    evaluate_equal_k_budget(y, cls, sc_rule, b)
                )
                budget_runs_eqk["isolation_forest"][b].append(
                    evaluate_equal_k_budget(y, cls, sc_if, b)
                )

            # Односидовые результаты (главный seed = первый в списке)
            if s_idx == 0:
                for model_name, metrics_dict in (("rule", m_rule), ("isolation_forest", m_if)):
                    for m_key in ("AP", "precision", "recall", "F1", "alert_rate"):
                        syn_rows.append(
                            {
                                "task": "anomalies",
                                "split": split_name,
                                "scenario": "synthetic_seed42",
                                "model": model_name,
                                "metric": m_key,
                                "value": float(metrics_dict[m_key]),
                                "n_evaluable": int(len(y)),
                                "n_total": int(len(y)),
                                "seed": s_val,
                                "train_seconds": round(train_sec, 4),
                                "inference_seconds": 0.0,
                            }
                        )
                    for cname, crec in metrics_dict["per_class_recall"].items():
                        cid = [k for k, v in SYNTHETIC_CLASS_NAMES.items() if v == cname][0]
                        syn_rows.append(
                            {
                                "task": "anomalies",
                                "split": split_name,
                                "scenario": "synthetic_seed42",
                                "model": model_name,
                                "metric": f"recall_{cname}",
                                "value": float(crec),
                                "n_evaluable": int((cls == cid).sum()),
                                "n_total": int(len(y)),
                                "seed": s_val,
                                "train_seconds": round(train_sec, 4),
                                "inference_seconds": 0.0,
                            }
                        )

        # Агрегация mean ± std по всем seed (отдельно от односидовых значений)
        stability_summary[split_name] = {}
        per_class_summary[split_name] = {}
        budget_summary_oct[split_name] = {}
        budget_summary_equal_k[split_name] = {}
        for mname in ("rule", "isolation_forest"):
            runs_m = seed_runs[mname]
            stability_summary[split_name][mname] = {
                k: {
                    "mean": round(float(np.mean([r[k] for r in runs_m])), 6),
                    "std": round(float(np.std([r[k] for r in runs_m])), 6),
                }
                for k in ("AP", "precision", "recall", "F1", "alert_rate")
            }
            for k in ("AP", "precision", "recall", "F1", "alert_rate"):
                syn_rows.append(
                    {
                        "task": "anomalies",
                        "split": split_name,
                        "scenario": f"synthetic_mean_{len(syn_seeds)}seeds",
                        "model": mname,
                        "metric": k,
                        "value": float(np.mean([r[k] for r in runs_m])),
                        "n_evaluable": int(part.height),
                        "n_total": int(part.height),
                        "seed": seed,
                        "train_seconds": round(train_sec, 4),
                        "inference_seconds": 0.0,
                    }
                )
            per_class_summary[split_name][mname] = {
                cname: {
                    "mean": round(float(np.mean([r["per_class_recall"][cname] for r in runs_m])), 6),
                    "std": round(float(np.std([r["per_class_recall"][cname] for r in runs_m])), 6),
                }
                for cname in SYNTHETIC_CLASS_NAMES.values()
            }
            budget_summary_oct[split_name][mname] = {}
            budget_summary_equal_k[split_name][mname] = {}
            for b in budgets:
                br_oct = budget_runs_oct[mname][b]
                budget_summary_oct[split_name][mname][f"{b*100:.1f}%"] = {
                    k: round(float(np.mean([r[k] for r in br_oct])), 6)
                    for k in ("AP", "precision", "recall", "F1", "alert_rate", "n_alerts")
                }
                for m_key in ("precision", "recall", "F1", "alert_rate"):
                    syn_rows.append(
                        {
                            "task": "anomalies",
                            "split": split_name,
                            "scenario": f"synthetic_oct_thr_{b*100:.1f}pct_{len(syn_seeds)}seeds",
                            "model": mname,
                            "metric": m_key,
                            "value": float(np.mean([r[m_key] for r in br_oct])),
                            "n_evaluable": int(part.height),
                            "n_total": int(part.height),
                            "seed": seed,
                            "train_seconds": round(train_sec, 4),
                            "inference_seconds": 0.0,
                        }
                    )

                br_eqk = budget_runs_eqk[mname][b]
                budget_summary_equal_k[split_name][mname][f"{b*100:.1f}%"] = {
                    "k": int(br_eqk[0].get("k", 0)),
                    "AP": round(float(np.mean([r["AP"] for r in br_eqk])), 6),
                    "precision_at_k": round(float(np.mean([r["precision"] for r in br_eqk])), 6),
                    "recall_at_k": round(float(np.mean([r["recall"] for r in br_eqk])), 6),
                    "F1_at_k": round(float(np.mean([r["F1"] for r in br_eqk])), 6),
                    "alert_rate": round(float(np.mean([r["alert_rate"] for r in br_eqk])), 6),
                    "n_alerts": round(float(np.mean([r["n_alerts"] for r in br_eqk])), 1),
                }
                for m_key, csv_name in (
                    ("precision", "precision@k"),
                    ("recall", "recall@k"),
                    ("F1", "F1@k"),
                ):
                    syn_rows.append(
                        {
                            "task": "anomalies",
                            "split": split_name,
                            "scenario": f"synthetic_equal_k_{b*100:.1f}pct_{len(syn_seeds)}seeds",
                            "model": mname,
                            "metric": csv_name,
                            "value": float(np.mean([r[m_key] for r in br_eqk])),
                            "n_evaluable": int(part.height),
                            "n_total": int(part.height),
                            "seed": seed,
                            "train_seconds": round(train_sec, 4),
                            "inference_seconds": 0.0,
                        }
                    )

    # Выбор основного детектора СТРОГО по validation (средний AP по всем сидам на октябре)
    val_stab = stability_summary.get("validation", {})
    val_ap_rule = val_stab.get("rule", {}).get("AP", {}).get("mean", 0.0)
    val_ap_if = val_stab.get("isolation_forest", {}).get("AP", {}).get("mean", 0.0)
    primary_detector = "rule" if val_ap_rule >= val_ap_if else "isolation_forest"

    # 6. Выгрузка anomalies.parquet — anomaly_score и is_alert согласованы с primary_detector
    primary_score_col = "rule_score" if primary_detector == "rule" else "iso_score"
    primary_alert_col = "rule_alert_budget" if primary_detector == "rule" else "iso_alert"
    out = transitions.select(
        [
            "user_id",
            "session_id",
            pl.col("start_ts").alias("event_ts"),
            pl.col(primary_score_col).alias("anomaly_score"),
            pl.col(primary_alert_col).alias("is_alert"),
            pl.col("rule_score").alias("rule_score"),
            pl.col("iso_score").alias("iso_score"),
            pl.col("is_alert_rule").alias("is_alert_rule"),
            pl.col("rule_alert_budget").alias("rule_alert_budget"),
            pl.col("iso_alert").alias("iso_alert"),
            "reason_code",
            "dist_km",
            "gap_sec",
            "speed_kmh",
            "transition_rarity",
            "hour_rarity",
            "log_dist",
            "log_gap",
            "split",
        ]
    )
    out_path = os.path.join(out_dir, "anomalies.parquet")
    out.write_parquet(out_path)

    # 7. Observed-метрики (рабочие пороги + бюджет 1% по октябрю)
    observed_rows: list[dict[str, Any]] = []
    for split_name in ("validation", "test"):
        part = out.filter(pl.col("split") == split_name)
        if part.height == 0:
            continue
        for model_name, col in (
            ("rule", "is_alert_rule"),
            ("rule_budget_1pct", "rule_alert_budget"),
            ("isolation_forest", "iso_alert"),
        ):
            observed_rows.append(
                {
                    "task": "anomalies",
                    "split": split_name,
                    "scenario": "observed",
                    "model": model_name,
                    "metric": "alert_rate",
                    "value": float(part[col].mean()),
                    "n_evaluable": int(part.height),
                    "n_total": int(part.height),
                    "seed": seed,
                    "train_seconds": round(train_sec, 4),
                    "inference_seconds": 0.0,
                }
            )
            observed_rows.append(
                {
                    "task": "anomalies",
                    "split": split_name,
                    "scenario": "observed",
                    "model": model_name,
                    "metric": "n_alerts",
                    "value": float(part[col].sum()),
                    "n_evaluable": int(part.height),
                    "n_total": int(part.height),
                    "seed": seed,
                    "train_seconds": round(train_sec, 4),
                    "inference_seconds": 0.0,
                }
            )
    observed_rows.append(
        {
            "task": "anomalies",
            "split": october_split,
            "scenario": "observed",
            "model": "isolation_forest",
            "metric": "threshold",
            "value": float(threshold),
            "n_evaluable": int(oct_tr.height),
            "n_total": int(transitions.height),
            "seed": seed,
            "train_seconds": round(train_sec, 4),
            "inference_seconds": 0.0,
        }
    )

    # 8. Атомарная запись metrics.csv (не перезаписываем results_duration/metrics.csv)
    all_rows = pd.DataFrame(syn_rows + observed_rows)
    local_metrics_path = os.path.join(out_dir, "metrics.csv")
    _atomic_write_csv(all_rows, local_metrics_path)

    metrics_path = cfg["paths"].get("metrics_csv", "metrics.csv")
    norm_metrics = os.path.normpath(metrics_path).replace("\\", "/")
    if norm_metrics.endswith("results_duration/metrics.csv"):
        metrics_path = "metrics.csv"
    if os.path.abspath(metrics_path) != os.path.abspath(local_metrics_path):
        if os.path.exists(metrics_path):
            old = pd.read_csv(metrics_path)
            old = old[old["task"] != "anomalies"]
            merged = pd.concat([old, all_rows], ignore_index=True)
        else:
            merged = all_rows
        _atomic_write_csv(merged, metrics_path)

    # 9. Манифест (с полным отчётом по сидам, фиксированным порогам, equal-K и чувствительности IF)
    val_ = transitions.filter(pl.col("split") == october_split)
    test_ = transitions.filter(pl.col("split") == "test")
    norm_out_dir = Path(out_dir).as_posix()
    manifest = {
        "module": "anomalies",
        "benchmark_version": "v2_domain_valid_non_circular",
        "primary_detector_by_val_ap": primary_detector,
        "primary_detector": primary_detector,
        "primary_score_column": primary_score_col,
        "primary_alert_column": primary_alert_col,
        "n_transitions": int(transitions.height),
        "n_transitions_by_split": {
            str(r["split"]): int(r["len"])
            for r in transitions.group_by("split").len().sort("split").to_dicts()
        },
        "n_transitions_dropped_crossing_gap": n_dropped_crossing_gap,
        "gap_intervals_applied": [
            {"start": gs.isoformat(), "end": ge.isoformat()} for gs, ge in gap_intervals
        ],
        "max_gap_hours": max_gap_hours,
        "threshold_october_q99": threshold,
        "rule_threshold_october_budget": rule_thr_work,
        "rule_budget_thresholds_october": {f"{b*100:.1f}%": v for b, v in rule_budget_thrs.items()},
        "if_budget_thresholds_october": {f"{b*100:.1f}%": v for b, v in iso_budget_thrs.items()},
        "alert_rate_rule_val": float(val_["is_alert_rule"].mean()) if val_.height else None,
        "alert_rate_rule_budget_val": float(val_["rule_alert_budget"].mean()) if val_.height else None,
        "alert_rate_if_val": float(val_["iso_alert"].mean()) if val_.height else None,
        "alert_rate_rule_test": float(test_["is_alert_rule"].mean()) if test_.height else None,
        "alert_rate_rule_budget_test": float(test_["rule_alert_budget"].mean()) if test_.height else None,
        "alert_rate_if_test": float(test_["iso_alert"].mean()) if test_.height else None,
        "n_alerts_rule_test": int(test_["is_alert_rule"].sum()) if test_.height else 0,
        "n_alerts_rule_budget_test": int(test_["rule_alert_budget"].sum()) if test_.height else 0,
        "n_alerts_if_test": int(test_["iso_alert"].sum()) if test_.height else 0,
        "n_both_test": int((test_["is_alert_rule"] & test_["iso_alert"]).sum()) if test_.height else 0,
        "n_both_budget_test": int((test_["rule_alert_budget"] & test_["iso_alert"]).sum()) if test_.height else 0,
        "features_if": features,
        "if_nan_handling": "nan_to_num(nan=0.0, posinf=1000.0, neginf=0.0)",
        "n_estimators": int(chosen_if_params["n_estimators"]),
        "max_samples": chosen_if_params["max_samples"],
        "synthetic_seeds": syn_seeds,
        "synthetic_rate": syn_rate,
        "stability_mean_std": stability_summary,
        "per_class_recall_mean_std": per_class_summary,
        "budget_comparison": budget_summary_oct,
        "budget_comparison_fixed_oct_threshold": budget_summary_oct,
        "budget_comparison_equal_k": budget_summary_equal_k,
        "if_sensitivity_validation": sensitivity_rows,
        "train_seconds": round(train_sec, 2),
        "artifacts": [f"{norm_out_dir}/anomalies.parquet", f"{norm_out_dir}/isolation_forest.pkl"],
    }
    with open(os.path.join(out_dir, "run_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--sessions", default=None)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    run(args.config, args.sessions, args.out_dir)
    from src.sync_reports import after_module

    after_module("anomalies", args)


if __name__ == "__main__":
    main()

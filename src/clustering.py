"""src/clustering.py — Участник 4. Кластеризация профилей пользователей.

Запуск:
    python -m src.clustering --config configs/default.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any
import datetime as dt
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import polars as pl
import yaml
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import RobustScaler

# 1. Построение профилей
def build_profiles(
    sessions: pl.DataFrame,
    as_of_ts: pl.datetime,
    window_days: int = 28,
    min_sessions: int = 4,
) -> pl.DataFrame:
    """Строит 28-дневные поведенческие профили. Причинность:
    счётчики — по start_ts < as_of_ts, длительности — по end_ts < as_of_ts.
    """
    lo = as_of_ts - pl.duration(days=window_days)
    hist = sessions.filter(
        (pl.col("start_ts") >= lo) & (pl.col("start_ts") < as_of_ts)
    )
    completed = hist.filter(pl.col("end_ts") < as_of_ts)

    return hist.group_by("user_id").agg([
        # объём
        pl.len().alias("n_sessions"),
        pl.col("start_ts").dt.date().n_unique().alias("active_days"),
        pl.col("tower_id").n_unique().alias("n_towers"),
        # время
        (pl.col("start_ts").dt.hour().is_between(0, 5).cast(pl.Float64))
            .mean().alias("night_share"),
        (pl.col("start_ts").dt.weekday() >= 5).cast(pl.Float64)
            .mean().alias("weekend_share"),
        # диагностика качества (в кластеризацию НЕ идёт)
        pl.col("zero_duration").cast(pl.Float64).mean().alias("zero_share"),
        pl.col("missing_coords").cast(pl.Float64).mean()
            .alias("missing_coords_share"),
        pl.col("overlap_prior").cast(pl.Float64).mean().alias("overlap_share"),
    ]).join(
        completed.group_by("user_id").agg([
            pl.col("duration_sec").median().alias("med_duration"),
            pl.col("duration_sec").quantile(0.9).alias("p90_duration"),
            (pl.col("duration_sec") >= 9000).cast(pl.Float64).mean()
                .alias("long_session_share"),
        ]), on="user_id", how="left"
    ).with_columns(
        (pl.col("n_sessions") / pl.col("active_days")).alias("sessions_per_day"),
        (pl.col("n_sessions") >= min_sessions).alias("history_sufficient"),
    )

# 2. Подготовка матрицы (log1p + RobustScaler)
def prepare_matrix(
    df: pl.DataFrame,
    features: list[str],
    skewed: list[str],
    scaler: RobustScaler | None = None,
) -> tuple[np.ndarray, pd.DataFrame, RobustScaler]:
    """NaN должны быть отфильтрованы до вызова (drop_nulls)."""
    Xdf = df.select(features).to_pandas()
    assert Xdf.isna().sum().sum() == 0, "NaN в матрице — отфильтруйте drop_nulls"

    for c in skewed:
        if c in Xdf.columns:
            Xdf[c] = np.log1p(Xdf[c].clip(lower=0))

    if scaler is None:
        scaler = RobustScaler().fit(Xdf.to_numpy())
    return scaler.transform(Xdf.to_numpy()), Xdf, scaler

# 3. Вспомогательные функции
def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def load_train_profiles(
    s: pl.DataFrame,
    snapshot_dates: list[str],
    tz: str,
    window_days: int,
    min_sessions: int,
    features: list[str],
) -> pl.DataFrame:
    """Собирает train-профили с нескольких срезов."""
    profiles = []
    for d_str in snapshot_dates:
        d = dt.datetime.fromisoformat(d_str).replace(tzinfo=ZoneInfo(tz))
        p = build_profiles(s, as_of_ts=d, window_days=window_days,
                           min_sessions=min_sessions)
        p = p.filter(pl.col("history_sufficient")).drop_nulls(subset=features)
        profiles.append(p)
    return pl.concat(profiles)

# 4. Верификация и метрики
def verify_clustering_artifacts(out_dir: str, cfg_path: str) -> list[str]:
    cfg = load_config(cfg_path)
    cc = cfg["clustering"]
    expected_cols = ["user_id", "as_of_ts", "cluster_id"] + cc["diag_features"]

    issues = []
    path = os.path.join(out_dir, "clusters.parquet")
    if not os.path.exists(path):
        return [f"missing: {path}"]
    df = pl.read_parquet(path)
    missing = set(expected_cols) - set(df.columns)
    if missing:
        issues.append(f"missing columns: {sorted(missing)}")
    if df.filter(pl.col("cluster_id") < -1).height > 0:
        issues.append("invalid cluster_id < -1")
    if not os.path.exists(os.path.join(out_dir, "run_manifest.json")):
        issues.append("missing run_manifest.json")
    return issues

def upsert_metrics(csv_path: str, new_rows: list[dict]) -> int:
    cols = ["task", "split", "scenario", "model", "metric", "value",
            "n_evaluable", "n_total", "seed", "train_seconds", "inference_seconds"]
    new = pd.DataFrame(new_rows, columns=cols)
    if os.path.exists(csv_path):
        old = pd.read_csv(csv_path)
        keys = new[["task", "split", "scenario", "model", "metric"]].drop_duplicates()
        old = old.merge(keys, on=["task", "split", "scenario", "model", "metric"],
                        how="left", indicator=True)
        old = old[old["_merge"] == "left_only"].drop(columns=["_merge"])
    else:
        old = pd.DataFrame(columns=cols)
    out = pd.concat([old, new], ignore_index=True)
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    tmp = csv_path + ".tmp"
    out.to_csv(tmp, index=False)
    os.replace(tmp, csv_path)
    return len(out)

# 5. Основной запуск
def run(config_path: str | Path, sessions_path: str | None = None,
        out_dir: str | None = None) -> dict[str, Any]:
    t0 = time.time()
    cfg = load_config(config_path)
    cc = cfg["clustering"]
    tz = cfg["timezone"]
    paths = cfg.get("paths", {})

    features = cc["features"]
    diag_features = cc["diag_features"]
    skewed = cc["skewed"]
    best_k = int(cc["best_k"])
    seed = int(cc["seed"])
    n_init = int(cc.get("kmeans_n_init", 50))
    window_days = int(cc["window_days"])
    min_sessions = int(cc["min_sessions"])

    sessions_path = sessions_path or f"{paths.get('data_dir', 'data')}/sessions.parquet"
    out_dir = out_dir or "results_clustering"
    metrics_csv = paths.get("metrics_csv", "results_duration/metrics.csv")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Данные
    s = pl.read_parquet(sessions_path)
    as_of = dt.datetime.fromisoformat(cc["as_of_ts"]).replace(tzinfo=ZoneInfo(tz))

    # 2. Train-профили и матрица
    train_profiles = load_train_profiles(
        s, cc["train_snapshots"], tz, window_days, min_sessions, features
    )
    print(f"[clustering] train_profiles: {train_profiles.height}")

    X_train, _, scaler_train = prepare_matrix(train_profiles, features, skewed)

    # 3. Финальная модель
    km_final = KMeans(n_clusters=best_k, n_init=n_init, random_state=seed)
    km_final.fit(X_train)
    sil = silhouette_score(X_train, km_final.labels_)
    db = davies_bouldin_score(X_train, km_final.labels_)
    print(f"[clustering] K={best_k}, silhouette={sil:.3f}, DB={db:.3f}")

    # 4. Применение ко ВСЕМ пользователям на as_of
    p_all = build_profiles(s, as_of_ts=as_of, window_days=window_days,
                           min_sessions=min_sessions)
    valid_mask = (
        pl.col("history_sufficient")
        & pl.all_horizontal([pl.col(c).is_not_null() for c in features])
    )
    p_valid = p_all.filter(valid_mask).drop_nulls(subset=features)
    p_invalid = p_all.filter(~valid_mask)

    # 4a. Валидные (кластеризованы) + метрики на октябре
    if p_valid.height > 0:
        X_valid, _, _ = prepare_matrix(p_valid, features, skewed,
                                       scaler=scaler_train)
        labels = km_final.predict(X_valid)
        out_valid = p_valid.with_columns([
            pl.Series("cluster_id", labels),
            pl.lit(None).cast(pl.String).alias("exclusion_reason"),
        ]).select(["user_id", "cluster_id", "exclusion_reason"] + diag_features)

        # ← НОВОЕ: метрики на итоговой кластеризации (октябрь, holdout)
        sil_valid = silhouette_score(X_valid, labels)
        db_valid = davies_bouldin_score(X_valid, labels)
        print(f"[clustering] valid (October): silhouette={sil_valid:.4f}, DB={db_valid:.4f}")
    else:
        sil_valid, db_valid = None, None
        out_valid = p_valid.with_columns([
            pl.lit(None).cast(pl.Int32).alias("cluster_id"),
            pl.lit(None).cast(pl.String).alias("exclusion_reason"),
        ]).select(["user_id", "cluster_id", "exclusion_reason"] + diag_features)

    # 4b. Недостаточная история (-1)
    out_invalid = p_invalid.with_columns([
        pl.lit(-1).cast(pl.Int32).alias("cluster_id"),
        pl.lit("insufficient_history").alias("exclusion_reason"),
    ]).select(["user_id", "cluster_id", "exclusion_reason"] + diag_features)

    # 4c. Неактивные (нет сессий) — -1 + нули
    all_users = s.select("user_id").unique()
    inactive_users = (
        all_users
        .join(p_all.select("user_id"), on="user_id", how="anti")
        .with_columns([
            pl.lit(-1).cast(pl.Int32).alias("cluster_id"),
            pl.lit("no_sessions_in_window").alias("exclusion_reason"),
        ] + [pl.lit(0.0).alias(c) for c in diag_features])
    )

    # 4d. Объединяем
    out = (
        pl.concat([out_valid, out_invalid, inactive_users])
        .with_columns(pl.lit(as_of).alias("as_of_ts"))
        .select(["user_id", "as_of_ts", "cluster_id", "exclusion_reason"] + diag_features)
    )

    # 5. Сохранение артефактов
    out_path = os.path.join(out_dir, "clusters.parquet")
    out.write_parquet(out_path)
    print(f"[clustering] saved: {out_path} ({out.height} users)")

    # 6. Метрики в общий CSV (train + validation)
    metric_rows = [
        # train
        {
            "task": "clustering", "split": "train", "scenario": "all",
            "model": "kmeans", "metric": "silhouette", "value": float(sil),
            "n_evaluable": train_profiles.height, "n_total": train_profiles.height,
            "seed": seed, "train_seconds": round(time.time() - t0, 2),
            "inference_seconds": 0.0,
        },
        {
            "task": "clustering", "split": "train", "scenario": "all",
            "model": "kmeans", "metric": "davies_bouldin", "value": float(db),
            "n_evaluable": train_profiles.height, "n_total": train_profiles.height,
            "seed": seed, "train_seconds": round(time.time() - t0, 2),
            "inference_seconds": 0.0,
        },
    ]

    # ← НОВОЕ: validation (октябрь, holdout)
    if sil_valid is not None:
        metric_rows.extend([
            {
                "task": "clustering", "split": "validation", "scenario": "all",
                "model": "kmeans", "metric": "silhouette", "value": float(sil_valid),
                "n_evaluable": p_valid.height, "n_total": p_all.height,
                "seed": seed, "train_seconds": round(time.time() - t0, 2),
                "inference_seconds": 0.0,
            },
            {
                "task": "clustering", "split": "validation", "scenario": "all",
                "model": "kmeans", "metric": "davies_bouldin", "value": float(db_valid),
                "n_evaluable": p_valid.height, "n_total": p_all.height,
                "seed": seed, "train_seconds": round(time.time() - t0, 2),
                "inference_seconds": 0.0,
            },
        ])

    upsert_metrics(metrics_csv, metric_rows)

    # 7. Манифест
    manifest = {
        "module": "clustering",
        "created_at": pd.Timestamp.now().isoformat(),
        "sessions_path": str(sessions_path),
        "n_users_total": int(out.height),
        "n_clustered": int(out.filter(pl.col("cluster_id") >= 0).height),
        "n_excluded": int(out.filter(pl.col("cluster_id") == -1).height),
        "best_k": best_k,
        "silhouette": round(float(sil), 4),
        "davies_bouldin": round(float(db), 4),
        # ← НОВОЕ: validation
        "silhouette_validation": round(float(sil_valid), 4) if sil_valid is not None else None,
        "davies_bouldin_validation": round(float(db_valid), 4) if db_valid is not None else None,
        "n_valid_validation": int(p_valid.height),
        "n_total_validation": int(p_all.height),
        "features": features,
        "skewed": skewed,
        "seed": seed,
        "elapsed_seconds": round(time.time() - t0, 2),
        "artifacts": [out_path],
    }
    manifest_path = os.path.join(out_dir, "run_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    return manifest


run_clustering = run


def main() -> None:
    ap = argparse.ArgumentParser(description="Кластеризация пользователей (Участник 4)")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--sessions", default=None)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    run(args.config, args.sessions, args.out_dir)


if __name__ == "__main__":
    main()
    
"""src/clustering.py — Участник 4. Кластеризация профилей пользователей.

Запуск:
    python -m src.clustering --config configs/default.yaml
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import polars as pl
from src.prepare_data import load_config as _load_config_with_extends
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import RobustScaler, StandardScaler


# 1. Построение профилей
def build_profiles(
    sessions: pl.DataFrame,
    as_of_ts: dt.datetime,
    window_days: int = 28,
    min_sessions: int = 4,
    min_towers: int = 1,
) -> pl.DataFrame:
    """Строит 28-дневные поведенческие профили. Причинность:
    счётчики — по start_ts < as_of_ts, длительности — по end_ts < as_of_ts.
    Пропуски tower_id не считаются вышками. Для остальных признаков сессии сохраняются.
    Выходные в Polars (ISO 8601): суббота=6, воскресенье=7 (dt.weekday() >= 6).
    """
    lo = as_of_ts - pl.duration(days=window_days)
    hist = sessions.filter((pl.col("start_ts") >= lo) & (pl.col("start_ts") < as_of_ts))
    completed = hist.filter(pl.col("end_ts") < as_of_ts)

    return (
        hist.group_by("user_id")
        .agg(
            [
                # объём
                pl.len().alias("n_sessions"),
                pl.col("start_ts").dt.date().n_unique().alias("active_days"),
                pl.col("tower_id").drop_nulls().n_unique().alias("n_towers"),
                # время (Сб=6, Вс=7 — без пятницы)
                (pl.col("start_ts").dt.hour().is_between(0, 5).cast(pl.Float64))
                .mean()
                .alias("night_share"),
                (pl.col("start_ts").dt.weekday() >= 6)
                .cast(pl.Float64)
                .mean()
                .alias("weekend_share"),
                # диагностика качества (в кластеризацию НЕ идёт)
                pl.col("zero_duration").cast(pl.Float64).mean().alias("zero_share"),
                pl.col("missing_coords").cast(pl.Float64).mean().alias("missing_coords_share"),
                pl.col("overlap_prior").cast(pl.Float64).mean().alias("overlap_share"),
            ]
        )
        .join(
            completed.group_by("user_id").agg(
                [
                    pl.col("duration_sec").median().alias("med_duration"),
                    pl.col("duration_sec").quantile(0.9).alias("p90_duration"),
                    (pl.col("duration_sec") >= 9000)
                    .cast(pl.Float64)
                    .mean()
                    .alias("long_session_share"),
                ]
            ),
            on="user_id",
            how="left",
        )
        .with_columns(
            (pl.col("n_sessions") / pl.col("active_days")).alias("sessions_per_day"),
            (
                (pl.col("n_sessions") >= min_sessions)
                & (pl.col("n_towers") >= min_towers)
            ).alias("history_sufficient"),
        )
        .sort("user_id")  # Фиксируем порядок объектов для инициализации KMeans.
    )


def _make_scaler(name: str = "robust") -> RobustScaler | StandardScaler:
    key = (name or "robust").lower()
    if key == "robust":
        return RobustScaler()
    if key == "standard":
        return StandardScaler()
    raise ValueError(f"Unsupported scaler: {name}. Allowed: 'robust', 'standard'")


# 2. Подготовка матрицы (log1p + масштабирование)
def prepare_matrix(
    df: pl.DataFrame,
    features: list[str],
    skewed: list[str],
    scaler: RobustScaler | StandardScaler | None = None,
    scaler_name: str = "robust",
) -> tuple[np.ndarray, pd.DataFrame, RobustScaler | StandardScaler]:
    """NaN должны быть отфильтрованы до вызова (drop_nulls)."""
    x_df = df.select(features).to_pandas()
    assert x_df.isna().sum().sum() == 0, "NaN в матрице — отфильтруйте drop_nulls"

    for c in skewed:
        if c in x_df.columns:
            x_df[c] = np.log1p(x_df[c].clip(lower=0))

    if scaler is None:
        scaler = _make_scaler(scaler_name).fit(x_df.to_numpy())
    return scaler.transform(x_df.to_numpy()), x_df, scaler


# 3. Вспомогательные функции
def load_config(path: str | Path) -> dict[str, Any]:
    return _load_config_with_extends(path)


def load_train_profiles(
    s: pl.DataFrame,
    snapshot_dates: list[str],
    tz: str,
    window_days: int,
    min_sessions: int,
    features: list[str],
    min_towers: int = 1,
) -> pl.DataFrame:
    """Собирает train-профили с нескольких срезов."""
    profiles = []
    for d_str in snapshot_dates:
        d = dt.datetime.fromisoformat(d_str).replace(tzinfo=ZoneInfo(tz))
        p = build_profiles(
            s,
            as_of_ts=d,
            window_days=window_days,
            min_sessions=min_sessions,
            min_towers=min_towers,
        )
        p = (
            p.filter(pl.col("history_sufficient"))
            .drop_nulls(subset=features)
            .with_columns(pl.lit(d_str).alias("snapshot"))
        )
        profiles.append(p)
    return pl.concat(profiles)


def compute_clustering_diagnostics(
    s: pl.DataFrame,
    train_profiles: pl.DataFrame,
    x_train: np.ndarray,
    x_val: np.ndarray,
    features: list[str],
    skewed: list[str],
    scaler_name: str,
    best_k: int,
    n_init: int,
    seed: int,
    snapshot_dates: list[str],
    as_of_str: str,
    tz: str,
    window_days: int,
    min_sessions: int,
    min_towers: int,
) -> dict[str, Any]:
    """Считает перебор K=2..8, устойчивость по seed (ARI) и walk-forward ARI."""
    diag: dict[str, Any] = {"k_scan": [], "seed_stability_ari": {}, "walk_forward_ari": []}
    if len(x_train) < 100 or len(x_val) < 20:
        return diag

    # 1) Сравнение K = 2..8 (на train и на validation Oct 1)
    for k in range(2, 9):
        if k >= len(x_train) or k >= len(x_val):
            continue
        km_k = KMeans(n_clusters=k, n_init=min(n_init, 20), random_state=seed).fit(x_train)
        lbl_val_k = km_k.predict(x_val)
        n_val_uniq = len(np.unique(lbl_val_k))
        row = {
            "k": k,
            "train_silhouette": round(float(silhouette_score(x_train, km_k.labels_)), 4),
            "train_davies_bouldin": round(float(davies_bouldin_score(x_train, km_k.labels_)), 4),
            "train_calinski_harabasz": round(float(calinski_harabasz_score(x_train, km_k.labels_)), 2),
        }
        if n_val_uniq >= 2:
            row["val_silhouette"] = round(float(silhouette_score(x_val, lbl_val_k)), 4)
            row["val_davies_bouldin"] = round(float(davies_bouldin_score(x_val, lbl_val_k)), 4)
            row["val_calinski_harabasz"] = round(float(calinski_harabasz_score(x_val, lbl_val_k)), 2)
        diag["k_scan"].append(row)

    # 2) Устойчивость по seed (ARI относительно базового seed)
    seeds = [seed, 7, 13, 21, 99, 123]
    base_labels = KMeans(n_clusters=best_k, n_init=n_init, random_state=seed).fit(x_train).labels_
    aris = []
    for sd in seeds[1:]:
        lbl = KMeans(n_clusters=best_k, n_init=min(n_init, 20), random_state=sd).fit(x_train).labels_
        aris.append(float(adjusted_rand_score(base_labels, lbl)))
    diag["seed_stability_ari"] = {
        "seeds": seeds,
        "mean": round(float(np.mean(aris)), 4),
        "min": round(float(np.min(aris)), 4),
        "max": round(float(np.max(aris)), 4),
    }

    # 3) Walk-forward ARI между последовательными временными срезами
    all_snaps = list(snapshot_dates) + [as_of_str]
    snap_dfs: dict[str, pl.DataFrame] = {}
    for d_str in all_snaps:
        d = dt.datetime.fromisoformat(d_str).replace(tzinfo=ZoneInfo(tz))
        p = (
            build_profiles(
                s,
                as_of_ts=d,
                window_days=window_days,
                min_sessions=min_sessions,
                min_towers=min_towers,
            )
            .filter(pl.col("history_sufficient"))
            .drop_nulls(subset=features)
        )
        snap_dfs[d_str] = p

    for idx in range(1, len(all_snaps)):
        prev_concat = pl.concat([snap_dfs[d] for d in all_snaps[:idx]])
        curr_df = snap_dfs[all_snaps[idx]]
        if prev_concat.height < best_k * 5 or curr_df.height < best_k * 5:
            continue
        x_prev, _, sc_prev = prepare_matrix(prev_concat, features, skewed, scaler_name=scaler_name)
        km_prev = KMeans(n_clusters=best_k, n_init=20, random_state=seed).fit(x_prev)
        x_curr_by_prev, _, _ = prepare_matrix(curr_df, features, skewed, scaler=sc_prev)
        pred_from_prev = km_prev.predict(x_curr_by_prev)

        x_curr_own, _, _ = prepare_matrix(curr_df, features, skewed, scaler_name=scaler_name)
        fit_on_curr = KMeans(n_clusters=best_k, n_init=20, random_state=seed).fit(x_curr_own).labels_
        wf_ari = float(adjusted_rand_score(pred_from_prev, fit_on_curr))
        diag["walk_forward_ari"].append(
            {
                "train_up_to": all_snaps[idx - 1],
                "eval_snapshot": all_snaps[idx],
                "n_eval_users": int(curr_df.height),
                "ari": round(wf_ari, 4),
            }
        )
    return diag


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


def upsert_metrics(csv_path: str, new_rows: list[dict[str, Any]]) -> int:
    cols = [
        "task",
        "split",
        "scenario",
        "model",
        "metric",
        "value",
        "n_evaluable",
        "n_total",
        "seed",
        "train_seconds",
        "inference_seconds",
    ]
    new = pd.DataFrame(new_rows, columns=cols)
    if os.path.exists(csv_path):
        old = pd.read_csv(csv_path)
        keys = new[["task", "split", "scenario", "model", "metric"]].drop_duplicates()
        old = old.merge(keys, on=["task", "split", "scenario", "model", "metric"], how="left", indicator=True)
        old = old[old["_merge"] == "left_only"].drop(columns=["_merge"])
    else:
        old = pd.DataFrame(columns=cols)
    out = pd.concat([old, new], ignore_index=True) if len(old) else new.copy()
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    tmp = csv_path + ".tmp"
    out.to_csv(tmp, index=False)
    os.replace(tmp, csv_path)
    return len(out)


# 5. Основной запуск
def run(
    config_path: str | Path,
    sessions_path: str | None = None,
    out_dir: str | None = None,
) -> dict[str, Any]:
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
    min_towers = int(cc.get("min_towers", 1))
    scaler_name = str(cc.get("scaler", "robust"))

    sessions_path = sessions_path or f"{paths.get('data_dir', 'data')}/sessions.parquet"
    out_dir = out_dir or paths.get("clustering_out_dir", "results_clustering")
    metrics_csv = paths.get("metrics_csv", "results_duration/metrics.csv")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Данные и воронка пользователей
    s = pl.read_parquet(sessions_path)
    as_of = dt.datetime.fromisoformat(cc["as_of_ts"]).replace(tzinfo=ZoneInfo(tz))
    n_users_dataset_total = int(s["user_id"].n_unique())
    n_users_before_as_of = int(s.filter(pl.col("start_ts") < as_of)["user_id"].n_unique())

    # 2. Train-профили и матрица
    train_profiles = load_train_profiles(
        s,
        cc["train_snapshots"],
        tz,
        window_days,
        min_sessions,
        features,
        min_towers=min_towers,
    )
    print(f"[clustering] train_profiles: {train_profiles.height}")

    x_train, _, scaler_train = prepare_matrix(
        train_profiles, features, skewed, scaler_name=scaler_name
    )

    # 3. Финальная модель
    km_final = KMeans(n_clusters=best_k, n_init=n_init, random_state=seed)
    km_final.fit(x_train)
    sil_tr = float(silhouette_score(x_train, km_final.labels_))
    db_tr = float(davies_bouldin_score(x_train, km_final.labels_))
    ch_tr = float(calinski_harabasz_score(x_train, km_final.labels_))
    print(f"[clustering] train K={best_k}, silhouette={sil_tr:.4f}, DB={db_tr:.4f}, CH={ch_tr:.1f}")

    # 4. Применение к пользователям 28-дневного окна на as_of (validation)
    p_all = build_profiles(
        s,
        as_of_ts=as_of,
        window_days=window_days,
        min_sessions=min_sessions,
        min_towers=min_towers,
    )
    valid_mask = pl.col("history_sufficient") & pl.all_horizontal(
        [pl.col(c).is_not_null() for c in features]
    )
    p_valid = p_all.filter(valid_mask).drop_nulls(subset=features)
    p_invalid = p_all.filter(~valid_mask)

    sil_val: float | None = None
    db_val: float | None = None
    ch_val: float | None = None
    x_valid = np.empty((0, len(features)))
    if p_valid.height > 0:
        x_valid, _, _ = prepare_matrix(
            p_valid, features, skewed, scaler=scaler_train, scaler_name=scaler_name
        )
        labels = km_final.predict(x_valid)
        out_valid = p_valid.with_columns(pl.Series("cluster_id", labels.astype(np.int32)))
        if len(np.unique(labels)) >= 2 and p_valid.height > len(np.unique(labels)):
            sil_val = float(silhouette_score(x_valid, labels))
            db_val = float(davies_bouldin_score(x_valid, labels))
            ch_val = float(calinski_harabasz_score(x_valid, labels))
            print(
                f"[clustering] val (as_of={cc['as_of_ts'][:10]}) K={best_k}, "
                f"silhouette={sil_val:.4f}, DB={db_val:.4f}, CH={ch_val:.1f}"
            )
    else:
        out_valid = p_valid.with_columns(pl.lit(None).cast(pl.Int32).alias("cluster_id"))

    out_invalid = p_invalid.with_columns(
        pl.lit(-1).cast(pl.Int32).alias("cluster_id"),
        pl.lit("insufficient_history").alias("exclusion_reason"),
    )
    out_valid_tagged = out_valid.with_columns(
        pl.lit(None).cast(pl.String).alias("exclusion_reason")
    )
    # Строго причинно: только пользователи, известные ДО as_of (start_ts < as_of), без будущих Oct-Nov!
    known_before = s.filter(pl.col("start_ts") < as_of).select("user_id").unique()
    inactive_users = (
        known_before.join(p_all.select("user_id"), on="user_id", how="anti")
        .with_columns(
            [
                pl.lit(-1).cast(pl.Int32).alias("cluster_id"),
                pl.lit("no_sessions_in_window").alias("exclusion_reason"),
            ]
            + [pl.lit(0.0).cast(pl.Float64).alias(c) for c in diag_features]
        )
        .select(["user_id", "cluster_id", "exclusion_reason"] + diag_features)
    )

    full_joined = pl.concat([out_valid, out_invalid.drop("exclusion_reason")])
    out = (
        pl.concat(
            [
                out_valid_tagged.select(["user_id", "cluster_id", "exclusion_reason"] + diag_features),
                out_invalid.select(["user_id", "cluster_id", "exclusion_reason"] + diag_features),
                inactive_users,
            ]
        )
        .with_columns(pl.lit(as_of).alias("as_of_ts"))
        .select(["user_id", "as_of_ts", "cluster_id", "exclusion_reason"] + diag_features)
    )

    # 5. Сводка профилей кластеров (медианы признаков и размеры кластеров)
    prof_summary = (
        full_joined.group_by("cluster_id")
        .agg(
            [
                pl.len().alias("n_users"),
                (pl.len() / pl.lit(max(1, full_joined.height))).alias("share_of_window"),
                *[pl.col(c).median().alias(f"median_{c}") for c in features],
            ]
        )
        .sort("cluster_id")
    )
    prof_summary.write_csv(os.path.join(out_dir, "cluster_profiles.csv"))

    # 6. Диагностика устойчивости (K=2..8, seed ARI, walk-forward ARI)
    run_diag = bool(cc.get("run_diagnostics", p_valid.height >= 1000))
    diagnostics = (
        compute_clustering_diagnostics(
            s,
            train_profiles,
            x_train,
            x_valid,
            features,
            skewed,
            scaler_name,
            best_k,
            n_init,
            seed,
            cc["train_snapshots"],
            cc["as_of_ts"],
            tz,
            window_days,
            min_sessions,
            min_towers,
        )
        if run_diag
        else {}
    )

    # 7. Сохранение артефактов
    out_path = os.path.join(out_dir, "clusters.parquet")
    out.write_parquet(out_path)
    print(f"[clustering] saved: {out_path} ({out.height} users)")

    # 8. Метрики (train + validation as_of) в локальный и общий CSV без порчи results_duration/metrics.csv
    elapsed = round(time.time() - t0, 2)
    metric_rows: list[dict[str, Any]] = [
        {
            "task": "clustering",
            "split": "train",
            "scenario": "all",
            "model": "kmeans",
            "metric": m_name,
            "value": float(m_val),
            "n_evaluable": int(train_profiles.height),
            "n_total": int(train_profiles.height),
            "seed": seed,
            "train_seconds": elapsed,
            "inference_seconds": 0.0,
        }
        for m_name, m_val in (
            ("silhouette", sil_tr),
            ("davies_bouldin", db_tr),
            ("calinski_harabasz", ch_tr),
        )
    ]
    if sil_val is not None and db_val is not None and ch_val is not None:
        for m_name, m_val in (
            ("silhouette", sil_val),
            ("davies_bouldin", db_val),
            ("calinski_harabasz", ch_val),
        ):
            metric_rows.append(
                {
                    "task": "clustering",
                    "split": "validation",
                    "scenario": "as_of_oct01",
                    "model": "kmeans",
                    "metric": m_name,
                    "value": float(m_val),
                    "n_evaluable": int(p_valid.height),
                    "n_total": int(out.height),
                    "seed": seed,
                    "train_seconds": elapsed,
                    "inference_seconds": 0.0,
                }
            )

    norm_metrics = os.path.normpath(metrics_csv).replace("\\", "/")
    if norm_metrics.endswith("results_duration/metrics.csv"):
        metrics_csv = "metrics.csv"
    local_metrics = os.path.join(out_dir, "metrics.csv")
    upsert_metrics(local_metrics, metric_rows)
    if os.path.abspath(metrics_csv) != os.path.abspath(local_metrics):
        upsert_metrics(metrics_csv, metric_rows)

    n_clustered = int(out.filter(pl.col("cluster_id") >= 0).height)
    n_excluded_short = int(out.filter(pl.col("exclusion_reason") == "insufficient_history").height)
    n_excluded_inactive = int(out.filter(pl.col("exclusion_reason") == "no_sessions_in_window").height)
    n_excluded = int(out.filter(pl.col("cluster_id") == -1).height)
    # 9. Манифест
    manifest = {
        "module": "clustering",
        "created_at": pd.Timestamp.now().isoformat(),
        "sessions_path": str(sessions_path),
        "as_of_ts": cc["as_of_ts"],
        "user_funnel": {
            "dataset_total_users": n_users_dataset_total,
            "active_before_as_of": n_users_before_as_of,
            "active_in_28d_window": int(p_all.height),
            "clustered_users": n_clustered,
            "excluded_insufficient_history": n_excluded_short,
            "below_min_sessions": p_invalid.filter(pl.col("n_sessions") < min_sessions).height,
            "below_min_towers_after_sessions": p_invalid.filter(
                (pl.col("n_sessions") >= min_sessions) & (pl.col("n_towers") < min_towers)
            ).height,
            "excluded_no_sessions_in_window": n_excluded_inactive,
            "excluded_total_before_as_of": n_excluded,
            "excluded_share_in_window": round(n_excluded_short / max(1, p_all.height), 4),
            "inactive_in_28d_window": n_excluded_inactive,
        },
        "n_users_total": int(out.height),
        "n_users_in_window": int(p_all.height),
        "n_clustered": n_clustered,
        "n_excluded": n_excluded,
        "train_profiles_rows": int(train_profiles.height),
        "train_unique_users": int(train_profiles["user_id"].n_unique()),
        "best_k": best_k,
        "min_sessions": min_sessions,
        "min_towers": min_towers,
        "tower_count_policy": "distinct_non_null_tower_id",
        "scaler": scaler_name,
        "train_metrics": {
            "silhouette": round(sil_tr, 4),
            "davies_bouldin": round(db_tr, 4),
            "calinski_harabasz": round(ch_tr, 2),
        },
        "validation_metrics": {
            "silhouette": round(sil_val, 4) if sil_val is not None else None,
            "davies_bouldin": round(db_val, 4) if db_val is not None else None,
            "calinski_harabasz": round(ch_val, 2) if ch_val is not None else None,
        },
        "silhouette": round(sil_tr, 4),
        "davies_bouldin": round(db_tr, 4),
        "cluster_sizes": {
            str(r["cluster_id"]): int(r["n_users"]) for r in prof_summary.to_dicts()
        },
        "diagnostics": diagnostics,
        "features": features,
        "skewed": skewed,
        "seed": seed,
        "elapsed_seconds": round(time.time() - t0, 2),
        "artifacts": [out_path, os.path.join(out_dir, "cluster_profiles.csv")],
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
    from src.sync_reports import after_module

    after_module("clustering", args)


if __name__ == "__main__":
    main()

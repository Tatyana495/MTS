"""Модуль 2 (Участник 1): прогноз длительности интернет-сессии на момент START.

Запуск:
    python -m src.duration --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import catboost
import numba
import numpy as np
import pandas as pd
import polars as pl
from catboost import CatBoostClassifier, CatBoostRegressor
from numba import njit

from src.prepare_data import file_sha256, load_config, parse_local_ts, write_parquet_atomic


EVENT_TIME_COLS = [
    "seconds_since_prev_start",
    "starts_last_1h",
    "starts_last_3h",
    "starts_last_24h",
    "open_sessions_now",
    "prev_start_still_open",
    "same_tower_as_prev_start",
    "tower_streak_len",
    "time_on_current_tower_sec",
    "last_completed_duration",
    "time_since_last_completed_end",
    "prev_was_near_3h",
    "prev_was_zero",
    "mean_last_3_completed",
    "median_last_3_completed",
    "max_last_3_completed",
    "ewma_dur_fast",
    "ewma_dur_slow",
    "completed_last_24h",
    "mean_completed_24h",
    "near_3h_rate_24h",
]


@njit(cache=True)
def _event_time_kernel(
    user_offsets: np.ndarray,
    starts_s: np.ndarray,
    starts_e: np.ndarray,
    starts_tid: np.ndarray,
    ends_e: np.ndarray,
    ends_dur: np.ndarray,
) -> np.ndarray:
    """Строго причинный расчёт event-time признаков в режиме START/END.

    Инвариант: для каждой сессии с моментом старта s_cur используются ТОЛЬКО
    собственные прошлые события пользователя:
      - старты строго раньше: s_j < s_cur
      - завершения строго раньше: e_j < s_cur
      - факт «сессия предыдущего старта ещё не закрыта к s_cur»: prev_grp_max_e >= s_cur
        (строго наблюдаемый булев факт в потоке START/END, не зависит от точного будущего END).
    Не зависит от внутриинтервальных статусов покрытия других пользователей (защита от утечки Case 5.5).
    Одновременные старты (s_j == s_cur) получают идентичную историю без утечки друг в друга.
    """
    n = starts_s.shape[0]
    out = np.full((n, 21), np.nan, dtype=np.float32)

    n_users = user_offsets.shape[0] - 1
    for u in range(n_users):
        u0 = user_offsets[u]
        u1 = user_offsets[u + 1]
        if u0 >= u1:
            continue

        p1h = u0
        p3h = u0
        p24h = u0
        total_started = 0
        prev_start_s = -1
        prev_grp_max_e = -1
        prev_start_tid = 0
        streak_len = 0
        streak_start_s = -1

        ep = u0
        ep24 = u0
        total_ended = 0

        ended_groups = 0
        last_comp_e = -1
        last_comp_dur = np.nan
        ewma_fast = np.nan
        ewma_slow = np.nan
        r0 = np.nan
        r1 = np.nan
        r2 = np.nan
        cnt24 = 0
        sum24 = 0.0
        n3h24 = 0

        idx = u0
        while idx < u1:
            s_cur = starts_s[idx]
            grp_end = idx + 1
            while grp_end < u1 and starts_s[grp_end] == s_cur:
                grp_end += 1

            # 1) Обновляем все завершения строго раньше s_cur
            while ep < u1 and ends_e[ep] < s_cur:
                e_ts = ends_e[ep]
                e_grp_end = ep + 1
                while e_grp_end < u1 and ends_e[e_grp_end] == e_ts:
                    e_grp_end += 1

                grp_cnt = e_grp_end - ep
                total_ended += grp_cnt

                grp_sum = 0.0
                for k in range(ep, e_grp_end):
                    dval = float(ends_dur[k])
                    grp_sum += dval
                    cnt24 += 1
                    sum24 += dval
                    if dval >= 10740.0 and dval <= 10860.0:
                        n3h24 += 1

                avg_d = grp_sum / grp_cnt
                last_comp_e = e_ts
                last_comp_dur = avg_d
                ended_groups += 1
                r0 = r1
                r1 = r2
                r2 = avg_d
                if ended_groups == 1:
                    ewma_fast = avg_d
                    ewma_slow = avg_d
                else:
                    ewma_fast = 0.35 * avg_d + 0.65 * ewma_fast
                    ewma_slow = 0.10 * avg_d + 0.90 * ewma_slow

                ep = e_grp_end

            # Убираем из 24-часового окна завершения старше 86400 с
            cutoff_24 = s_cur - 86400
            while ep24 < ep and ends_e[ep24] < cutoff_24:
                dval = float(ends_dur[ep24])
                cnt24 -= 1
                sum24 -= dval
                if dval >= 10740.0 and dval <= 10860.0:
                    n3h24 -= 1
                ep24 += 1

            # 2) Обновляем скользящие окна прошлых стартов (строго < s_cur)
            c1h = s_cur - 3600
            c3h = s_cur - 10800
            while p1h < idx and starts_s[p1h] < c1h:
                p1h += 1
            while p3h < idx and starts_s[p3h] < c3h:
                p3h += 1
            while p24h < idx and starts_s[p24h] < cutoff_24:
                p24h += 1

            starts_1h = float(idx - p1h)
            starts_3h = float(idx - p3h)
            starts_24h = float(idx - p24h)

            open_now = total_started - total_ended
            if open_now < 0:
                open_now = 0

            sec_prev_s = float(s_cur - prev_start_s) if prev_start_s >= 0 else np.nan
            if prev_start_s >= 0:
                prev_still_open = 1.0 if (prev_grp_max_e >= s_cur) else 0.0
            else:
                prev_still_open = np.nan

            if ended_groups >= 1:
                time_since_end = float(s_cur - last_comp_e)
                was_3h = 1.0 if (last_comp_dur >= 10740.0 and last_comp_dur <= 10860.0) else 0.0
                was_0 = 1.0 if (last_comp_dur == 0.0) else 0.0
                if ended_groups == 1:
                    m3 = r2
                    med3 = r2
                    mx3 = r2
                elif ended_groups == 2:
                    m3 = 0.5 * (r1 + r2)
                    med3 = m3
                    mx3 = r1 if r1 > r2 else r2
                else:
                    m3 = (r0 + r1 + r2) / 3.0
                    a, b, c = r0, r1, r2
                    if a > b:
                        a, b = b, a
                    if b > c:
                        b, c = c, b
                    if a > b:
                        a, b = b, a
                    med3 = b
                    mx3 = c
            else:
                time_since_end = np.nan
                was_3h = np.nan
                was_0 = np.nan
                m3 = np.nan
                med3 = np.nan
                mx3 = np.nan

            comp24_f = float(cnt24)
            mean24_f = (sum24 / cnt24) if cnt24 > 0 else np.nan
            n3h24_f = (float(n3h24) / cnt24) if cnt24 > 0 else np.nan

            # 3) Записываем признаки для всех строк текущей одновременной группы
            for k in range(idx, grp_end):
                tid_cur = starts_tid[k]
                if prev_start_tid > 0 and tid_cur > 0:
                    if tid_cur == prev_start_tid:
                        same_t = 1.0
                        t_streak = float(streak_len)
                        t_on_sec = float(s_cur - streak_start_s)
                    else:
                        same_t = 0.0
                        t_streak = 0.0
                        t_on_sec = 0.0
                else:
                    same_t = np.nan
                    t_streak = 0.0
                    t_on_sec = 0.0

                out[k, 0] = sec_prev_s
                out[k, 1] = starts_1h
                out[k, 2] = starts_3h
                out[k, 3] = starts_24h
                out[k, 4] = float(open_now)
                out[k, 5] = prev_still_open
                out[k, 6] = same_t
                out[k, 7] = t_streak
                out[k, 8] = t_on_sec
                out[k, 9] = last_comp_dur
                out[k, 10] = time_since_end
                out[k, 11] = was_3h
                out[k, 12] = was_0
                out[k, 13] = m3
                out[k, 14] = med3
                out[k, 15] = mx3
                out[k, 16] = ewma_fast
                out[k, 17] = ewma_slow
                out[k, 18] = comp24_f
                out[k, 19] = mean24_f
                out[k, 20] = n3h24_f

            # 4) Обновляем состояние стартов после текущей группы
            total_started += grp_end - idx
            prev_start_s = s_cur

            grp_max_e = starts_e[idx]
            grp_tid = 0
            ambig_tid = False
            for k in range(idx, grp_end):
                if starts_e[k] > grp_max_e:
                    grp_max_e = starts_e[k]
                tk = starts_tid[k]
                if tk > 0:
                    if grp_tid == 0:
                        grp_tid = tk
                    elif grp_tid != tk:
                        ambig_tid = True
            prev_grp_max_e = grp_max_e

            if ambig_tid or grp_tid == 0:
                prev_start_tid = 0
                streak_len = 0
                streak_start_s = -1
            else:
                if grp_tid == prev_start_tid:
                    streak_len += 1
                else:
                    prev_start_tid = grp_tid
                    streak_len = 1
                    streak_start_s = s_cur

            idx = grp_end

    return out


def compute_event_time_features(
    sessions: pl.DataFrame,
    gap_intervals_epoch: list[tuple[int, int]] | None = None,
) -> pl.DataFrame:
    """Вычисляет строго причинные event-time признаки для всех строк таблицы sessions.

    Параметр gap_intervals_epoch сохранён в сигнатуре для обратной совместимости, но
    намеренно не используется внутри event-time ядра: статус 15-минутного покрытия
    определяется по всему бину [b_s, b_e) и становится известен только после закрытия бина.
    """
    _ = gap_intervals_epoch
    base = sessions.select(
        "session_id",
        "user_id",
        pl.col("tower_id").fill_null(0).cast(pl.UInt32).alias("tid"),
        pl.col("start_ts").dt.epoch("s").cast(pl.Int64).alias("s"),
        pl.col("end_ts").dt.epoch("s").cast(pl.Int64).alias("e"),
        pl.col("duration_sec").cast(pl.Int64),
    )

    users_map = base.select("user_id").unique().sort("user_id").with_row_index("uid")
    base = base.join(users_map, on="user_id", how="left", validate="m:1")

    by_start = base.sort(["uid", "s", "session_id"])
    by_end = base.sort(["uid", "e", "s", "session_id"])

    uids = by_start["uid"].to_numpy()
    counts = np.bincount(uids, minlength=users_map.height)
    offsets = np.empty(users_map.height + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])

    arr = _event_time_kernel(
        offsets,
        by_start["s"].to_numpy(),
        by_start["e"].to_numpy(),
        by_start["tid"].to_numpy(),
        by_end["e"].to_numpy(),
        by_end["duration_sec"].to_numpy(),
    )

    return pl.DataFrame(
        {
            "session_id": by_start["session_id"],
            **{col: arr[:, j] for j, col in enumerate(EVENT_TIME_COLS)},
        }
    )


def compute_daily_rolling_features(
    sessions: pl.DataFrame,
    query_ids: pl.DataFrame,
    windows: list[int],
    tz_name: str,
    train_start_epoch: int,
    gap_intervals_epoch: list[tuple[int, int]],
) -> pl.DataFrame:
    """Вычисляет строго прошлые (e < midnight(day)) скользящие агрегаты за окна windows (в днях)."""
    tz = ZoneInfo(tz_name)

    def midnight_epoch(day: dt.date) -> int:
        return int(dt.datetime.combine(day, dt.time(), tzinfo=tz).timestamp())

    end_gap_expr = pl.lit(False)
    start_gap_expr = pl.lit(False)
    for gs, ge in gap_intervals_epoch:
        end_gap_expr = end_gap_expr | ((pl.col("e") >= gs) & (pl.col("e") < ge))
        start_gap_expr = start_gap_expr | ((pl.col("s") >= gs) & (pl.col("s") < ge))

    base = sessions.select(
        "session_id",
        "user_id",
        pl.col("tower_id").fill_null(0).cast(pl.UInt32).alias("tid"),
        pl.col("start_ts").dt.epoch("s").cast(pl.Int64).alias("s"),
        pl.col("end_ts").dt.epoch("s").cast(pl.Int64).alias("e"),
        pl.col("start_ts").dt.hour().cast(pl.Int8).alias("hour"),
        (pl.col("start_ts").dt.weekday() >= 6).cast(pl.Int8).alias("is_weekend"),
        pl.col("start_ts").dt.date().alias("day"),
        pl.col("duration_sec").cast(pl.Float32),
        pl.col("has_location"),
    )
    users_map = base.select("user_id").unique().sort("user_id").with_row_index("uid")
    base = base.join(users_map, on="user_id", how="left", validate="m:1").with_columns(
        end_gap_expr.alias("end_in_gap"),
        start_gap_expr.alias("start_in_gap"),
        pl.col("duration_sec").is_between(10740.0, 10860.0).cast(pl.Float32).alias("is_near_3h"),
        (pl.col("duration_sec") == 0.0).cast(pl.Float32).alias("is_zero"),
    )

    starts = base.filter(~pl.col("start_in_gap")).select("uid", "s", "has_location").sort("s")
    ends = (
        base.filter(~pl.col("end_in_gap"))
        .select("uid", "tid", "e", "hour", "is_weekend", "duration_sec", "is_near_3h", "is_zero")
        .sort("e")
    )
    sa = starts["s"].to_numpy()
    ea = ends["e"].to_numpy()

    q_df = (
        query_ids.join(
            base.select("session_id", "uid", "tid", "hour", "is_weekend", "day", "s"),
            on="session_id",
            how="left",
            validate="1:1",
        )
        .sort("day", "session_id")
    )
    parts = q_df.partition_by("day", maintain_order=True)
    first_data_epoch = int(min(ea[0], train_start_epoch)) if len(ea) > 0 else train_start_epoch

    blocks = []
    for q in parts:
        day = q["day"][0]
        t = midnight_epoch(day)
        assert t <= int(q["s"].min()), f"Нарушена граница дня для {day}"
        day_frames = [q.select("session_id")]

        for w in windows:
            a = t - w * 86400
            lo, hi = np.searchsorted(ea, [a, t], side="left")
            sl, sh = np.searchsorted(sa, [a, t], side="left")
            hist = ends.slice(int(lo), int(hi - lo))
            shist = starts.slice(int(sl), int(sh - sl))
            if hist.height > 0:
                assert int(hist["e"].max()) < t and int(hist["e"].min()) >= a
            if shist.height > 0:
                assert int(shist["s"].max()) < t

            eff_days = max(1.0 / 24.0, (t - max(a, first_data_epoch)) / 86400.0)
            g = float(hist["duration_sec"].median()) if hist.height > 0 else np.nan

            user_agg = hist.group_by("uid").agg(
                pl.len().cast(pl.Float32).alias("uc"),
                pl.col("duration_sec").median().alias("um"),
                pl.col("duration_sec").mean().alias("uavg"),
                pl.col("duration_sec").quantile(0.1).alias("u10"),
                pl.col("duration_sec").quantile(0.9).alias("u90"),
                pl.col("is_near_3h").mean().alias("u_n3h_rate"),
                pl.col("is_zero").mean().alias("u_zero_rate"),
            )
            uh_agg = hist.group_by("uid", "hour").agg(
                pl.len().cast(pl.Float32).alias("hc"),
                pl.col("duration_sec").median().alias("hm"),
            )
            uwh_agg = hist.group_by("uid", "is_weekend", "hour").agg(
                pl.len().cast(pl.Float32).alias("whc"),
                pl.col("duration_sec").median().alias("whm"),
            )
            tower_agg = (
                hist.filter(pl.col("tid") != 0)
                .group_by("tid")
                .agg(
                    pl.len().cast(pl.Float32).alias("tc"),
                    pl.col("duration_sec").median().alias("tm"),
                    pl.col("duration_sec").mean().alias("tavg"),
                    pl.col("is_near_3h").mean().alias("t_n3h_rate"),
                )
            )
            st_agg = shist.group_by("uid").agg(
                pl.len().cast(pl.Float32).alias("sc"),
                (~pl.col("has_location")).mean().cast(pl.Float32).alias("missing_rate"),
            )

            f = (
                q.select("session_id", "uid", "tid", "hour", "is_weekend")
                .join(user_agg, on="uid", how="left")
                .join(uh_agg, on=["uid", "hour"], how="left")
                .join(uwh_agg, on=["uid", "is_weekend", "hour"], how="left")
                .join(tower_agg, on="tid", how="left")
                .join(st_agg, on="uid", how="left")
                .with_columns(
                    pl.col("uc", "hc", "whc", "tc", "sc").fill_null(0.0),
                    pl.lit(g, dtype=pl.Float32).alias("gm"),
                )
                .with_columns(
                    (pl.col("uc") / eff_days).cast(pl.Float32).alias("uc_rate"),
                    (pl.col("sc") / eff_days).cast(pl.Float32).alias("sc_rate"),
                    (pl.col("tc") / eff_days).cast(pl.Float32).alias("tc_rate"),
                )
                .drop("uid", "tid", "hour", "is_weekend")
            )
            rename_map = {c: f"{c}_{w}" for c in f.columns if c != "session_id"}
            f = f.with_columns(pl.exclude("session_id").cast(pl.Float32)).rename(rename_map)
            day_frames.append(f.drop("session_id"))

        res_day = day_frames[0]
        for df_w in day_frames[1:]:
            res_day = res_day.hstack(df_w)
        blocks.append(res_day)

    return pl.concat(blocks)


def compute_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    err = np.asarray(p, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    ae = np.abs(err)
    return {
        "MAE": float(ae.mean()),
        "MedianAE": float(np.median(ae)),
        "RMSE": float(np.sqrt(np.mean(err * err))),
    }


def compute_average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Точный Average Precision (AP) без зависимости от sklearn."""
    y_t = np.asarray(y_true, dtype=np.int8)
    n_pos = int(y_t.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-np.asarray(y_score, dtype=np.float64), kind="mergesort")
    y_sorted = y_t[order]
    tp = np.cumsum(y_sorted)
    ranks = np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    prec = tp / ranks
    return float((prec * y_sorted).sum() / n_pos)


def smooth_user_baseline(
    uc: np.ndarray,
    um: np.ndarray,
    gm: np.ndarray,
    fallback: float,
    m_user: float,
) -> np.ndarray:
    g = np.where(np.isfinite(gm), gm, fallback)
    um_safe = np.where(np.isfinite(um), um, g)
    return (uc * um_safe + m_user * g) / (uc + m_user)


def smooth_user_hour_baseline(
    hc: np.ndarray,
    hm: np.ndarray,
    user_pred: np.ndarray,
    m_hour: float,
) -> np.ndarray:
    hm_safe = np.where(np.isfinite(hm), hm, user_pred)
    return (hc * hm_safe + m_hour * user_pred) / (hc + m_hour)


def extract_learning_curve(model: Any, max_iterations: int) -> dict[str, Any]:
    evals = model.get_evals_result()
    learn_dict = evals.get("learn", {})
    val_dict = evals.get("validation", {})
    metric_key = next(iter(val_dict.keys()), next(iter(learn_dict.keys()), "loss"))
    train_vals = [float(v) for v in learn_dict.get(metric_key, [])]
    val_vals = [float(v) for v in val_dict.get(metric_key, [])]
    best_it = int(model.get_best_iteration()) if model.get_best_iteration() is not None else int(model.tree_count_ - 1)
    tree_cnt = int(model.tree_count_)
    return {
        "metric": metric_key,
        "max_iterations": int(max_iterations),
        "tree_count": tree_cnt,
        "best_iteration": best_it,
        "hit_iteration_limit": bool(tree_cnt >= int(max_iterations)),
        "best_val_loss": float(val_vals[best_it]) if best_it < len(val_vals) else (float(min(val_vals)) if val_vals else float("nan")),
        "train_curve": train_vals,
        "val_curve": val_vals,
    }


def upsert_metrics_csv(long_df: pl.DataFrame, metrics_path: Path, task_name: str = "session_duration") -> None:
    """Атомарно обновляет строки конкретного task в общем metrics.csv, не затирая другие модули."""
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    if metrics_path.exists():
        existing = pl.read_csv(metrics_path)
        if "task" in existing.columns:
            kept = existing.filter(pl.col("task") != task_name)
            if kept.height > 0:
                long_df = pl.concat([kept, long_df], how="diagonal_relaxed")
    tmp = metrics_path.with_suffix(".tmp.csv")
    long_df.write_csv(tmp)
    tmp.replace(metrics_path)


def build_feature_table(
    sessions: pl.DataFrame,
    cfg: dict[str, Any],
    gap_intervals_epoch: list[tuple[int, int]],
    only_eligible: bool = False,
) -> pl.DataFrame:
    """Строит полную point-in-time матрицу признаков.

    По умолчанию (only_eligible=False) строит признаки для всех строк train/validation/test,
    чтобы прогноз на момент START не зависел от ретроспективной пригодности метки;
    duration_label_eligible сохраняется как метаколонка для обучения и оценки.
    """
    tz_name = cfg["timezone"]
    train_start_epoch = int(parse_local_ts(cfg["splits"]["train_start"], tz_name).timestamp())
    windows = [int(w) for w in cfg["duration"]["windows_days"]]

    has_excl_edge = "duration_label_eligible_excl_edge" in sessions.columns
    sel_cols: list[Any] = [
        "session_id",
        "user_id",
        pl.col("tower_id").fill_null(0).cast(pl.UInt32).alias("tid"),
        "start_ts",
        "end_ts",
        "duration_sec",
        "has_location",
        "split",
        "in_right_truncated_edge",
        "duration_label_eligible",
        pl.col("start_ts").dt.hour().cast(pl.Int8).alias("hour"),
        pl.col("start_ts").dt.weekday().cast(pl.Int8).alias("weekday"),
        (pl.col("start_ts").dt.weekday() >= 6).cast(pl.Int8).alias("is_weekend"),
        pl.col("start_ts").dt.date().alias("day"),
    ]
    if has_excl_edge:
        sel_cols.append("duration_label_eligible_excl_edge")

    q_source = (
        sessions.filter(pl.col("duration_label_eligible"))
        if only_eligible
        else sessions.filter(pl.col("split").is_in(["train", "validation", "test"]))
    )

    query = (
        q_source.select(sel_cols)
        .with_columns(
            (2.0 * np.pi * pl.col("hour") / 24.0).sin().cast(pl.Float32).alias("hour_sin"),
            (2.0 * np.pi * pl.col("hour") / 24.0).cos().cast(pl.Float32).alias("hour_cos"),
        )
        .sort("start_ts", "session_id")
    )
    if not has_excl_edge:
        query = query.with_columns(
            (pl.col("duration_label_eligible") & (~pl.col("in_right_truncated_edge"))).alias(
                "duration_label_eligible_excl_edge"
            )
        )

    t_et = time.time()
    et_feats = compute_event_time_features(sessions, gap_intervals_epoch)
    print(f"[duration] Event-time признаки готовы за {time.time() - t_et:.1f} с", flush=True)
    t_dr = time.time()
    daily_feats = compute_daily_rolling_features(
        sessions,
        query.select("session_id"),
        windows=windows,
        tz_name=tz_name,
        train_start_epoch=train_start_epoch,
        gap_intervals_epoch=gap_intervals_epoch,
    )
    print(f"[duration] Daily rolling признаки готовы за {time.time() - t_dr:.1f} с", flush=True)

    feat = (
        query.join(et_feats, on="session_id", how="left", validate="1:1")
        .join(daily_feats, on="session_id", how="left", validate="1:1")
        .sort("start_ts", "session_id")
    )
    assert feat.height == query.height and feat["session_id"].n_unique() == feat.height
    return feat


def verify_duration_artifacts(out_dir: Path, metrics_csv_path: Path | None = None) -> dict[str, Any]:
    """Автоматическая сверка манифеста SHA-256 и пересчёт метрик напрямую из duration_predictions.parquet."""
    manifest_path = out_dir / "run_manifest.json"
    pred_path = out_dir / "duration_predictions.parquet"
    wide_path = out_dir / "duration_metrics.csv"
    long_path = metrics_csv_path if metrics_csv_path is not None else (out_dir / "metrics.csv")
    q_path = out_dir / "duration_quantile_metrics.csv"
    cfg_path = out_dir / "duration_model_config.json"

    # 1. Проверка контрольных сумм SHA-256 в manifest
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for rel_name, meta in manifest["outputs"].items():
        fpath = out_dir / rel_name
        assert fpath.exists(), f"Отсутствует артефакт из манифеста: {fpath}"
        actual_sha = file_sha256(fpath)
        assert actual_sha == meta["sha256"], f"Несовпадение SHA-256 для {rel_name}!"

    # 2. Пересчёт точечных метрик напрямую из duration_predictions.parquet
    model_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    winner = model_cfg["selected_model"]
    pred = pl.read_parquet(pred_path)
    y = pred["actual_duration_sec"].to_numpy().astype(np.float64)
    p = pred["predicted_duration_sec"].to_numpy().astype(np.float64)
    recomp = compute_metrics(y, p)

    wide_df = pl.read_csv(wide_path)
    w_row = wide_df.filter((pl.col("split") == "test") & (pl.col("model") == winner)).to_dicts()[0]
    for m in ("MAE", "MedianAE", "RMSE"):
        assert abs(recomp[m] - float(w_row[m])) < 1e-6, (
            f"Расхождение {m} между parquet ({recomp[m]}) и duration_metrics.csv ({w_row[m]})!"
        )

    long_df = pl.read_csv(long_path)
    for m in ("MAE", "MedianAE", "RMSE"):
        l_row = long_df.filter(
            (pl.col("split") == "test")
            & (pl.col("scenario") == "all")
            & (pl.col("model") == winner)
            & (pl.col("metric") == m)
        ).to_dicts()[0]
        assert abs(recomp[m] - float(l_row["value"])) < 1e-6, (
            f"Расхождение {m} между parquet ({recomp[m]}) и metrics.csv ({l_row['value']})!"
        )

    # 3. Пересчёт квантильных метрик напрямую из duration_predictions.parquet
    alphas = np.array(model_cfg.get("quantiles_alphas", [0.1, 0.5, 0.9]), dtype=np.float64)
    qpred = np.column_stack(
        [
            pred["p10_sec"].to_numpy().astype(np.float64),
            pred["p50_sec"].to_numpy().astype(np.float64),
            pred["p90_sec"].to_numpy().astype(np.float64),
        ]
    )
    err_q = y[:, None] - qpred
    pb = np.maximum(alphas * err_q, (alphas - 1.0) * err_q).mean(axis=0)
    cov = float(((y >= qpred[:, 0]) & (y <= qpred[:, 2])).mean())
    width = float((qpred[:, 2] - qpred[:, 0]).mean())

    qm_df = pl.read_csv(q_path)
    q_model_name = model_cfg["selected_quantile_model"]
    q_row = qm_df.filter((pl.col("split") == "test") & (pl.col("model") == q_model_name)).to_dicts()[0]
    assert abs(cov - float(q_row["coverage_P10_P90"])) < 1e-6
    assert abs(width - float(q_row["mean_width_sec"])) < 1e-6
    assert abs(float(pb[1]) - float(q_row["pinball_P50"])) < 1e-6

    return {
        "verified": True,
        "checked_outputs": len(manifest["outputs"]),
        "winner": winner,
        "recomputed_test_metrics": recomp,
        "recomputed_test_coverage_P10_P90": cov,
        "recomputed_test_width_sec": width,
    }


def run_duration(
    config_path: str | Path,
    base_dir: str | Path | None = None,
    sessions_override: Path | None = None,
    out_dir_override: Path | None = None,
) -> dict[str, Any]:
    """Полный пайплайн обучения, валидации, двухэтапного эксперимента, P2-квантилей и мониторинга."""
    t_total = time.time()
    cfg_path = Path(config_path)
    cfg = load_config(cfg_path)
    root = Path(base_dir) if base_dir is not None else cfg_path.resolve().parent.parent

    tz_name = cfg["timezone"]
    seed = int(cfg["seed"])
    data_dir = root / cfg["paths"]["data_dir"]
    out_dir = out_dir_override if out_dir_override is not None else (root / cfg["paths"]["duration_out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = (out_dir / "metrics.csv") if out_dir_override is not None else (root / cfg["paths"]["metrics_csv"])

    sessions_path = sessions_override if sessions_override is not None else (data_dir / "sessions.parquet")
    dq_path = data_dir / "data_quality.json"
    gap_intervals_epoch: list[tuple[int, int]] = []
    if dq_path.exists():
        dq = json.loads(dq_path.read_text(encoding="utf-8"))
        for gi in dq.get("detected_gap_intervals", []):
            gs = int(dt.datetime.fromisoformat(gi["start"]).timestamp())
            ge = int(dt.datetime.fromisoformat(gi["end"]).timestamp())
            gap_intervals_epoch.append((gs, ge))

    avail_schema = pl.scan_parquet(sessions_path).collect_schema()
    read_cols = [
        "session_id",
        "user_id",
        "tower_id",
        "start_ts",
        "end_ts",
        "duration_sec",
        "has_location",
        "split",
        "touches_suspected_gap",
        "in_right_truncated_edge",
        "label_before_split_end",
        "duration_label_eligible",
    ]
    if "duration_label_eligible_excl_edge" in avail_schema:
        read_cols.append("duration_label_eligible_excl_edge")

    sessions = pl.read_parquet(sessions_path, columns=read_cols)
    assert sessions["session_id"].n_unique() == sessions.height

    # Таблица исключений по каждой причине (ТЗ, раздел 4.3 + правый край ноября)
    exclusions = (
        sessions.group_by("split")
        .agg(
            pl.len().alias("n_total"),
            pl.col("duration_label_eligible").sum().alias("n_evaluable"),
            (pl.col("duration_label_eligible") & (~pl.col("in_right_truncated_edge")))
            .sum()
            .alias("n_evaluable_excl_right_edge"),
            (~pl.col("label_before_split_end")).sum().alias("excluded_cross_boundary_or_outside"),
            (pl.col("label_before_split_end") & pl.col("touches_suspected_gap"))
            .sum()
            .alias("excluded_suspected_gap"),
            (pl.col("duration_label_eligible") & pl.col("in_right_truncated_edge"))
            .sum()
            .alias("flagged_right_truncated_edge"),
            (pl.col("duration_label_eligible") & (~pl.col("has_location")))
            .sum()
            .alias("evaluable_missing_coords"),
        )
        .sort("split")
    )
    exclusions.write_csv(out_dir / "duration_exclusions.csv")
    n_total_by_split = {r["split"]: int(r["n_total"]) for r in exclusions.to_dicts()}

    t_feat = time.time()
    features = build_feature_table(sessions, cfg, gap_intervals_epoch)
    feat_seconds = round(time.time() - t_feat, 2)
    print(f"[duration] Признаки построены: shape={features.shape} за {feat_seconds} с", flush=True)

    train_start = parse_local_ts(cfg["splits"]["train_start"], tz_name)
    val_select_start = parse_local_ts(cfg["splits"]["val_select_start"], tz_name)
    warmup_end = train_start + dt.timedelta(days=int(cfg["duration"]["warmup_days"]))

    # Фильтруем по duration_label_eligible ТОЛЬКО при обучении и оценке (не на этапе построения признаков).
    # Для val_es (1-15 окт) дополнительно требуем end_ts < val_select_start, чтобы сессии 15->16 окт
    # не раскрывали будущее при подборе shrinkage, early stopping и tau!
    elig = features.filter(pl.col("duration_label_eligible"))
    train_all = elig.filter(pl.col("split") == "train")
    val_all = elig.filter(pl.col("split") == "validation")
    val_es_raw = val_all.filter(pl.col("start_ts") < val_select_start)
    val_es = val_es_raw.filter(pl.col("end_ts") < val_select_start)
    val_es_excluded_cross = int(val_es_raw.height - val_es.height)
    assert (val_es["end_ts"] < val_select_start).all(), "Утечка границы 15->16 окт в val_es!"
    global_median = float(train_all["duration_sec"].median())

    # 1) Подбор плавного shrinkage (m_user, m_hour) СТРОГО на val_es (1-15 окт)
    grid = cfg["duration"]["shrinkage_grid"]
    baseline_windows = [int(w) for w in cfg["duration"]["baseline_windows_days"]]
    best_shrinkage: dict[int, tuple[float, float]] = {}
    y_ves_all = val_es["duration_sec"].to_numpy()

    for w in baseline_windows:
        best_mu = float(grid["m_user"][0])
        best_mu_mae = float("inf")
        uc_v = val_es[f"uc_{w}"].to_numpy()
        um_v = val_es[f"um_{w}"].to_numpy()
        gm_v = val_es[f"gm_{w}"].to_numpy()
        for mu in grid["m_user"]:
            p_u = smooth_user_baseline(uc_v, um_v, gm_v, global_median, float(mu))
            mae_u = float(np.abs(p_u - y_ves_all).mean())
            if mae_u < best_mu_mae:
                best_mu_mae = mae_u
                best_mu = float(mu)

        p_u_best = smooth_user_baseline(uc_v, um_v, gm_v, global_median, best_mu)
        hc_v = val_es[f"hc_{w}"].to_numpy()
        hm_v = val_es[f"hm_{w}"].to_numpy()
        best_mh = float(grid["m_hour"][0])
        best_mh_mae = float("inf")
        for mh in grid["m_hour"]:
            p_uh = smooth_user_hour_baseline(hc_v, hm_v, p_u_best, float(mh))
            mae_uh = float(np.abs(p_uh - y_ves_all).mean())
            if mae_uh < best_mh_mae:
                best_mh_mae = mae_uh
                best_mh = float(mh)
        best_shrinkage[w] = (best_mu, best_mh)

    bl_cols = []
    for w in baseline_windows:
        mu, mh = best_shrinkage[w]
        u_pred = smooth_user_baseline(
            features[f"uc_{w}"].to_numpy(),
            features[f"um_{w}"].to_numpy(),
            features[f"gm_{w}"].to_numpy(),
            global_median,
            mu,
        )
        uh_pred = smooth_user_hour_baseline(
            features[f"hc_{w}"].to_numpy(),
            features[f"hm_{w}"].to_numpy(),
            u_pred,
            mh,
        )
        bl_cols.append(pl.Series(f"baseline_user_{w}", u_pred.astype(np.float32)))
        bl_cols.append(pl.Series(f"baseline_user_hour_{w}", uh_pred.astype(np.float32)))

    features = features.with_columns(bl_cols)

    elig = features.filter(pl.col("duration_label_eligible"))
    train_all = elig.filter(pl.col("split") == "train")
    train_fit = train_all.filter(pl.col("start_ts") >= warmup_end)
    val_all = elig.filter(pl.col("split") == "validation")
    val_es = val_all.filter((pl.col("start_ts") < val_select_start) & (pl.col("end_ts") < val_select_start))
    val_select = val_all.filter(pl.col("start_ts") >= val_select_start)
    test = elig.filter(pl.col("split") == "test")
    test_excl_edge = test.filter(~pl.col("in_right_truncated_edge"))

    wide_records: list[dict[str, Any]] = []
    long_records: list[dict[str, Any]] = []

    def log_model_metrics(
        split_name: str,
        scenario: str,
        model_name: str,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        n_total: int,
        train_sec: float,
        inf_sec: float,
        add_wide: bool = True,
    ) -> dict[str, float]:
        m = compute_metrics(y_true, y_pred)
        if add_wide:
            wide_records.append(
                {
                    "split": split_name,
                    "model": model_name,
                    "n": int(len(y_true)),
                    "MAE": m["MAE"],
                    "MedianAE": m["MedianAE"],
                    "RMSE": m["RMSE"],
                    "train_seconds": round(train_sec, 2),
                    "inference_seconds": round(inf_sec, 2),
                }
            )
        for metric_name, val_num in m.items():
            long_records.append(
                {
                    "task": "session_duration",
                    "split": split_name,
                    "scenario": scenario,
                    "model": model_name,
                    "metric": metric_name,
                    "value": val_num,
                    "n_evaluable": int(len(y_true)),
                    "n_total": int(n_total),
                    "seed": seed,
                    "train_seconds": round(train_sec, 2),
                    "inference_seconds": round(inf_sec, 2),
                }
            )
        return m

    eval_splits = [
        ("val_select", val_select, val_select.height),
        ("validation", val_all, n_total_by_split.get("validation", val_all.height)),
        ("test", test, n_total_by_split.get("test", test.height)),
        ("test_excl_right_edge", test_excl_edge, test_excl_edge.height),
    ]
    preds_store: dict[str, dict[str, np.ndarray]] = {s: {} for s, _, _ in eval_splits}

    # Оценка P0 baselines
    for split_name, frame, n_tot in eval_splits:
        y = frame["duration_sec"].to_numpy()
        p_glob = np.full(len(y), global_median, dtype=np.float64)
        preds_store[split_name]["Global median"] = p_glob
        log_model_metrics(split_name, "all", "Global median", y, p_glob, n_tot, 0.0, 0.0)
        for w in baseline_windows:
            for kind in ("user", "user_hour"):
                mname = f"{kind} {w}d"
                p_bl = frame[f"baseline_{kind}_{w}"].to_numpy().astype(np.float64)
                preds_store[split_name][mname] = p_bl
                log_model_metrics(split_name, "all", mname, y, p_bl, n_tot, 0.0, 0.0)

    best_bl_row = min(
        (r for r in wide_records if r["split"] == "val_select"),
        key=lambda r: r["MAE"],
    )
    best_baseline_name = best_bl_row["model"]
    best_window = int(best_baseline_name.split()[-1][:-1]) if best_baseline_name != "Global median" else 28
    print(
        f"[duration] Лучший baseline на val_select: {best_baseline_name} "
        f"(MAE={best_bl_row['MAE']:.2f} с, shrinkage={best_shrinkage})",
        flush=True,
    )

    # 2) Матрица признаков (67 численных признаков; опционально tid)
    all_windows = [int(w) for w in cfg["duration"]["windows_days"]]
    numeric_cols: list[str] = [
        "hour",
        "weekday",
        "is_weekend",
        "hour_sin",
        "hour_cos",
        "has_location",
        *EVENT_TIME_COLS,
    ]
    for w in all_windows:
        numeric_cols.extend(
            [
                f"uc_rate_{w}",
                f"sc_rate_{w}",
                f"tc_rate_{w}",
                f"um_{w}",
                f"uavg_{w}",
                f"u10_{w}",
                f"u90_{w}",
                f"u_n3h_rate_{w}",
                f"u_zero_rate_{w}",
                f"hc_{w}",
                f"hm_{w}",
                f"whc_{w}",
                f"whm_{w}",
                f"tm_{w}",
                f"tavg_{w}",
                f"t_n3h_rate_{w}",
                f"missing_rate_{w}",
                f"gm_{w}",
            ]
        )
    for w in baseline_windows:
        numeric_cols.extend([f"baseline_user_{w}", f"baseline_user_hour_{w}"])

    cb_cfg = cfg["duration"]["catboost"]
    use_tid_cat = bool(cb_cfg.get("use_tid_cat", False))
    feature_cols = numeric_cols + (["tid"] if use_tid_cat else [])
    cat_features = ["tid"] if use_tid_cat else []

    def to_matrix(frame: pl.DataFrame) -> pd.DataFrame:
        pdf = pd.DataFrame({c: frame[c].to_numpy().astype(np.float32) for c in numeric_cols})
        if use_tid_cat:
            pdf["tid"] = frame["tid"].to_numpy().astype(str)
        return pdf

    train_limit = cb_cfg["train_limit"]
    val_es_limit = cb_cfg["val_es_limit"]

    rng = np.random.default_rng(seed)
    if train_limit is not None and train_fit.height > int(train_limit):
        tr_idx = np.sort(rng.choice(train_fit.height, size=int(train_limit), replace=False))
        tr_df = train_fit[tr_idx.tolist()]
    else:
        tr_df = train_fit

    if val_es_limit is not None and val_es.height > int(val_es_limit):
        ves_idx = np.sort(rng.choice(val_es.height, size=int(val_es_limit), replace=False))
        ves_df = val_es[ves_idx.tolist()]
    else:
        ves_df = val_es

    X_tr = to_matrix(tr_df)
    y_tr = tr_df["duration_sec"].to_numpy().astype(np.float64)
    X_ves = to_matrix(ves_df)
    y_ves_fit = ves_df["duration_sec"].to_numpy().astype(np.float64)
    print(
        f"[duration] Обучение CatBoost: train_fit={len(y_tr):,} (из {train_fit.height:,} post-warmup), "
        f"early_stop(val_es 1-15 окт)={len(y_ves_fit):,}, признаков={len(feature_cols)} (use_tid_cat={use_tid_cat})",
        flush=True,
    )

    cb_params: dict[str, Any] = dict(
        iterations=int(cb_cfg["iterations"]),
        depth=int(cb_cfg["depth"]),
        learning_rate=float(cb_cfg["learning_rate"]),
        l2_leaf_reg=float(cb_cfg["l2_leaf_reg"]),
        border_count=int(cb_cfg.get("border_count", 128)),
        random_seed=seed,
        thread_count=int(cb_cfg["thread_count"]),
        verbose=False,
        allow_writing_files=False,
        early_stopping_rounds=int(cb_cfg["early_stopping_rounds"]),
    )
    if use_tid_cat:
        cb_params["cat_features"] = cat_features
        cb_params["max_ctr_complexity"] = 1

    learning_curves: dict[str, Any] = {}
    trained_models: dict[str, tuple[CatBoostRegressor, bool, float]] = {}

    for mname, loss_fn, is_log, fname in [
        ("CatBoost log", "RMSE", True, "catboost_duration_log.cbm"),
        ("CatBoost MAE", "MAE", False, "catboost_duration_mae.cbm"),
    ]:
        t0 = time.time()
        model = CatBoostRegressor(**cb_params, loss_function=loss_fn)
        model.fit(
            X_tr,
            np.log1p(y_tr) if is_log else y_tr,
            eval_set=(X_ves, np.log1p(y_ves_fit) if is_log else y_ves_fit),
            use_best_model=True,
        )
        t_train = time.time() - t0
        model.save_model(str(out_dir / fname))
        trained_models[mname] = (model, is_log, t_train)
        lc = extract_learning_curve(model, cb_params["iterations"])
        learning_curves[mname] = lc
        print(
            f"[duration] {mname}: best_iter={lc['best_iteration']}, "
            f"trees={lc['tree_count']}/{lc['max_iterations']} (hit_limit={lc['hit_iteration_limit']}), "
            f"{t_train:.1f} с",
            flush=True,
        )

    # 3) P1: Двухэтапная модель для длинных сессий (Stage 1: P(duration >= thr); Stage 2: Short/Long эксперты)
    ts_cfg = cfg["duration"]["two_stage"]
    long_thr = float(ts_cfg["long_threshold_sec"])
    y_tr_long = (y_tr >= long_thr).astype(np.int32)
    y_ves_long = (y_ves_fit >= long_thr).astype(np.int32)

    t_ts = time.time()
    clf_params: dict[str, Any] = dict(
        loss_function="Logloss",
        eval_metric="Logloss",
        iterations=int(ts_cfg["clf_iterations"]),
        depth=int(ts_cfg["depth"]),
        learning_rate=float(ts_cfg["learning_rate"]),
        l2_leaf_reg=float(cb_cfg["l2_leaf_reg"]),
        border_count=int(cb_cfg.get("border_count", 128)),
        random_seed=seed,
        thread_count=int(cb_cfg["thread_count"]),
        verbose=False,
        allow_writing_files=False,
        early_stopping_rounds=int(ts_cfg["early_stopping_rounds"]),
    )
    if use_tid_cat:
        clf_params["cat_features"] = cat_features
        clf_params["max_ctr_complexity"] = 1

    long_clf = CatBoostClassifier(**clf_params)
    long_clf.fit(X_tr, y_tr_long, eval_set=(X_ves, y_ves_long), use_best_model=True)
    long_clf.save_model(str(out_dir / "catboost_long_classifier.cbm"))
    learning_curves["Two-stage Long Classifier"] = extract_learning_curve(long_clf, clf_params["iterations"])

    exp_params = dict(cb_params)
    exp_params["iterations"] = int(ts_cfg["expert_iterations"])
    exp_params["depth"] = int(ts_cfg["depth"])
    exp_params["learning_rate"] = float(ts_cfg["learning_rate"])
    exp_params["early_stopping_rounds"] = int(ts_cfg["early_stopping_rounds"])

    # Long expert: все длинные сессии (>= long_thr) в train_fit
    tr_long_df = train_fit.filter(pl.col("duration_sec") >= long_thr)
    ves_long_mask = y_ves_fit >= long_thr
    X_tr_long = to_matrix(tr_long_df)
    y_tr_long_val = tr_long_df["duration_sec"].to_numpy().astype(np.float64)
    long_expert = CatBoostRegressor(**exp_params, loss_function="MAE")
    long_expert.fit(
        X_tr_long,
        y_tr_long_val,
        eval_set=(X_ves.iloc[ves_long_mask], y_ves_fit[ves_long_mask]),
        use_best_model=True,
    )
    long_expert.save_model(str(out_dir / "catboost_long_expert.cbm"))
    learning_curves["Two-stage Long Expert"] = extract_learning_curve(long_expert, exp_params["iterations"])
    del X_tr_long

    # Short expert: сессии < long_thr (до short_train_limit)
    tr_short_all = train_fit.filter(pl.col("duration_sec") < long_thr)
    short_lim = int(ts_cfg["short_train_limit"])
    if tr_short_all.height > short_lim:
        s_idx = np.sort(rng.choice(tr_short_all.height, size=short_lim, replace=False))
        tr_short_df = tr_short_all[s_idx.tolist()]
    else:
        tr_short_df = tr_short_all
    ves_short_mask = ~ves_long_mask
    X_tr_short = to_matrix(tr_short_df)
    y_tr_short_val = tr_short_df["duration_sec"].to_numpy().astype(np.float64)
    short_expert = CatBoostRegressor(**exp_params, loss_function="MAE")
    short_expert.fit(
        X_tr_short,
        y_tr_short_val,
        eval_set=(X_ves.iloc[ves_short_mask], y_ves_fit[ves_short_mask]),
        use_best_model=True,
    )
    short_expert.save_model(str(out_dir / "catboost_short_expert.cbm"))
    learning_curves["Two-stage Short Expert"] = extract_learning_curve(short_expert, exp_params["iterations"])
    del X_tr_short
    ts_train_sec = time.time() - t_ts

    # Подбор оптимального порога переключения tau СТРОГО на val_es (1-15 окт)
    p_long_ves = long_clf.predict_proba(X_ves)[:, 1]
    p_short_ves = np.maximum(short_expert.predict(X_ves), 0.0)
    p_long_exp_ves = np.maximum(long_expert.predict(X_ves), 0.0)
    p_main_ves = np.maximum(trained_models["CatBoost MAE"][0].predict(X_ves), 0.0)

    best_ts_rule = ("switch_experts", 0.50)
    best_ts_mae = float("inf")
    for tau in np.linspace(0.30, 0.70, 17):
        p_sw = np.where(p_long_ves >= tau, p_long_exp_ves, p_short_ves)
        mae_sw = float(np.abs(p_sw - y_ves_fit).mean())
        if mae_sw < best_ts_mae:
            best_ts_mae = mae_sw
            best_ts_rule = ("switch_experts", float(tau))
        p_ov = np.where(p_long_ves >= tau, p_long_exp_ves, p_main_ves)
        mae_ov = float(np.abs(p_ov - y_ves_fit).mean())
        if mae_ov < best_ts_mae:
            best_ts_mae = mae_ov
            best_ts_rule = ("override_mae", float(tau))

    def predict_two_stage(X_mat: pd.DataFrame, p_main_mae: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p_l = long_clf.predict_proba(X_mat)[:, 1]
        p_l_exp = np.maximum(long_expert.predict(X_mat), 0.0)
        rule_kind, tau_val = best_ts_rule
        if rule_kind == "switch_experts":
            p_s_exp = np.maximum(short_expert.predict(X_mat), 0.0)
            return np.where(p_l >= tau_val, p_l_exp, p_s_exp), p_l
        return np.where(p_l >= tau_val, p_l_exp, p_main_mae), p_l

    print(
        f"[duration] Two-stage обучена за {ts_train_sec:.1f} с | "
        f"val_es rule={best_ts_rule[0]} (tau={best_ts_rule[1]:.3f}, MAE={best_ts_mae:.2f} с)",
        flush=True,
    )

    # Оценка всех P1-моделей на val_select, validation, test и test_excl_right_edge
    two_stage_diag: dict[str, Any] = {
        "long_threshold_sec": long_thr,
        "selected_rule": best_ts_rule[0],
        "selected_tau": round(best_ts_rule[1], 4),
        "val_es_mae": round(best_ts_mae, 4),
        "classifier_ap": {},
        "positive_rate": {},
    }

    for split_name, frame, n_tot in eval_splits:
        X_ev = to_matrix(frame)
        y_ev = frame["duration_sec"].to_numpy().astype(np.float64)
        for mname, (model, is_log, t_train) in trained_models.items():
            t_inf = time.time()
            raw_p = model.predict(X_ev)
            p = np.maximum(np.expm1(raw_p) if is_log else raw_p, 0.0)
            inf_sec = time.time() - t_inf
            assert np.isfinite(p).all()
            preds_store[split_name][mname] = p
            log_model_metrics(split_name, "all", mname, y_ev, p, n_tot, t_train, inf_sec)

        t_inf_ts = time.time()
        p_ts, p_long_prob = predict_two_stage(X_ev, preds_store[split_name]["CatBoost MAE"])
        inf_ts_sec = time.time() - t_inf_ts
        preds_store[split_name]["Two-stage Long/Short"] = p_ts
        log_model_metrics(
            split_name,
            "all",
            "Two-stage Long/Short",
            y_ev,
            p_ts,
            n_tot,
            ts_train_sec + (trained_models["CatBoost MAE"][2] if best_ts_rule[0] == "override_mae" else 0.0),
            inf_ts_sec,
        )
        y_long_ev = (y_ev >= long_thr).astype(np.int8)
        two_stage_diag["classifier_ap"][split_name] = round(compute_average_precision(y_long_ev, p_long_prob), 4)
        two_stage_diag["positive_rate"][split_name] = round(float(y_long_ev.mean()), 4)
        del X_ev

    # Выбор финальной модели СТРОГО по MAE на val_select (16-31 окт)
    winner_row = min(
        (r for r in wide_records if r["split"] == "val_select"),
        key=lambda r: r["MAE"],
    )
    winner = winner_row["model"]
    print(f"[duration] Победитель по MAE на val_select (16-31 окт): {winner} (MAE={winner_row['MAE']:.2f} с)", flush=True)

    # 4) P2: Квантильный прогноз P10/P50/P90 — CatBoost MultiQuantile + подробная диагностика CQR
    q_cfg = cfg["duration"]["quantiles"]
    alphas = np.array(q_cfg["alphas"], dtype=np.float64)
    assert len(alphas) == 3 and np.all(np.diff(alphas) > 0), f"Ожидалось 3 возрастающих квантиля, получено {alphas}"
    alpha_str = ",".join(f"{a:g}" for a in alphas)
    q_limit = q_cfg["train_limit"]
    if q_limit is not None and train_fit.height > int(q_limit):
        q_idx = np.sort(rng.choice(train_fit.height, size=int(q_limit), replace=False))
        q_tr_df = train_fit[q_idx.tolist()]
        X_qtr = to_matrix(q_tr_df)
        y_qtr = q_tr_df["duration_sec"].to_numpy().astype(np.float64)
    else:
        # При quantiles.train_limit = null используем ПОЛНЫЙ train_fit (не подвыборку catboost.train_limit!)
        X_qtr = to_matrix(train_fit)
        y_qtr = train_fit["duration_sec"].to_numpy().astype(np.float64)

    q_params: dict[str, Any] = dict(
        loss_function=f"MultiQuantile:alpha={alpha_str}",
        iterations=int(q_cfg["iterations"]),
        depth=int(q_cfg["depth"]),
        learning_rate=float(q_cfg["learning_rate"]),
        l2_leaf_reg=float(cb_cfg["l2_leaf_reg"]),
        border_count=int(cb_cfg.get("border_count", 128)),
        random_seed=seed,
        thread_count=int(cb_cfg["thread_count"]),
        verbose=False,
        allow_writing_files=False,
        early_stopping_rounds=int(q_cfg["early_stopping_rounds"]),
    )
    if use_tid_cat:
        q_params["cat_features"] = cat_features
        q_params["max_ctr_complexity"] = 1

    t_q = time.time()
    q_model = CatBoostRegressor(**q_params)
    q_model.fit(X_qtr, y_qtr, eval_set=(X_ves, y_ves_fit), use_best_model=True)
    q_train_sec = time.time() - t_q
    q_model.save_model(str(out_dir / "catboost_duration_quantiles.cbm"))
    q_lc = extract_learning_curve(q_model, q_params["iterations"])
    learning_curves["CatBoost MultiQuantile"] = q_lc
    print(
        f"[duration] CatBoost MultiQuantile: best_iter={q_lc['best_iteration']}, "
        f"trees={q_lc['tree_count']}/{q_lc['max_iterations']}, {q_train_sec:.1f} с",
        flush=True,
    )
    del X_tr, X_ves, X_qtr

    # Конформная калибровка (CQR) СТРОГО на val_select (16-31 окт) с полной диагностикой
    X_vsel = to_matrix(val_select)
    q_vsel_raw = np.sort(np.maximum(q_model.predict(X_vsel), 0.0), axis=1)
    y_vsel = val_select["duration_sec"].to_numpy().astype(np.float64)
    cqr_scores = np.maximum(q_vsel_raw[:, 0] - y_vsel, y_vsel - q_vsel_raw[:, 2])
    nom_cov = float(q_cfg["nominal_coverage"])
    n_cal = len(cqr_scores)
    conf_level = min(1.0, float(np.ceil((n_cal + 1) * nom_cov) / n_cal))
    # Точная конечномерная порядковая статистика CQR (Romano et al., 2019): method="higher"
    raw_cqr_delta = float(np.quantile(cqr_scores, conf_level, method="higher"))
    cons_cqr_delta = max(0.0, raw_cqr_delta)
    raw_vsel_cov = float(((y_vsel >= q_vsel_raw[:, 0]) & (y_vsel <= q_vsel_raw[:, 2])).mean())
    raw_vsel_width = float((q_vsel_raw[:, 2] - q_vsel_raw[:, 0]).mean())
    del X_vsel

    def apply_cqr(q_raw: np.ndarray, delta: float) -> np.ndarray:
        q_out = q_raw.copy()
        q_out[:, 0] = np.clip(q_raw[:, 0] - delta, 0.0, q_raw[:, 1])
        q_out[:, 2] = np.maximum(q_raw[:, 2] + delta, q_raw[:, 1])
        return q_out

    global_q = np.quantile(train_all["duration_sec"].to_numpy(), alphas)
    q_records = []
    q_preds_by_split: dict[str, np.ndarray] = {}
    mu_best, _ = best_shrinkage[best_window]
    selected_q_model_name = "CatBoost MultiQuantile + CQR (conservative)"

    for split_name, frame, _ in [("val_select", val_select, 0), ("validation", val_all, 0), ("test", test, 0)]:
        yq = frame["duration_sec"].to_numpy().astype(np.float64)
        uc_q = frame[f"uc_{best_window}"].to_numpy()
        hist_q = np.column_stack(
            [
                frame[f"u10_{best_window}"].to_numpy(),
                frame[f"um_{best_window}"].to_numpy(),
                frame[f"u90_{best_window}"].to_numpy(),
            ]
        )
        wt = (uc_q / (uc_q + mu_best))[:, None]
        hist_q = np.where(np.isfinite(hist_q), hist_q, global_q)
        emp_q = wt * hist_q + (1.0 - wt) * global_q

        X_qev = to_matrix(frame)
        cb_q = np.sort(np.maximum(q_model.predict(X_qev), 0.0), axis=1)
        cb_q_signed = apply_cqr(cb_q, raw_cqr_delta)
        cb_q_cons = apply_cqr(cb_q, cons_cqr_delta)
        del X_qev

        q_preds_by_split[split_name] = cb_q_cons

        for qname, qpred in [
            ("Global quantiles", np.broadcast_to(global_q, emp_q.shape)),
            ("User quantiles", emp_q),
            ("CatBoost MultiQuantile (raw)", cb_q),
            ("CatBoost MultiQuantile + CQR (signed)", cb_q_signed),
            ("CatBoost MultiQuantile + CQR (conservative)", cb_q_cons),
        ]:
            err_q = yq[:, None] - qpred
            pb = np.maximum(alphas * err_q, (alphas - 1.0) * err_q).mean(axis=0)
            cov = float(((yq >= qpred[:, 0]) & (yq <= qpred[:, 2])).mean())
            q_records.append(
                {
                    "split": split_name,
                    "model": qname,
                    "n": int(len(yq)),
                    "pinball_P10": float(pb[0]),
                    "pinball_P50": float(pb[1]),
                    "pinball_P90": float(pb[2]),
                    "coverage_P10_P90": cov,
                    "mean_width_sec": float((qpred[:, 2] - qpred[:, 0]).mean()),
                }
            )

    qm_df = pl.DataFrame(q_records)
    qm_df.write_csv(out_dir / "duration_quantile_metrics.csv")

    cqr_q_probs = [0.50, 0.75, 0.78, 0.79, 0.80, 0.81, 0.85, 0.90]
    cqr_diag = {
        "calibration_split": "val_select (2014-10-16..2014-10-31)",
        "n_calibration": int(n_cal),
        "nominal_coverage": nom_cov,
        "conformal_quantile_level": round(conf_level, 6),
        "val_select_raw_coverage": round(raw_vsel_cov, 6),
        "val_select_raw_width_sec": round(raw_vsel_width, 2),
        "raw_cqr_delta_sec": round(raw_cqr_delta, 4),
        "conservative_cqr_delta_sec": round(cons_cqr_delta, 4),
        "cqr_score_quantiles": {
            f"q{int(p*100)}": round(float(np.quantile(cqr_scores, p)), 4) for p in cqr_q_probs
        },
        "share_negative_or_zero_scores": round(float((cqr_scores <= 0.0).mean()), 6),
        "explanation": (
            f"На калибровочной выборке val_select (n={n_cal:,}) сырая модель CatBoost MultiQuantile "
            f"уже достигла покрытия {raw_vsel_cov:.2%} >= {nom_cov:.0%}, поэтому 80-й квантиль "
            f"неконформности s=max(q10-y, y-q90) составил {raw_cqr_delta:.2f} с (<= 0). "
            f"Консервативный CQR (delta=max(0, q_80)={cons_cqr_delta:.2f} с) сохраняет уже валидные "
            f"интервалы без искусственного сужения, а подписанный CQR (signed, delta={raw_cqr_delta:.2f} с) "
            f"приведён рядом для сравнения."
            if raw_cqr_delta <= 0.0
            else f"На val_select сырое покрытие составило {raw_vsel_cov:.2%} < {nom_cov:.0%}, "
            f"CQR расширил границы на delta={raw_cqr_delta:.2f} с."
        ),
    }
    (out_dir / "cqr_diagnostics.json").write_text(
        json.dumps(cqr_diag, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[duration] CQR диагностика: raw_cov(val_select)={raw_vsel_cov:.4f}, raw_delta={raw_cqr_delta:.2f} с, cons_delta={cons_cqr_delta:.2f} с", flush=True)

    # 5) Детальная диагностика ошибок на test: децили и сегменты
    y_test = test["duration_sec"].to_numpy().astype(np.float64)
    p_win = preds_store["test"][winner]
    p_bl = preds_store["test"][best_baseline_name]
    p_glob = preds_store["test"]["Global median"]
    p_ts_test = preds_store["test"]["Two-stage Long/Short"]

    edges = np.quantile(y_test, np.linspace(0.0, 1.0, 11))
    dec = np.searchsorted(edges[1:-1], y_test, side="right") + 1
    dec_rows = []
    for d_i in range(1, 11):
        mask = dec == d_i
        if mask.any():
            dec_rows.append(
                {
                    "decile": d_i,
                    "n": int(mask.sum()),
                    "actual_min": int(y_test[mask].min()),
                    "actual_max": int(y_test[mask].max()),
                    "actual_mean": float(y_test[mask].mean()),
                    "pred_mean": float(p_win[mask].mean()),
                    "baseline_MAE": compute_metrics(y_test[mask], p_bl[mask])["MAE"],
                    "two_stage_MAE": compute_metrics(y_test[mask], p_ts_test[mask])["MAE"],
                    **compute_metrics(y_test[mask], p_win[mask]),
                }
            )
    pl.DataFrame(dec_rows).write_csv(out_dir / "duration_deciles.csv")

    train_users = set(train_all["user_id"].unique().to_list())
    train_tower_counts = train_all.filter(pl.col("tid") != 0).group_by("tid").len()
    train_towers = set(train_tower_counts["tid"].to_list())
    rare_towers = set(train_tower_counts.filter(pl.col("len") < 100)["tid"].to_list())

    test_uids = test["user_id"].to_numpy()
    test_tids = test["tid"].to_numpy()
    has_loc = test["has_location"].to_numpy()
    cold_user_28 = test["uc_rate_28"].to_numpy() == 0.0
    unseen_user = ~np.isin(test_uids, list(train_users))
    unseen_tower = has_loc & (~np.isin(test_tids, list(train_towers)))
    cold_tower_28 = has_loc & (test["tc_rate_28"].to_numpy() == 0.0)
    rare_tower = has_loc & np.isin(test_tids, list(rare_towers))
    right_edge = test["in_right_truncated_edge"].to_numpy()

    segment_defs = [
        ("All test", np.ones(len(y_test), dtype=bool)),
        ("Cold user: no 28d history", cold_user_28),
        ("Warm user: 28d history", ~cold_user_28),
        ("Unseen user in train", unseen_user),
        ("Seen user in train", ~unseen_user),
        ("Unseen tower in train", unseen_tower),
        ("Cold tower: no 28d history", cold_tower_28),
        ("Rare tower (<100 train sessions)", rare_tower),
        ("Missing coordinates", ~has_loc),
        ("Known coordinates", has_loc),
        ("Zero duration", y_test == 0),
        ("Near 3h (179-181 min)", (y_test >= 10740) & (y_test <= 10860)),
        ("Right-truncated edge (Nov 30 21-24h)", right_edge),
        ("Main November (excl. right edge)", ~right_edge),
    ]

    seg_rows = []
    for label, mask in segment_defs:
        cnt = int(mask.sum())
        if cnt == 0:
            seg_rows.append(
                {
                    "segment": label,
                    "n": 0,
                    "share_pct": 0.0,
                    "actual_mean": np.nan,
                    "global_MAE": np.nan,
                    "baseline_MAE": np.nan,
                    "two_stage_MAE": np.nan,
                    "MAE": np.nan,
                    "MedianAE": np.nan,
                    "RMSE": np.nan,
                    "gain_vs_baseline_pct": np.nan,
                }
            )
            continue
        mw = compute_metrics(y_test[mask], p_win[mask])
        mb = compute_metrics(y_test[mask], p_bl[mask])
        mg = compute_metrics(y_test[mask], p_glob[mask])
        mts = compute_metrics(y_test[mask], p_ts_test[mask])
        gain = (mb["MAE"] - mw["MAE"]) / mb["MAE"] * 100.0 if mb["MAE"] > 0 else 0.0
        seg_rows.append(
            {
                "segment": label,
                "n": cnt,
                "share_pct": round(cnt / len(y_test) * 100.0, 3),
                "actual_mean": float(y_test[mask].mean()),
                "global_MAE": mg["MAE"],
                "baseline_MAE": mb["MAE"],
                "two_stage_MAE": mts["MAE"],
                **mw,
                "gain_vs_baseline_pct": round(gain, 2),
            }
        )
        if label in {
            "Unseen user in train",
            "Cold tower: no 28d history",
            "Missing coordinates",
            "Near 3h (179-181 min)",
            "Main November (excl. right edge)",
        }:
            log_model_metrics("test", label, winner, y_test[mask], p_win[mask], cnt, 0.0, 0.0, add_wide=False)
            log_model_metrics("test", label, best_baseline_name, y_test[mask], p_bl[mask], cnt, 0.0, 0.0, add_wide=False)

    pl.DataFrame(seg_rows).write_csv(out_dir / "duration_segments.csv")

    # 6) P2: Мониторинг качества прогнозов во времени (по дням и часам, окт + ноя)
    mon_cfg = cfg["duration"]["monitoring"]
    mon_frames = []
    for sp_name, frame in [("validation", val_all), ("test", test)]:
        q_sp = q_preds_by_split[sp_name]
        mon_frames.append(
            frame.select("day", "hour", "split", "duration_sec", "has_location", "in_right_truncated_edge")
            .with_columns(
                pl.Series("pred", preds_store[sp_name][winner]),
                pl.Series("pred_bl", preds_store[sp_name][best_baseline_name]),
                pl.Series("p10", q_sp[:, 0]),
                pl.Series("p90", q_sp[:, 2]),
            )
        )
    mon_all = pl.concat(mon_frames).with_columns(
        (pl.col("pred") - pl.col("duration_sec")).alias("err"),
        (pl.col("pred") - pl.col("duration_sec")).abs().alias("ae"),
        (pl.col("pred_bl") - pl.col("duration_sec")).abs().alias("ae_bl"),
        ((pl.col("duration_sec") >= pl.col("p10")) & (pl.col("duration_sec") <= pl.col("p90"))).cast(pl.Float64).alias("in_pi"),
        (pl.col("p90") - pl.col("p10")).alias("pi_width"),
        pl.col("duration_sec").is_between(10740, 10860).cast(pl.Float64).alias("is_n3h"),
    )

    daily_mon = (
        mon_all.group_by("day", "split")
        .agg(
            pl.len().alias("n"),
            pl.col("duration_sec").mean().alias("actual_mean"),
            pl.col("pred").mean().alias("pred_mean"),
            pl.col("err").mean().alias("bias_sec"),
            pl.col("ae").mean().alias("MAE"),
            pl.col("ae_bl").mean().alias("baseline_MAE"),
            (pl.col("err").pow(2).mean().sqrt()).alias("RMSE"),
            pl.col("in_pi").mean().alias("coverage_P10_P90"),
            pl.col("pi_width").mean().alias("mean_width_sec"),
            ((~pl.col("has_location")).mean() * 100.0).alias("missing_coords_pct"),
            (pl.col("is_n3h").mean() * 100.0).alias("near_3h_pct"),
        )
        .with_columns(
            ((pl.col("baseline_MAE") - pl.col("MAE")) / pl.col("baseline_MAE") * 100.0).alias("gain_vs_baseline_pct")
        )
        .sort("day")
    )

    # Пороги мониторинга фиксируются СТРОГО на val_select (16–31 окт)
    ref_days = daily_mon.filter(pl.col("day") >= val_select_start.date()).filter(pl.col("split") == "validation")
    ref_mae_median = float(ref_days["MAE"].median())
    ref_bias_median = float(ref_days["bias_sec"].median())
    mae_alert_thr = ref_mae_median * (1.0 + float(mon_cfg["mae_drift_rel_threshold"]))
    cov_alert_thr = float(mon_cfg["min_coverage_threshold"])
    bias_shift_thr = float(mon_cfg.get("max_abs_bias_shift_sec", 150.0))

    daily_mon = daily_mon.with_columns(
        (pl.col("bias_sec") - ref_bias_median).alias("bias_shift_sec"),
    ).with_columns(
        (pl.col("MAE") > mae_alert_thr).alias("mae_alert"),
        (pl.col("coverage_P10_P90") < cov_alert_thr).alias("coverage_alert"),
        (pl.col("bias_shift_sec").abs() > bias_shift_thr).alias("bias_alert"),
    ).with_columns(
        (pl.col("mae_alert") | pl.col("coverage_alert") | pl.col("bias_alert")).alias("any_alert")
    )
    daily_mon.write_csv(out_dir / "duration_monitoring_daily.csv")

    hourly_mon = (
        mon_all.group_by("split", "hour")
        .agg(
            pl.len().alias("n"),
            pl.col("duration_sec").mean().alias("actual_mean"),
            pl.col("pred").mean().alias("pred_mean"),
            pl.col("err").mean().alias("bias_sec"),
            pl.col("ae").mean().alias("MAE"),
            pl.col("ae_bl").mean().alias("baseline_MAE"),
            pl.col("in_pi").mean().alias("coverage_P10_P90"),
        )
        .sort("split", "hour")
    )
    hourly_mon.write_csv(out_dir / "duration_monitoring_hourly.csv")

    test_alerts = daily_mon.filter((pl.col("split") == "test") & pl.col("any_alert"))
    print(
        f"[duration] Мониторинг: ref_MAE(16-31 окт)={ref_mae_median:.1f} с, ref_bias={ref_bias_median:.1f} с, "
        f"пороги MAE>{mae_alert_thr:.1f} с, cov<{cov_alert_thr:.0%}, |bias_shift|>{bias_shift_thr:.0f} с | "
        f"дней с алертом в ноябре: {test_alerts.height} из 30",
        flush=True,
    )

    # 7) Сохранение таблиц метрик (upsert в общий metrics.csv), кривых обучения, прогнозов, конфига и манифеста
    wide_df = pl.DataFrame(wide_records).sort("split", "MAE")
    wide_df.write_csv(out_dir / "duration_metrics.csv")
    long_df = pl.DataFrame(long_records)
    upsert_metrics_csv(long_df, metrics_path, task_name="session_duration")

    (out_dir / "learning_curves.json").write_text(
        json.dumps(learning_curves, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    test_cqr_q = q_preds_by_split["test"]
    pred_df = (
        test.select(
            "session_id",
            pl.col("start_ts").alias("prediction_ts"),
            pl.col("duration_sec").alias("actual_duration_sec"),
        )
        .with_columns(
            pl.Series("predicted_duration_sec", p_win),
            pl.lit(winner).alias("model"),
            pl.Series("p10_sec", test_cqr_q[:, 0]),
            pl.Series("p50_sec", test_cqr_q[:, 1]),
            pl.Series("p90_sec", test_cqr_q[:, 2]),
        )
        .sort("prediction_ts", "session_id")
    )
    assert pred_df.height == test.height and pred_df["session_id"].n_unique() == test.height
    assert float(pred_df["predicted_duration_sec"].min()) >= 0.0
    write_parquet_atomic(pred_df, out_dir / "duration_predictions.parquet")

    # Важность признаков основной модели CatBoost MAE
    mae_model = trained_models["CatBoost MAE"][0]
    imp_df = pl.DataFrame(
        {
            "feature": mae_model.feature_names_,
            "importance": mae_model.get_feature_importance().tolist(),
        }
    ).sort("importance", descending=True)
    imp_df.write_csv(out_dir / "duration_feature_importance.csv")

    summary_cfg = {
        "selected_model": winner,
        "selected_quantile_model": selected_q_model_name,
        "quantiles_alphas": [float(a) for a in alphas],
        "best_baseline": best_baseline_name,
        "best_baseline_window_days": best_window,
        "tuned_shrinkage": {str(k): {"m_user": v[0], "m_hour": v[1]} for k, v in best_shrinkage.items()},
        "warmup_days": int(cfg["duration"]["warmup_days"]),
        "windows_days": all_windows,
        "n_features": len(feature_cols),
        "use_tid_cat": use_tid_cat,
        "feature_columns": feature_cols,
        "train_fit_sample": int(len(y_tr)),
        "train_fit_total_post_warmup": int(train_fit.height),
        "val_es_sample": int(len(y_ves_fit)),
        "val_es_total_strict": int(val_es.height),
        "val_es_excluded_cross_oct15_16": val_es_excluded_cross,
        "val_select_n": int(val_select.height),
        "global_median": global_median,
        "learning_summary": {
            k: {
                "best_iteration": v["best_iteration"],
                "tree_count": v["tree_count"],
                "max_iterations": v["max_iterations"],
                "hit_iteration_limit": v["hit_iteration_limit"],
                "best_val_loss": round(v["best_val_loss"], 4),
            }
            for k, v in learning_curves.items()
        },
        "two_stage_diagnostics": two_stage_diag,
        "cqr_diagnostics": {k: v for k, v in cqr_diag.items() if k != "explanation"},
        "monitoring_thresholds": {
            "ref_val_select_median_mae": round(ref_mae_median, 2),
            "ref_val_select_median_bias_sec": round(ref_bias_median, 2),
            "mae_alert_threshold": round(mae_alert_thr, 2),
            "min_coverage_threshold": cov_alert_thr,
            "max_abs_bias_shift_sec": bias_shift_thr,
            "test_alert_days": int(test_alerts.height),
        },
        "seed": seed,
        "catboost_params": cb_params,
        "feature_engineering_seconds": feat_seconds,
        "total_seconds": round(time.time() - t_total, 2),
        "top_feature_importance": imp_df.head(15).to_dicts(),
    }
    (out_dir / "duration_model_config.json").write_text(
        json.dumps(summary_cfg, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Манифест воспроизводимости (SHA-256 всех входов и выходов)
    output_names = [
        "catboost_duration_log.cbm",
        "catboost_duration_mae.cbm",
        "catboost_long_classifier.cbm",
        "catboost_long_expert.cbm",
        "catboost_short_expert.cbm",
        "catboost_duration_quantiles.cbm",
        "duration_predictions.parquet",
        "duration_metrics.csv",
        "metrics.csv",
        "duration_exclusions.csv",
        "duration_segments.csv",
        "duration_deciles.csv",
        "duration_quantile_metrics.csv",
        "duration_feature_importance.csv",
        "duration_monitoring_daily.csv",
        "duration_monitoring_hourly.csv",
        "learning_curves.json",
        "cqr_diagnostics.json",
        "duration_model_config.json",
    ]
    def _rel_posix(p: Path) -> str:
        try:
            return p.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            return p.name

    run_manifest = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "seed": seed,
        "selected_model": winner,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "polars": pl.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "catboost": catboost.__version__,
            "numba": numba.__version__,
        },
        "inputs": {
            "config": {"path": _rel_posix(cfg_path), "sha256": file_sha256(cfg_path)},
            "sessions": {"path": _rel_posix(sessions_path), "size_bytes": sessions_path.stat().st_size, "sha256": file_sha256(sessions_path)},
            "code_duration": {"path": _rel_posix(Path(__file__)), "sha256": file_sha256(Path(__file__))},
        },
        "outputs": {
            name: {
                "size_bytes": (out_dir / name).stat().st_size,
                "sha256": file_sha256(out_dir / name),
            }
            for name in output_names
            if (out_dir / name).exists()
        },
    }
    (out_dir / "run_manifest.json").write_text(
        json.dumps(run_manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Автоматическая сверка всех артефактов и метрик
    verify_res = verify_duration_artifacts(out_dir, metrics_path)
    print(f"[duration] Автосверка манифеста и метрик: OK ({verify_res['checked_outputs']} файлов проверено)", flush=True)

    test_win = next(r for r in wide_records if r["split"] == "test" and r["model"] == winner)
    test_bl = next(r for r in wide_records if r["split"] == "test" and r["model"] == best_baseline_name)
    test_gl = next(r for r in wide_records if r["split"] == "test" and r["model"] == "Global median")
    test_ts = next(r for r in wide_records if r["split"] == "test" and r["model"] == "Two-stage Long/Short")
    print(
        f"[duration] ИТОГ на ноябре (test, n={test.height:,}):\n"
        f"  Global median        : MAE={test_gl['MAE']:.2f} с | MedAE={test_gl['MedianAE']:.2f} | RMSE={test_gl['RMSE']:.2f}\n"
        f"  {best_baseline_name:20s} : MAE={test_bl['MAE']:.2f} с | MedAE={test_bl['MedianAE']:.2f} | RMSE={test_bl['RMSE']:.2f}\n"
        f"  Two-stage Long/Short : MAE={test_ts['MAE']:.2f} с | MedAE={test_ts['MedianAE']:.2f} | RMSE={test_ts['RMSE']:.2f}\n"
        f"  {winner:20s} : MAE={test_win['MAE']:.2f} с | MedAE={test_win['MedianAE']:.2f} | RMSE={test_win['RMSE']:.2f}\n"
        f"  Снижение MAE vs baseline: {(test_bl['MAE'] - test_win['MAE']) / test_bl['MAE'] * 100:.2f}% | "
        f"vs Global: {(test_gl['MAE'] - test_win['MAE']) / test_gl['MAE'] * 100:.2f}%\n"
        f"  Общее время: {summary_cfg['total_seconds']} с",
        flush=True,
    )
    return summary_cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Прогноз длительности сессии Shanghai Telecom")
    parser.add_argument("--config", default="configs/default.yaml", help="Путь к YAML-конфигу")
    parser.add_argument(
        "--sessions",
        default=None,
        help="Опциональный путь к sessions.parquet (например, sample_sessions.parquet для smoke-test)",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Опциональная папка для сохранения результатов (чтобы не перезаписывать results_duration)",
    )
    args = parser.parse_args()
    run_duration(
        args.config,
        sessions_override=Path(args.sessions) if args.sessions else None,
        out_dir_override=Path(args.out_dir) if args.out_dir else None,
    )


if __name__ == "__main__":
    main()

"""Модуль 1 (Участник 1): подготовка общих данных для команды.

Запуск:
    python -m src.prepare_data --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import os
import platform
import re
import sys
import time
import zipfile
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import yaml


def file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


EXPECTED_RAW_COLS = [
    "month",
    "date",
    "start_ts",
    "end_ts",
    "lat",
    "lon",
    "user_id",
    "duration_sec",
]
SOURCE_DEDUP_COLS = ["month", "date", "start_ts", "end_ts", "lat", "lon", "user_id"]


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def load_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    extends = cfg.pop("extends", None)
    if extends:
        parent_path = (path.parent / extends).resolve()
        parent_cfg = load_config(parent_path)
        cfg = _deep_merge(parent_cfg, cfg)
    return cfg


def parse_local_ts(ts_str: str, tz_name: str) -> dt.datetime:
    return dt.datetime.fromisoformat(ts_str).replace(tzinfo=ZoneInfo(tz_name))


def chrono_file_key(path: Path | str) -> tuple[int, int, str]:
    """Хронологический ключ сортировки файлов вида data_6.1~6.15.parquet / .xlsx."""
    name = Path(path).stem
    m = re.search(r"(\d+)\.(\d+)", name)
    if m:
        return (int(m.group(1)), int(m.group(2)), name)
    return (999, 999, name)


def convert_archive_to_parquet(archive_path: Path, parquet_dir: Path) -> list[Path]:
    """Конвертирует 12 Excel-файлов из архива в Parquet (однократно)."""
    parquet_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(parquet_dir.glob("*.parquet"), key=chrono_file_key)
    if len(existing) == 12:
        return existing

    if not archive_path.exists():
        raise FileNotFoundError(
            f"Не найдено 12 parquet-файлов в {parquet_dir} и отсутствует архив {archive_path}"
        )

    import pandas as pd
    from python_calamine import CalamineWorkbook

    with zipfile.ZipFile(archive_path) as zf:
        excel_names = sorted(
            (n for n in zf.namelist() if n.lower().endswith(".xlsx")),
            key=chrono_file_key,
        )
        assert len(excel_names) == 12, f"Ожидалось 12 xlsx-файлов, найдено {len(excel_names)}"
        for name in excel_names:
            dest = parquet_dir / f"{Path(name).stem}.parquet"
            if dest.exists():
                continue
            wb = CalamineWorkbook.from_filelike(io.BytesIO(zf.read(name)))
            rows = wb.get_sheet_by_index(0).to_python()
            assert rows[0] == [
                "month",
                "date",
                "start time",
                "end time",
                "latitude",
                "longitude",
                "user id",
            ], f"Неожиданная схема заголовка в {name}: {rows[0]}"
            frame = pd.DataFrame(
                rows[1:],
                columns=["month", "date", "start_ts", "end_ts", "lat", "lon", "user_id"],
            )
            for col in ["month", "date", "lat", "lon"]:
                frame[col] = pd.to_numeric(frame[col], errors="coerce")
            for col in ["start_ts", "end_ts"]:
                frame[col] = pd.to_datetime(frame[col], errors="coerce").dt.round("s")
            frame["user_id"] = frame["user_id"].replace("", None).astype("string")
            frame["duration_sec"] = (frame["end_ts"] - frame["start_ts"]).dt.total_seconds()
            frame.to_parquet(dest, index=False, compression="zstd")
            del rows, frame, wb

    return sorted(parquet_dir.glob("*.parquet"), key=chrono_file_key)


def build_coverage_15min(
    d: pl.DataFrame,
    train_start: dt.datetime,
    val_start: dt.datetime,
    end: dt.datetime,
    tz_name: str,
    bin_minutes: int = 15,
    rel_drop_threshold: float = 0.20,
    min_abs_starts: int = 50,
    right_edge_hours: int = 3,
) -> pl.DataFrame:
    """Алгоритмически строит 15-минутную карту покрытия по медиане train для каждого часа суток."""
    step = dt.timedelta(minutes=bin_minutes)
    last_bin = end - step
    full_bins = pl.DataFrame(
        {
            "bin_start": pl.datetime_range(
                train_start,
                last_bin,
                interval=f"{bin_minutes}m",
                eager=True,
                time_unit="ns",
                time_zone=tz_name,
            )
        }
    )

    obs = (
        d.filter((pl.col("start_ts") >= train_start) & (pl.col("start_ts") < end))
        .group_by(pl.col("start_ts").dt.truncate(f"{bin_minutes}m").alias("bin_start"))
        .agg(
            pl.len().alias("session_starts"),
            pl.col("user_id").n_unique().alias("unique_users"),
            pl.col("tower_id").drop_nulls().n_unique().alias("active_points"),
        )
    )

    cov = (
        full_bins.join(obs, on="bin_start", how="left")
        .with_columns(
            pl.col("session_starts").fill_null(0).cast(pl.UInt32),
            pl.col("unique_users").fill_null(0).cast(pl.UInt32),
            pl.col("active_points").fill_null(0).cast(pl.UInt32),
            pl.col("bin_start").dt.hour().cast(pl.Int8).alias("hour"),
        )
    )

    # Пороги рассчитываются строго на train (июнь-сентябрь), без утечки из val/test
    train_hourly_ref = (
        cov.filter(pl.col("bin_start") < val_start)
        .group_by("hour")
        .agg(pl.col("session_starts").median().alias("train_hour_median_starts"))
    )

    right_edge_start = end - dt.timedelta(hours=right_edge_hours)

    cov = (
        cov.join(train_hourly_ref, on="hour", how="left")
        .with_columns(
            (pl.col("session_starts") / pl.col("train_hour_median_starts").clip(lower_bound=1.0))
            .alias("relative_activity"),
            (pl.col("bin_start") >= right_edge_start).alias("is_right_truncated_edge"),
        )
        .with_columns(
            (
                (~pl.col("is_right_truncated_edge"))
                & (
                    (pl.col("session_starts") < min_abs_starts)
                    | (pl.col("relative_activity") < rel_drop_threshold)
                )
            ).alias("is_suspected_gap")
        )
        .with_columns(
            pl.when(pl.col("is_suspected_gap"))
            .then(pl.lit("suspected_data_gap"))
            .when(pl.col("is_right_truncated_edge"))
            .then(pl.lit("right_truncated_edge"))
            .otherwise(pl.lit("observed_nominal"))
            .alias("observation_status")
        )
        .sort("bin_start")
    )
    return cov


def clean_and_prepare(
    raw: pl.DataFrame,
    cfg: dict[str, Any],
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame, dict[str, Any]]:
    """Основная чистая трансформация: валидация, очистка, справочник точек, покрытие и разбиение."""
    tz_name = cfg["timezone"]
    sp = cfg["splits"]
    train_start = parse_local_ts(sp["train_start"], tz_name)
    val_start = parse_local_ts(sp["val_start"], tz_name)
    test_start = parse_local_ts(sp["test_start"], tz_name)
    end = parse_local_ts(sp["end"], tz_name)

    dp = cfg["data_preparation"]
    gb = dp["geo_box"]
    cov_cfg = dp["coverage"]

    rows_before = raw.height
    quality: dict[str, Any] = {
        "rows_before": rows_before,
        "rules": {},
        "assumptions": {
            "timezone": tz_name,
            "timestamp_semantics": (
                "naive input interpreted as Shanghai local wall time (not confirmed by source)"
            ),
            "duplicate_policy": (
                "keep first in chronological file and row order; exact equality of 7 source fields"
            ),
            "geo_box": (
                f"diagnostic only, {gb['lat_min']}–{gb['lat_max']} N, "
                f"{gb['lon_min']}–{gb['lon_max']} E"
            ),
            "coverage": (
                f"algorithmic 15-min drop detection on train hourly medians "
                f"(<{cov_cfg['relative_drop_threshold']:.0%} of train median or "
                f"<{cov_cfg['min_abs_starts_threshold']} starts/15m); "
                f"last {cov_cfg['right_edge_hours']}h of Nov 30 flagged as right_truncated_edge"
            ),
            "right_edge_policy": (
                "duration_label_eligible retains Nov 30 21:00–23:59 (3,676 rows, 0.33% of test) "
                "for strict end_ts < END comparability; duration_label_eligible_excl_edge excludes "
                "this right-truncated edge and is reported separately as test_excl_right_edge"
            ),
        },
    }
    rules = quality["rules"]

    # 1. Полные дубликаты
    d = raw.unique(subset=SOURCE_DEDUP_COLS, keep="first", maintain_order=True)
    rules["exact_duplicates_removed"] = rows_before - d.height

    # 2. Отсутствующий user_id или timestamps
    bad = (
        pl.col("user_id").is_null()
        | pl.col("user_id").str.strip_chars().eq("")
        | pl.col("start_ts").is_null()
        | pl.col("end_ts").is_null()
    )
    before = d.height
    d = d.filter(~bad)
    rules["missing_id_or_time_removed"] = before - d.height

    # 3. Отрицательная длительность
    before = d.height
    d = d.filter(pl.col("end_ts") >= pl.col("start_ts"))
    rules["negative_duration_removed"] = before - d.height

    # 4. Таймзона, целочисленные типы month/date и пересчёт duration_sec
    d = d.with_columns(
        pl.col("start_ts").dt.replace_time_zone(tz_name),
        pl.col("end_ts").dt.replace_time_zone(tz_name),
        pl.col("month").round(0).cast(pl.Int32),
        pl.col("date").round(0).cast(pl.Int16),
    ).with_columns(
        (pl.col("end_ts") - pl.col("start_ts"))
        .dt.total_seconds()
        .cast(pl.Int64)
        .alias("duration_sec")
    )

    # 5. Координаты и флаги качества
    coord_ok = (
        pl.col("lat").is_not_null()
        & pl.col("lon").is_not_null()
        & pl.col("lat").is_finite()
        & pl.col("lon").is_finite()
        & pl.col("lat").is_between(-90.0, 90.0)
        & pl.col("lon").is_between(-180.0, 180.0)
    ).fill_null(False)

    d = d.with_columns(
        coord_ok.alias("has_location"),
        (pl.col("lat").is_null() | pl.col("lon").is_null()).alias("missing_coords"),
    ).with_columns(
        pl.when(pl.col("has_location")).then(pl.col("lat")).otherwise(None).alias("lat"),
        pl.when(pl.col("has_location")).then(pl.col("lon")).otherwise(None).alias("lon"),
        (pl.col("duration_sec") == 0).alias("zero_duration"),
        (pl.col("start_ts").dt.date() != pl.col("end_ts").dt.date()).alias("cross_midnight"),
        (
            ((pl.col("start_ts").dt.year() * 100 + pl.col("start_ts").dt.month()) != pl.col("month"))
            | (pl.col("start_ts").dt.day() != pl.col("date"))
        )
        .fill_null(True)
        .alias("start_date_mismatch"),
        (
            ((pl.col("end_ts").dt.year() * 100 + pl.col("end_ts").dt.month()) != pl.col("month"))
            | (pl.col("end_ts").dt.day() != pl.col("date"))
        )
        .fill_null(True)
        .alias("end_date_mismatch"),
    ).with_columns(
        (
            pl.col("has_location")
            & ~(
                pl.col("lat").is_between(gb["lat_min"], gb["lat_max"])
                & pl.col("lon").is_between(gb["lon_min"], gb["lon_max"])
            )
        )
        .fill_null(False)
        .alias("geo_outside_box")
    )

    # Аудит сдвига биллинговой даты (month/date vs start_ts)
    both_mm = d.filter(pl.col("start_date_mismatch") & pl.col("end_date_mismatch"))
    if both_mm.height > 0:
        mm_diff = both_mm.with_columns(
            (
                pl.col("start_ts").dt.date()
                - pl.date(
                    pl.col("month") // 100,
                    pl.col("month") % 100,
                    pl.col("date"),
                )
            )
            .dt.total_days()
            .alias("day_diff")
        )
        billing_prev_day = int(mm_diff.filter(pl.col("day_diff") == -1).height)
        delayed_gt1d = int(mm_diff.filter(pl.col("day_diff") < -1).height)
    else:
        billing_prev_day = 0
        delayed_gt1d = 0

    rules.update(
        d.select(
            pl.col("missing_coords").sum().alias("missing_coords_retained"),
            (~pl.col("has_location") & ~pl.col("missing_coords")).sum().alias("invalid_coords_retained"),
            *[
                pl.col(c).sum().alias(f"{c}_retained")
                for c in [
                    "zero_duration",
                    "cross_midnight",
                    "start_date_mismatch",
                    "end_date_mismatch",
                    "geo_outside_box",
                ]
            ],
        ).to_dicts()[0]
    )
    rules["billing_prev_day_shift_retained"] = billing_prev_day
    rules["delayed_record_gt1d_retained"] = delayed_gt1d

    # 6. Справочник точек (уникальные пары lat, lon)
    towers = (
        d.filter(pl.col("has_location"))
        .select("lat", "lon")
        .unique()
        .sort("lat", "lon")
        .with_row_index("tower_id", offset=1)
    )
    d = d.join(towers, on=["lat", "lon"], how="left", validate="m:1")

    # 7. Пересечения и одинаковые старты (ретроспективный аудит, НЕ online-признаки!)
    d = (
        d.sort(["user_id", "start_ts", "session_id"])
        .with_columns(
            pl.col("end_ts").cum_max().shift(1).over("user_id").alias("_prior_max_end"),
            (pl.len().over(["user_id", "start_ts"]) > 1).alias("ambiguous_start"),
        )
        .with_columns(
            (pl.col("start_ts") < pl.col("_prior_max_end"))
            .fill_null(False)
            .alias("overlap_prior")
        )
        .drop("_prior_max_end")
    )
    rules.update(
        d.select(
            pl.col("overlap_prior").sum().alias("overlap_prior_retained"),
            pl.col("ambiguous_start").sum().alias("ambiguous_start_retained"),
        ).to_dicts()[0]
    )

    # 8. Алгоритмическое 15-минутное покрытие + дневной календарь
    bin_min = int(cov_cfg["bin_minutes"])
    cov_15m = build_coverage_15min(
        d,
        train_start=train_start,
        val_start=val_start,
        end=end,
        tz_name=tz_name,
        bin_minutes=bin_min,
        rel_drop_threshold=float(cov_cfg["relative_drop_threshold"]),
        min_abs_starts=int(cov_cfg["min_abs_starts_threshold"]),
        right_edge_hours=int(cov_cfg["right_edge_hours"]),
    )

    # Определяем непрерывные интервалы сбоя покрытия из 15-минутной таблицы
    gap_bins = cov_15m.filter(pl.col("is_suspected_gap")).select("bin_start").sort("bin_start")
    gap_intervals: list[tuple[dt.datetime, dt.datetime]] = []
    if gap_bins.height > 0:
        b_list = gap_bins["bin_start"].to_list()
        step = dt.timedelta(minutes=bin_min)
        cur_s = b_list[0]
        cur_e = cur_s + step
        for b in b_list[1:]:
            if b == cur_e:
                cur_e = b + step
            else:
                gap_intervals.append((cur_s, cur_e))
                cur_s = b
                cur_e = b + step
        gap_intervals.append((cur_s, cur_e))

    quality["detected_gap_intervals"] = [
        {"start": s.isoformat(), "end": e.isoformat(), "minutes": int((e - s).total_seconds() // 60)}
        for s, e in gap_intervals
    ]

    # Флаги пересечения с обнаруженными интервалами сбоя
    if gap_intervals:
        at_start_expr = pl.lit(False)
        touches_expr = pl.lit(False)
        for gs, ge in gap_intervals:
            at_start_expr = at_start_expr | ((pl.col("start_ts") >= gs) & (pl.col("start_ts") < ge))
            touches_expr = touches_expr | (
                ((pl.col("start_ts") < ge) & (pl.col("end_ts") > gs))
                | ((pl.col("start_ts") >= gs) & (pl.col("start_ts") < ge))
            )
    else:
        at_start_expr = pl.lit(False)
        touches_expr = pl.lit(False)

    right_edge_start = end - dt.timedelta(hours=int(cov_cfg["right_edge_hours"]))

    d = d.with_columns(
        pl.when(pl.col("start_ts") < train_start)
        .then(pl.lit("prehistory"))
        .when(pl.col("start_ts") < val_start)
        .then(pl.lit("train"))
        .when(pl.col("start_ts") < test_start)
        .then(pl.lit("validation"))
        .when(pl.col("start_ts") < end)
        .then(pl.lit("test"))
        .otherwise(pl.lit("outside"))
        .alias("split"),
        at_start_expr.alias("suspected_gap_at_start"),
        touches_expr.alias("touches_suspected_gap"),
        (pl.col("start_ts") >= right_edge_start).alias("in_right_truncated_edge"),
    ).with_columns(
        (
            ((pl.col("split") == "train") & (pl.col("end_ts") < val_start))
            | ((pl.col("split") == "validation") & (pl.col("end_ts") < test_start))
            | ((pl.col("split") == "test") & (pl.col("end_ts") < end))
        ).alias("label_before_split_end")
    ).with_columns(
        (pl.col("label_before_split_end") & ~pl.col("touches_suspected_gap")).alias(
            "duration_label_eligible"
        ),
        (
            pl.col("label_before_split_end")
            & ~pl.col("touches_suspected_gap")
            & ~pl.col("in_right_truncated_edge")
        ).alias("duration_label_eligible_excl_edge"),
    )

    rules["touches_suspected_gap_retained"] = int(d["touches_suspected_gap"].sum())
    rules["in_right_truncated_edge_retained"] = int(d["in_right_truncated_edge"].sum())

    # Дневной календарь покрытия (агрегация из 15-минутной таблицы)
    daily_obs = (
        d.group_by(pl.col("start_ts").dt.date().alias("day"))
        .agg(
            pl.len().alias("session_starts"),
            pl.col("user_id").n_unique().alias("unique_users"),
            pl.col("tower_id").drop_nulls().n_unique().alias("active_points"),
        )
        .sort("day")
    )
    daily_gap_bins = (
        cov_15m.group_by(pl.col("bin_start").dt.date().alias("day"))
        .agg(
            pl.col("is_suspected_gap").sum().cast(pl.UInt16).alias("suspected_gap_bins"),
            pl.col("is_right_truncated_edge").any().alias("has_right_edge"),
        )
    )
    cal = pl.DataFrame(
        {
            "day": pl.date_range(
                train_start.date(),
                (end - dt.timedelta(days=1)).date(),
                interval="1d",
                eager=True,
            )
        }
    )
    cov_daily = (
        cal.join(daily_obs, on="day", how="left")
        .join(daily_gap_bins, on="day", how="left")
        .with_columns(
            pl.col("suspected_gap_bins").fill_null(0),
            pl.col("has_right_edge").fill_null(False),
        )
        .with_columns(
            pl.when(pl.col("session_starts").is_null())
            .then(pl.lit("no_observations"))
            .when(pl.col("suspected_gap_bins") >= 4)
            .then(pl.lit("suspected_data_gap"))
            .when(pl.col("suspected_gap_bins") > 0)
            .then(pl.lit("partial_data_gap"))
            .when(pl.col("has_right_edge"))
            .then(pl.lit("right_truncated_edge"))
            .otherwise(pl.lit("observed_nominal"))
            .alias("observation_status")
        )
        .sort("day")
    )

    cols = [
        "session_id",
        "user_id",
        "tower_id",
        "start_ts",
        "end_ts",
        "duration_sec",
        "lat",
        "lon",
        "has_location",
        "source_file",
        "source_row",
        "month",
        "date",
        "missing_coords",
        "zero_duration",
        "cross_midnight",
        "start_date_mismatch",
        "end_date_mismatch",
        "geo_outside_box",
        "ambiguous_start",
        "overlap_prior",
        "split",
        "suspected_gap_at_start",
        "touches_suspected_gap",
        "in_right_truncated_edge",
        "label_before_split_end",
        "duration_label_eligible",
        "duration_label_eligible_excl_edge",
    ]
    sessions = d.select(cols).sort("start_ts", "session_id")

    # 9. Проверки инвариантов (16 проверок)
    checks = {
        "unique_session_id": sessions["session_id"].n_unique() == sessions.height,
        "unique_tower_id": towers["tower_id"].n_unique() == towers.height,
        "unique_tower_coords": towers.select("lat", "lon").unique().height == towers.height,
        "foreign_keys": sessions.filter(pl.col("tower_id").is_not_null())
        .select("tower_id")
        .unique()
        .join(towers.select("tower_id"), on="tower_id", how="anti")
        .is_empty(),
        "no_negative_duration": sessions.filter(pl.col("duration_sec") < 0).is_empty(),
        "duration_recomputed": sessions.filter(
            pl.col("duration_sec") != (pl.col("end_ts") - pl.col("start_ts")).dt.total_seconds()
        ).is_empty(),
        "timezone": sessions.schema["start_ts"].time_zone == tz_name
        and sessions.schema["end_ts"].time_zone == tz_name,
        "integer_month_date": sessions.schema["month"] == pl.Int32
        and sessions.schema["date"] == pl.Int16,
        "row_balance": rows_before - sessions.height
        == sum(v for k, v in rules.items() if k.endswith("_removed")),
        "eligible_train_no_future_target": sessions.filter(
            (pl.col("split") == "train")
            & pl.col("duration_label_eligible")
            & (pl.col("end_ts") >= val_start)
        ).is_empty(),
        "eligible_validation_no_future_target": sessions.filter(
            (pl.col("split") == "validation")
            & pl.col("duration_label_eligible")
            & (pl.col("end_ts") >= test_start)
        ).is_empty(),
        "eligible_test_no_future_target": sessions.filter(
            (pl.col("split") == "test")
            & pl.col("duration_label_eligible")
            & (pl.col("end_ts") >= end)
        ).is_empty(),
        "eligible_not_suspect": sessions.filter(
            pl.col("duration_label_eligible") & pl.col("touches_suspected_gap")
        ).is_empty(),
        "eligible_excl_edge_contract": sessions.filter(
            pl.col("duration_label_eligible_excl_edge")
            != (pl.col("duration_label_eligible") & ~pl.col("in_right_truncated_edge"))
        ).is_empty(),
        "location_contract": sessions.filter(
            pl.col("has_location") != pl.col("tower_id").is_not_null()
        ).is_empty(),
        "coverage_days": cov_daily.height == (end.date() - train_start.date()).days,
        "coverage_15min_bins": cov_15m.height
        == int((end - train_start).total_seconds() // (bin_min * 60)),
    }
    assert all(checks.values()), f"Провалены проверки качества: {checks}"

    split_summary = (
        sessions.group_by("split")
        .agg(
            pl.len().alias("rows"),
            pl.col("duration_label_eligible").sum().alias("eligible_duration"),
            pl.col("touches_suspected_gap").sum().alias("touches_gap"),
            (~pl.col("label_before_split_end")).sum().alias("label_unavailable_or_outside"),
            pl.col("in_right_truncated_edge").sum().alias("right_truncated_edge"),
        )
        .sort("split")
    )

    quality["rows_after"] = sessions.height
    quality["n_towers"] = towers.height
    quality["n_users"] = int(sessions["user_id"].n_unique())
    quality["splits"] = split_summary.to_dicts()
    quality["checks"] = checks
    quality["schema"] = {k: str(v) for k, v in sessions.schema.items()}
    quality["split_boundaries"] = {
        "train_start": train_start.isoformat(),
        "validation_start": val_start.isoformat(),
        "test_start": test_start.isoformat(),
        "end": end.isoformat(),
    }

    return sessions, towers, cov_daily, cov_15m, quality


def write_parquet_atomic(frame: pl.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".tmp.parquet")
    frame.write_parquet(tmp, compression="zstd")
    assert pl.scan_parquet(tmp).select(pl.len()).collect().item() == frame.height
    tmp.replace(path)


def run_prepare_data(
    config_path: str | Path,
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Полный запуск подготовки данных и экспорт всех таблиц (включая sample для команды)."""
    t0 = time.time()
    cfg_path = Path(config_path)
    cfg = load_config(cfg_path)
    root = Path(base_dir) if base_dir is not None else cfg_path.resolve().parent.parent

    archive_path = root / cfg["paths"]["raw_archive"]
    parquet_dir = root / cfg["paths"]["raw_parquet_dir"]
    out_dir = root / cfg["paths"]["data_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = convert_archive_to_parquet(archive_path, parquet_dir)
    paths = sorted(paths, key=chrono_file_key)
    assert len(paths) == 12, f"Ожидалось 12 входных файлов, получено {len(paths)}"

    frames = []
    for idx, p in enumerate(paths, start=1):
        f = pl.read_parquet(p)
        assert set(f.columns) == set(EXPECTED_RAW_COLS), (p, f.columns)
        frames.append(
            f.with_row_index("source_row", offset=2).with_columns(
                pl.lit(p.stem + ".xlsx").alias("source_file"),
                (pl.lit(idx, dtype=pl.UInt64) * 10_000_000 + pl.col("source_row").cast(pl.UInt64))
                .alias("session_id"),
            )
        )
    raw = pl.concat(frames)
    del frames

    sessions, towers, cov_daily, cov_15m, quality = clean_and_prepare(raw, cfg)
    del raw

    # Экспорт основных таблиц
    for name, frame in [
        ("sessions", sessions),
        ("towers", towers),
        ("coverage_calendar", cov_daily),
        ("coverage_15min", cov_15m),
    ]:
        write_parquet_atomic(frame, out_dir / f"{name}.parquet")

    # Компактная выборка для smoke-test всей команды (ТЗ, разделы 3 и 6)
    sample_cfg = cfg["data_preparation"]["sample"]
    rng = np.random.default_rng(int(sample_cfg["seed"]))
    all_users = sorted(sessions["user_id"].unique().to_list())
    n_pick = min(int(sample_cfg["n_users"]), len(all_users))
    picked_users = rng.choice(all_users, size=n_pick, replace=False).tolist()
    sample_sessions = sessions.filter(pl.col("user_id").is_in(picked_users)).sort(
        "start_ts", "session_id"
    )
    sample_tower_ids = (
        sample_sessions.filter(pl.col("tower_id").is_not_null())["tower_id"].unique().to_list()
    )
    sample_towers = towers.filter(pl.col("tower_id").is_in(sample_tower_ids)).sort("tower_id")
    write_parquet_atomic(sample_sessions, out_dir / "sample_sessions.parquet")
    write_parquet_atomic(sample_towers, out_dir / "sample_towers.parquet")

    quality["sample"] = {
        "n_users": n_pick,
        "rows": sample_sessions.height,
        "n_towers": sample_towers.height,
        "seed": int(sample_cfg["seed"]),
    }
    quality["elapsed_seconds"] = round(time.time() - t0, 2)

    (out_dir / "data_quality.json").write_text(
        json.dumps(quality, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Манифест воспроизводимости подготовленных данных (SHA-256 + метаданные среды)
    artifact_files = [
        out_dir / "sessions.parquet",
        out_dir / "towers.parquet",
        out_dir / "coverage_calendar.parquet",
        out_dir / "coverage_15min.parquet",
        out_dir / "sample_sessions.parquet",
        out_dir / "sample_towers.parquet",
        out_dir / "data_quality.json",
    ]
    manifest = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "config_path": cfg_path.as_posix(),
        "config_sha256": file_sha256(cfg_path),
        "code_sha256": file_sha256(Path(__file__)),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "polars": pl.__version__,
            "numpy": np.__version__,
            "cpu_count": os.cpu_count(),
        },
        "artifacts": {
            p.name: {"size_bytes": p.stat().st_size, "sha256": file_sha256(p)}
            for p in artifact_files
            if p.exists()
        },
    }
    (out_dir / "data_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Удаляем возможный устаревший дубль в корне репозитория
    stale_root_dq = root / "data_quality.json"
    if stale_root_dq.exists() and stale_root_dq.resolve() != (out_dir / "data_quality.json").resolve():
        stale_root_dq.unlink()

    print(
        f"[prepare_data] Готово за {quality['elapsed_seconds']} с: "
        f"sessions={sessions.height:,}, towers={towers.height:,}, "
        f"sample_sessions={sample_sessions.height:,} ({n_pick} users), "
        f"gap_intervals={len(quality['detected_gap_intervals'])}"
    )
    return quality


def main() -> None:
    parser = argparse.ArgumentParser(description="Подготовка данных Shanghai Telecom")
    parser.add_argument("--config", default="configs/default.yaml", help="Путь к YAML-конфигу")
    args = parser.parse_args()
    run_prepare_data(args.config)


if __name__ == "__main__":
    main()

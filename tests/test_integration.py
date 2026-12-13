"""Интеграционные тесты единого проекта Shanghai Telecom Hackathon (части 1–5)."""

from __future__ import annotations

import datetime as dt
import importlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl
import pytest
import yaml

from src import clustering, next_tower as NT, pipeline
from src.prepare_data import file_sha256

ROOT = Path(__file__).resolve().parent.parent
TZ = ZoneInfo("Asia/Shanghai")


def test_all_src_modules_import_cleanly():
    modules = [
        "src.prepare_data",
        "src.duration",
        "src.next_tower",
        "src.load",
        "src.load_eval",
        "src.load_plot",
        "src.clustering",
        "src.anomalies",
        "src.downtime",
        "src.downtime_data",
        "src.downtime_scores",
        "src.downtime_eval",
        "src.downtime_demo",
        "src.pipeline",
        "src.build_report",
    ]
    for mod in modules:
        imported = importlib.import_module(mod)
        assert imported is not None


@pytest.mark.parametrize("cfg_rel", ["configs/default.yaml", "configs/load_smoke.yaml"])
def test_yaml_configs_contain_all_five_parts(cfg_rel: str):
    cfg = yaml.safe_load((ROOT / cfg_rel).read_text(encoding="utf-8"))
    for section in (
        "seed",
        "timezone",
        "paths",
        "splits",
        "data_preparation",
        "duration",
        "next_tower",
        "load",
        "clustering",
        "anomalies",
        "downtime",
    ):
        assert section in cfg, f"Отсутствует секция {section} в {cfg_rel}"
    assert cfg["timezone"] == "Asia/Shanghai"
    assert cfg["splits"]["train_start"] < cfg["splits"]["val_start"]
    assert cfg["splits"]["val_start"] < cfg["splits"]["val_select_start"]
    assert cfg["splits"]["val_select_start"] < cfg["splits"]["test_start"]
    assert cfg["splits"]["test_start"] < cfg["splits"]["end"]


def test_next_tower_resolve_cfg_honors_default_yaml_splits():
    cfg = {
        "splits": {
            "train_start": "2014-06-01T00:00:00",
            "val_start": "2014-09-15T00:00:00",
            "val_select_start": "2014-10-10T00:00:00",
            "test_start": "2014-10-25T00:00:00",
            "end": "2014-11-20T00:00:00",
        }
    }
    ntc, _, split = NT.resolve_cfg(cfg)
    assert split["train_end"] == "2014-09-15T00:00:00"
    assert split["val_end"] == "2014-10-25T00:00:00"
    assert split["test_end"] == "2014-11-20T00:00:00"
    assert ntc["val_select_start"] == "2014-10-10T00:00:00"


def test_next_tower_mrr_at_5_never_exceeds_hit_at_5():
    acc = NT._acc_empty()["all"]
    # pos=0 (rank 1), pos=4 (rank 5), pos=5 (rank 6 -> outside top-5), pos=None (miss)
    for pos in (0, 4, 5, None):
        NT._acc_add(acc, {}, pos, 10, int(pos is not None))
    hit1 = acc["hit1"] / acc["n"]
    hit5 = acc["hit5"] / acc["n"]
    mrr5 = acc["rr"] / acc["n"]
    assert hit1 <= mrr5 <= hit5
    assert mrr5 == pytest.approx((1.0 + 0.2) / 4.0)


def test_clustering_weekend_share_excludes_friday():
    # 2014-09-12 = Friday, 2014-09-13 = Saturday, 2014-09-14 = Sunday, 2014-09-15 = Monday
    rows = [
        (1, "u1", 10, dt.datetime(2014, 9, 12, 12, 0, tzinfo=TZ), dt.datetime(2014, 9, 12, 12, 10, tzinfo=TZ), 600),
        (2, "u1", 10, dt.datetime(2014, 9, 13, 12, 0, tzinfo=TZ), dt.datetime(2014, 9, 13, 12, 10, tzinfo=TZ), 600),
        (3, "u1", 10, dt.datetime(2014, 9, 14, 12, 0, tzinfo=TZ), dt.datetime(2014, 9, 14, 12, 10, tzinfo=TZ), 600),
        (4, "u1", 10, dt.datetime(2014, 9, 15, 12, 0, tzinfo=TZ), dt.datetime(2014, 9, 15, 12, 10, tzinfo=TZ), 600),
    ]
    df = pl.DataFrame(
        rows,
        schema={
            "session_id": pl.UInt64,
            "user_id": pl.String,
            "tower_id": pl.UInt32,
            "start_ts": pl.Datetime("ns", "Asia/Shanghai"),
            "end_ts": pl.Datetime("ns", "Asia/Shanghai"),
            "duration_sec": pl.Int64,
        },
        orient="row",
    ).with_columns(
        pl.lit(False).alias("zero_duration"),
        pl.lit(False).alias("missing_coords"),
        pl.lit(False).alias("overlap_prior"),
    )
    prof = clustering.build_profiles(df, as_of_ts=dt.datetime(2014, 10, 1, tzinfo=TZ))
    # Из 4 сессий (Пт, Сб, Вс, Пн) на выходные приходятся ровно 2 (Сб, Вс) -> 0.5
    assert prof["weekend_share"][0] == pytest.approx(0.5)


def test_pipeline_task_selection_parsing():
    assert pipeline._parse_tasks("all") == list(pipeline.ALL_TASKS)
    assert pipeline._parse_tasks("duration,load,downtime") == ["duration", "load", "downtime"]
    with pytest.raises(ValueError, match="Unknown tasks"):
        pipeline._parse_tasks("duration,nonexistent")


def test_data_manifest_matches_prepared_tables_if_present():
    manifest_path = ROOT / "data" / "data_manifest.json"
    sessions_path = ROOT / "data" / "sessions.parquet"
    if not manifest_path.exists() or not sessions_path.exists():
        pytest.skip("Локальные подготовленные Parquet отсутствуют")
    dm = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name, info in dm["artifacts"].items():
        fpath = ROOT / "data" / name
        assert fpath.exists(), f"Отсутствует data/{name}"
        assert file_sha256(fpath) == info["sha256"], f"Несовпадение SHA-256 для data/{name}"


def test_next_tower_saved_metrics_satisfy_mrr_and_hit_invariants():
    import pandas as pd

    mpath = ROOT / "results_next_tower" / "next_tower_metrics.csv"
    assert mpath.exists(), "Отсутствует results_next_tower/next_tower_metrics.csv"
    df = pd.read_csv(mpath)
    piv = df.pivot_table(index=["split", "scenario", "model"], columns="metric", values="value")
    for idx, row in piv.iterrows():
        if idx[2] == "candidate_generator":
            continue
        h1, h3, h5, mrr5 = row["hit@1"], row["hit@3"], row["hit@5"], row["mrr@5"]
        assert 0.0 <= h1 <= h3 <= h5 <= 1.0, f"Нарушена монотонность Hit@K для {idx}"
        assert h1 - 1e-6 <= mrr5 <= h5 + 1e-6, f"Нарушено Hit@1 <= MRR@5 <= Hit@5 для {idx}"


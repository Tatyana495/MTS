"""Интеграционные тесты единого проекта Shanghai Telecom Hackathon (части 1–5)."""

from __future__ import annotations

import datetime as dt
import importlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import polars as pl
import pytest

from src import clustering, next_tower as NT, pipeline
from src.prepare_data import file_sha256, load_config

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
        "src.load_diagnostics",
        "src.clustering",
        "src.anomalies",
        "src.downtime",
        "src.downtime_data",
        "src.downtime_scores",
        "src.downtime_eval",
        "src.downtime_demo",
        "src.downtime_diagnostics",
        "src.pipeline",
        "src.build_report",
        "src.build_final_metrics",
        "src.ci_checks",
    ]
    for mod in modules:
        imported = importlib.import_module(mod)
        assert imported is not None


@pytest.mark.parametrize("cfg_rel", ["configs/default.yaml", "configs/load_smoke.yaml"])
def test_yaml_configs_contain_all_five_parts(cfg_rel: str):
    cfg = load_config(ROOT / cfg_rel)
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


def test_load_smoke_config_inherits_paths_from_default_without_drift():
    d_cfg = load_config(ROOT / "configs/default.yaml")
    s_cfg = load_config(ROOT / "configs/load_smoke.yaml")
    assert set(d_cfg["paths"]) == set(s_cfg["paths"])
    assert s_cfg["duration"]["catboost"]["iterations"] == 5
    assert s_cfg["load"]["iterations"] == 5
    assert s_cfg["downtime"]["iterations"] == 5
    assert s_cfg["anomalies"]["run_sensitivity"] is False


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


def test_next_tower_train_catalog_excludes_future_towers():
    train_df = pd.DataFrame(
        [
            {"session_id": 1, "user_id": "u1", "tower_id": "T1", "start_ts": pd.Timestamp("2014-06-01 09:00")},
            {"session_id": 2, "user_id": "u1", "tower_id": "T2", "start_ts": pd.Timestamp("2014-06-01 10:00")},
        ]
    )
    towers_df = pd.DataFrame(
        {"tower_id": ["T1", "T2", "T_FUTURE"], "lat": [31.2, 31.21, 31.22], "lon": [121.5, 121.5, 121.5]}
    )
    g = NT.build_train_globals(train_df, towers_df, NT.NT_DEFAULTS)
    assert "T_FUTURE" not in g.catalog
    assert "T_FUTURE" not in g.tower_pos
    assert "T_FUTURE" not in g.neighbors


def test_next_tower_mrr_at_5_never_exceeds_hit_at_5():
    acc = NT._acc_empty()["all"]
    for pos in (0, 4, 5, None):
        NT._acc_add(acc, {}, pos, 10, int(pos is not None))
    hit1 = acc["hit1"] / acc["n"]
    hit5 = acc["hit5"] / acc["n"]
    mrr5 = acc["rr"] / acc["n"]
    assert hit1 <= mrr5 <= hit5
    assert mrr5 == pytest.approx((1.0 + 0.2) / 4.0)


def test_next_tower_save_load_model_equivalence(tmp_path: Path):
    from catboost import CatBoostRanker, Pool

    rng = np.random.default_rng(42)
    x = rng.random((60, len(NT.FEATURES))).astype(np.float32)
    y = (rng.random(60) > 0.7).astype(np.float32)
    g = np.repeat(np.arange(10, dtype=np.int64), 6)
    model = CatBoostRanker(
        iterations=10,
        depth=3,
        learning_rate=0.1,
        loss_function="QueryRMSE",
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(Pool(x, label=y, group_id=g, feature_names=NT.FEATURES))
    dummy_g = NT.TrainGlobals(
        tower_pop={},
        slot_pop={},
        markov={},
        markov_total={},
        catalog={"T1"},
        train_users={"u1"},
        global_rank={},
        global_top=[],
        neighbors={},
        neighbor_set={},
        tower_pos={},
        total_events=1,
        n_catalog=1,
    )
    meta = NT.save_ranker_artifacts(model, x, str(tmp_path), NT.NT_DEFAULTS, NT.SPLIT_DEFAULTS, dummy_g, 42)
    assert meta["save_load_verified"] is True
    assert meta["save_load_max_abs_diff"] < 1e-6
    assert (tmp_path / "catboost_ranker.cbm").exists()
    assert (tmp_path / "feature_importance.csv").exists()
    assert (tmp_path / "model_metadata.json").exists()


def test_clustering_weekend_share_excludes_friday():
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
    assert prof["weekend_share"][0] == pytest.approx(0.5)


def test_clustering_causal_no_sessions_in_window_excludes_future_users(tmp_path: Path):
    import yaml

    rows = []
    sid = 1
    # 12 пользователей с историей на всех срезах + 1 старый неактивный в сентябре + 1 будущий (появился в ноябре)
    for u_i in range(12):
        for month in (6, 7, 8, 9):
            for day in (10, 11, 12, 13, 14):
                s_ts = dt.datetime(2014, month, day, 10 + (u_i % 6), 0, tzinfo=TZ)
                rows.append((sid, f"u{u_i}", 10 + (u_i % 4), s_ts, s_ts + dt.timedelta(minutes=10 + u_i * 5), (10 + u_i * 5) * 60))
                sid += 1
    # Старый пользователь: был в июле, неактивен в сентябре
    rows.append((sid, "u_old_inactive", 10, dt.datetime(2014, 7, 5, 10, 0, tzinfo=TZ), dt.datetime(2014, 7, 5, 10, 10, tzinfo=TZ), 600))
    sid += 1
    # Будущий пользователь: появился только в ноябре (после as_of = 1 окт)
    rows.append((sid, "u_future_nov", 10, dt.datetime(2014, 11, 5, 10, 0, tzinfo=TZ), dt.datetime(2014, 11, 5, 10, 10, tzinfo=TZ), 600))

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
    sp = tmp_path / "sessions.parquet"
    df.write_parquet(sp)
    cfg = load_config(ROOT / "configs/default.yaml")
    cfg["paths"]["metrics_csv"] = str(tmp_path / "metrics.csv")
    cfg["clustering"]["run_diagnostics"] = False
    cfg_p = tmp_path / "cfg.yaml"
    cfg_p.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    clustering.run(cfg_p, sessions_path=str(sp), out_dir=str(tmp_path / "cl_out"))
    res = pl.read_parquet(tmp_path / "cl_out" / "clusters.parquet")
    users = set(res["user_id"].to_list())
    assert "u_old_inactive" in users
    assert "u_future_nov" not in users, "Утечка будущих пользователей в clusters.parquet!"
    row_old = res.filter(pl.col("user_id") == "u_old_inactive").to_dicts()[0]
    assert row_old["cluster_id"] == -1 and row_old["exclusion_reason"] == "no_sessions_in_window"


def test_pipeline_task_selection_parsing():
    assert pipeline._parse_tasks("all") == list(pipeline.ALL_TASKS)
    assert pipeline._parse_tasks("duration,load,downtime") == ["duration", "load", "downtime"]
    with pytest.raises(ValueError, match="Unknown tasks"):
        pipeline._parse_tasks("duration,nonexistent")


def test_pipeline_isolated_subset_run_and_part1_protection(tmp_path: Path):
    """Интеграционный тест src.pipeline: изоляция выходного каталога, агрегация metrics.csv и защита части 1."""
    part1_metrics = ROOT / "results_duration" / "metrics.csv"
    sha_before = file_sha256(part1_metrics) if part1_metrics.exists() else None

    rows = []
    sid = 1
    for u_i in range(12):
        for month, sp_name in ((6, "train"), (7, "train"), (8, "train"), (9, "train"), (10, "validation"), (11, "test")):
            for day in (5, 6, 7, 8, 9, 10):
                s_ts = dt.datetime(2014, month, day, 9 + (u_i % 6), 0, tzinfo=TZ)
                dur_min = 10 + (u_i % 5) * 20
                rows.append(
                    (
                        sid,
                        f"u{u_i}",
                        10 + ((u_i + day) % 4),
                        s_ts,
                        s_ts + dt.timedelta(minutes=dur_min),
                        dur_min * 60,
                        31.1 + 0.05 * ((u_i + day) % 4),
                        121.3 + 0.05 * ((u_i + day) % 4),
                        sp_name,
                        False,
                        False,
                        False,
                        False,
                        False,
                    )
                )
                sid += 1

    df = pl.DataFrame(
        rows,
        schema={
            "session_id": pl.UInt64,
            "user_id": pl.String,
            "tower_id": pl.UInt32,
            "start_ts": pl.Datetime("ns", "Asia/Shanghai"),
            "end_ts": pl.Datetime("ns", "Asia/Shanghai"),
            "duration_sec": pl.Int64,
            "lat": pl.Float64,
            "lon": pl.Float64,
            "split": pl.String,
            "touches_suspected_gap": pl.Boolean,
            "in_right_truncated_edge": pl.Boolean,
            "zero_duration": pl.Boolean,
            "missing_coords": pl.Boolean,
            "overlap_prior": pl.Boolean,
        },
        orient="row",
    )
    sp = tmp_path / "toy_sessions.parquet"
    df.write_parquet(sp)
    out_dir = tmp_path / "pipe_out"
    res = pipeline.run_pipeline(
        ROOT / "configs/load_smoke.yaml",
        prepare_if_missing=False,
        sessions_override=sp,
        out_dir_override=out_dir,
        tasks="clustering,anomalies",
    )
    assert res["tasks_executed"] == ["clustering", "anomalies"]
    master_csv = Path(res["master_metrics_csv"])
    assert master_csv.exists()
    m_df = pd.read_csv(master_csv)
    assert set(m_df["task"].unique()) == {"clustering", "anomalies"}
    if sha_before is not None:
        assert file_sha256(part1_metrics) == sha_before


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


def test_build_report_generates_valid_html_if_artifacts_present(tmp_path: Path):
    if not (ROOT / "results_duration" / "duration_predictions.parquet").exists() or not (
        ROOT / "data" / "coverage_calendar.parquet"
    ).exists():
        pytest.skip("Локальные артефакты части 1 для build_report отсутствуют")
    from src.build_report import generate_html_report

    out_html = tmp_path / "test_report.html"
    generate_html_report(ROOT, out_html)
    assert out_html.exists() and out_html.stat().st_size > 100_000
    content = out_html.read_text(encoding="utf-8")
    assert "<!doctype html>" in content.lower() and "Two-stage Long/Short" in content


def test_ci_repository_integrity_checks():
    from src import ci_checks

    assert ci_checks.check_notebooks(ROOT) == []
    assert ci_checks.check_markdown_links(ROOT) == []
    assert ci_checks.check_yaml_configs(ROOT) == []
    assert ci_checks.check_tracked_files(ROOT) == []


def test_final_metrics_report_is_up_to_date():
    from src import build_final_metrics

    assert build_final_metrics.main(["--root", str(ROOT), "--check"]) == 0

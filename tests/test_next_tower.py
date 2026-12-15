import numpy as np
import pandas as pd

from src import next_tower as NT


def sess(sid, user, ts, tower):
    return dict(session_id=sid, user_id=user, tower_id=tower,
                start_ts=pd.Timestamp(ts), end_ts=pd.Timestamp(ts) + pd.Timedelta(minutes=30),
                duration_sec=1800, lat=31.2, lon=121.5, has_location=True, source_file="x")


def unk(sid, user, ts):
    return dict(session_id=sid, user_id=user, tower_id=None,
                start_ts=pd.Timestamp(ts), end_ts=pd.Timestamp(ts) + pd.Timedelta(minutes=30),
                duration_sec=1800, lat=np.nan, lon=np.nan, has_location=False, source_file="x")


def towers_df():
    return pd.DataFrame({"tower_id": [f"T{i}" for i in range(6)],
                         "lat": [31.20 + 0.01 * i for i in range(6)],
                         "lon": [121.50] * 6})


def collect(df, G, ntc, p1, p2, mode="eval"):
    out = {}
    for q, cands, feats in NT.iter_user_queries(df, G, ntc, pd.Timestamp(p1), pd.Timestamp(p2), mode):
        out[q["session_id"]] = (q, list(cands), [tuple(f) for f in feats])
    return out


def test_unknown_inbetween_not_glued():
    # А -> неизвестно -> Б: у А следующая точка неизвестна, подставлять Б нельзя
    df = pd.DataFrame([sess(1, "u1", "2014-06-01 09:00", "T1"),
                       unk(2, "u1", "2014-06-01 10:00"),
                       sess(3, "u1", "2014-06-01 11:00", "T2")])
    qs = collect(df, NT.build_train_globals(df, towers_df(), NT.NT_DEFAULTS),
                 NT.NT_DEFAULTS, "2014-06-01", "2014-07-01")
    assert 1 not in qs and 2 not in qs and 3 not in qs


def test_last_session_excluded():
    df = pd.DataFrame([sess(1, "u1", "2014-06-01 09:00", "T1"),
                       sess(2, "u1", "2014-06-01 10:00", "T2")])
    qs = collect(df, NT.build_train_globals(df, towers_df(), NT.NT_DEFAULTS),
                 NT.NT_DEFAULTS, "2014-06-01", "2014-07-01")
    assert 1 in qs and qs[1][0]["target"] == "T2"
    assert 2 not in qs


def test_repeated_is_valid_target():
    df = pd.DataFrame([sess(1, "u1", "2014-06-01 09:00", "T1"),
                       sess(2, "u1", "2014-06-01 10:00", "T1")])
    qs = collect(df, NT.build_train_globals(df, towers_df(), NT.NT_DEFAULTS),
                 NT.NT_DEFAULTS, "2014-06-01", "2014-07-01")
    assert 1 in qs and qs[1][0]["target"] == "T1"


def test_gap_rule():
    df = pd.DataFrame([sess(1, "u1", "2014-06-01 09:00", "T1"),
                       sess(2, "u1", "2014-06-20 09:00", "T2")])
    qs = collect(df, NT.build_train_globals(df, towers_df(), NT.NT_DEFAULTS),
                 NT.NT_DEFAULTS, "2014-06-01", "2014-07-01")
    assert 1 not in qs and 2 not in qs


def test_no_future_leak_in_features():
    df = pd.DataFrame([sess(1, "u1", "2014-06-01 09:00", "T1"),
                       sess(2, "u1", "2014-06-01 10:00", "T2"),
                       sess(3, "u1", "2014-06-01 11:00", "T3")])
    G = NT.build_train_globals(df, towers_df(), NT.NT_DEFAULTS)
    base = collect(df, G, NT.NT_DEFAULTS, "2014-06-01", "2014-07-01")[2]
    df2 = df.copy()
    df2.loc[df2.session_id == 3, "end_ts"] = pd.Timestamp("2014-12-31")  # мутация END
    qs2 = collect(df2, G, NT.NT_DEFAULTS, "2014-06-01", "2014-07-01")
    assert qs2[2][1] == base[1] and qs2[2][2] == base[2]


def test_no_answer_injection_in_eval():
    # T0 набирает перевес и в глобальной популярности, и в переходах из T1;
    # редкая T5 в eval не должна попадать в кандидаты
    df = pd.DataFrame([
        sess(1, "u2", "2014-06-01 08:00", "T0"),
        sess(2, "u2", "2014-06-01 08:30", "T0"),
        sess(3, "u2", "2014-06-01 09:00", "T0"),
        sess(6, "u3", "2014-06-01 07:00", "T1"),
        sess(7, "u3", "2014-06-01 07:30", "T0"),
        sess(8, "u3", "2014-06-01 08:15", "T1"),
        sess(9, "u3", "2014-06-01 08:45", "T0"),
        sess(4, "u1", "2014-06-01 10:00", "T1"),
        sess(5, "u1", "2014-06-01 11:00", "T5"),
    ])
    G = NT.build_train_globals(df, towers_df(), NT.NT_DEFAULTS)
    ntc = dict(NT.NT_DEFAULTS)
    ntc.update({"user_top_k": 1, "personal_trans_top_k": 1, "markov_top_k": 1,
                "slot_top_k": 1, "global_top_k": 1, "neighbor_top_k": 1,
                "recent_k": 1, "max_candidates": 3})
    qs = collect(df, G, ntc, "2014-06-01", "2014-07-01")
    q4, cands4, _ = qs[4]
    assert q4["target"] == "T5"
    assert "T5" not in cands4
    assert 4 not in collect(df, G, ntc, "2014-06-01", "2014-07-01", mode="train")
    ntc["train_include_target"] = "force"
    qs_tr = collect(df, G, ntc, "2014-06-01", "2014-07-01", mode="train")
    assert "T5" in qs_tr[4][1]




def test_upsert_metrics(tmp_path):
    csv = tmp_path / "metrics.csv"
    rows = [dict(task="next_tower", split="test", scenario="all", model="markov",
                 metric="hit@5", value=0.5, n_evaluable=10, n_total=10, seed=42,
                 train_seconds=0.0, inference_seconds=0.0)]
    NT.upsert_metrics(str(csv), rows)
    rows2 = [dict(task="next_tower", split="test", scenario="all", model="markov",
                  metric="hit@5", value=0.7, n_evaluable=10, n_total=10, seed=42,
                  train_seconds=1.0, inference_seconds=1.0)]
    NT.upsert_metrics(str(csv), rows2)
    m = pd.read_csv(csv)
    assert len(m) == 1 and float(m.value.iloc[0]) == 0.7


def test_target_must_be_in_same_split():
    df = pd.DataFrame([
        sess(1, "u", "2014-10-31 22:00", "T1"),
        sess(2, "u", "2014-10-31 23:00", "T2"),
        sess(3, "u", "2014-11-01 00:00", "T3"),
        sess(4, "u", "2014-11-01 01:00", "T4"),
    ])
    g = NT.build_train_globals(df.iloc[:1], towers_df(), NT.NT_DEFAULTS)
    cfg = dict(NT.NT_DEFAULTS, filter_right_edge=False, filter_touches_gap=False)
    for start in ["2014-11-01 00:00", "2014-11-01 00:15"]:
        df.loc[2, "start_ts"] = pd.Timestamp(start)
        assert set(collect(df, g, cfg, "2014-10-16", "2014-11-01")) == {1}
        assert set(collect(df, g, cfg, "2014-11-01", "2014-12-01")) == {3}


def test_overlap_filter_and_previous_start():
    df = pd.DataFrame([
        sess(1, "u", "2014-06-01 09:00", "T1"),
        sess(2, "u", "2014-06-01 09:15", "T2"),
        sess(3, "u", "2014-06-01 09:45", "T3"),
    ])
    df["touches_suspected_gap"] = [False, True, False]
    g = NT.build_train_globals(df, towers_df(), NT.NT_DEFAULTS)
    qs = collect(df, g, NT.NT_DEFAULTS, "2014-06-01", "2014-07-01")
    assert set(qs) == {2}
    assert qs[2][0]["in_gap_or_edge"]
    assert qs[2][2][0][NT.FIDX["gap_since_prev_hours"]] == 0.25
    cfg = dict(NT.NT_DEFAULTS, filter_touches_gap=False)
    assert set(collect(df, g, cfg, "2014-06-01", "2014-07-01")) == {1, 2}


def test_next_tower_training_and_evaluation(tmp_path):
    import yaml

    from pathlib import Path

    cfg = NT.load_config(Path(__file__).resolve().parents[1] / "configs/load_smoke.yaml")
    cfg["paths"]["metrics_csv"] = str(tmp_path / "metrics.csv")
    cfg["paths"]["towers"] = str(tmp_path / "towers.parquet")
    towers_df().to_parquet(cfg["paths"]["towers"])
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    rows = []
    for day in ["2014-09-01", "2014-10-01", "2014-10-16", "2014-11-01"]:
        for i in range(8):
            rows.append(sess(len(rows), "u", f"{day} {i:02d}:00", f"T{i % 3}"))
    frame = pd.DataFrame(rows)
    for col in ["start_ts", "end_ts"]:
        frame[col] = frame[col].dt.tz_localize("Asia/Shanghai")
    path = tmp_path / "sessions.parquet"
    frame.to_parquet(path)
    meta = NT.run(str(config), str(path), str(tmp_path))
    assert meta["train_include_target"] == "drop"
    # First two targets have never been seen. The first block has no global history.
    assert meta["train_groups"] == 5
    assert meta["train_stats"]["train_target_dropped"] == 2
    assert meta["train_globals_policy"] == "expanding_7d_strict_before_block"
    assert meta["model_metadata"]["save_load_verified"]
    assert meta["model_metadata"]["n_features"] == 21
    assert not NT.verify_next_tower_artifacts(str(tmp_path))
    metrics = pd.read_csv(tmp_path / "next_tower_metrics.csv")
    assert set(metrics.split) == {"tuning", "val_select", "test"}
    assert set(metrics.query("scenario == 'all'").n_evaluable) == {7}
    assert set(pd.read_parquet(tmp_path / "next_tower_predictions.parquet").session_id) == set(range(24, 31))
    (tmp_path / "catboost_ranker.cbm").unlink()
    assert "missing: catboost_ranker.cbm" in NT.verify_next_tower_artifacts(str(tmp_path))


def _june_queries(extra):
    # One completed T1 -> T2, then two fixed June queries (both targets T1).
    rows = [
        sess(1, "past", "2014-06-01 08:00", "T1"),
        sess(2, "past", "2014-06-01 09:00", "T2"),
        sess(3, "focus", "2014-06-08 00:00", "T1"),
        sess(4, "focus", "2014-06-08 01:00", "T1"),
        sess(5, "focus", "2014-06-08 02:00", "T1"),
    ]
    df = pd.DataFrame(rows + extra)
    cfg = dict(NT.NT_DEFAULTS, train_include_target="drop")
    # Rebuild the full evaluation snapshot in BOTH runs, just like run().
    full = NT.build_train_globals(df, towers_df(), cfg)
    queries = collect(df, full, cfg, "2014-06-01", "2014-10-01", mode="train")
    return full, {sid: queries[sid][1:] for sid in (3, 4)}


def test_september_cannot_change_june_training_candidates_or_features():
    extra = []
    for i in range(50):
        extra.extend([
            sess(10 + 2 * i, f"late{i}", "2014-09-01 08:00", "T1"),
            sess(11 + 2 * i, f"late{i}", "2014-09-01 09:00", "T2"),
        ])
    extra.append(sess(110, "new", "2014-09-02 00:00", "T5"))
    before, base = _june_queries([])
    after, changed = _june_queries(extra)
    assert (before.markov["T1"]["T2"], after.markov["T1"]["T2"]) == (1, 51)
    for sid, (cands, features) in base.items():
        new_cands, new_features = changed[sid]
        assert features[cands.index("T2")][NT.FIDX["trans_count"]] == 1
        assert new_features[new_cands.index("T2")][NT.FIDX["trans_count"]] == 1
        assert cands == new_cands and "T5" not in cands
        assert all(len(row) == len(NT.FEATURES) for row in features)
        np.testing.assert_array_equal(features, new_features)


def test_training_cutoff_excludes_simultaneous_and_unfinished_transitions():
    _, base = _june_queries([])
    _, changed = _june_queries([
        sess(6, "past", "2014-06-08 00:00", "T5"),
        sess(7, "past", "2014-06-08 03:00", "T4"),
    ])
    assert base[3] == changed[3]
    # The previous personal visit is visible even within a single block.
    cands, feats = changed[4]
    assert feats[cands.index("T1")][NT.FIDX["user_count"]] == 1


def test_transition_becomes_available_in_next_block_only():
    df = pd.DataFrame([
        sess(1, "history", "2014-06-07 23:00", "T1"),
        sess(2, "history", "2014-06-08 00:00", "T2"),
        sess(3, "early", "2014-06-08 01:00", "T1"),
        sess(4, "early", "2014-06-08 02:00", "T1"),
        sess(5, "late", "2014-06-15 01:00", "T1"),
        sess(6, "late", "2014-06-15 02:00", "T1"),
    ])
    cfg = dict(NT.NT_DEFAULTS, train_include_target="drop")
    full = NT.build_train_globals(df, towers_df(), cfg)
    qs = collect(df, full, cfg, "2014-06-01", "2014-10-01", mode="train")
    assert "T2" not in qs[3][1]
    _, cands, features = qs[5]
    assert features[cands.index("T2")][NT.FIDX["trans_count"]] == 1

import numpy as np
import pandas as pd
import pytest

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
    # в train-режиме цель подмешивается легально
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

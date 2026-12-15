import numpy as np
import pandas as pd
import polars as pl
import pytest

from src.downtime_data import episodes, examples, features, past_index, profile
from src.downtime_demo import notifications
from src.downtime_scores import km_median, suppress


def test_hour_example():
    a = np.array([[1, 0, 0, 0, 0, 1, 1, 1, 1]])
    e = episodes(a)
    d = examples(a, e, 1, 9, "post15")
    assert d[["t", "remaining", "label"]].values.tolist() == [[2, 45, 1]]
    assert examples(a, e, 1, 9, "early").iloc[0].label == 1


def test_unknown_splits():
    e = episodes(np.array([[0, 1, 0, -1, 0, 0, 1, 0]]))
    assert e.s.tolist() == [0, 2, 4, 7]
    assert e.left.tolist() == [True, False, True, False]
    assert e.right.tolist() == [False, True, False, True]


def test_short_right_censored():
    a = np.array([[1, 0, 0, -1, 0, 0, 1, 1, 1]])
    d = examples(a, episodes(a), 1, 9, "post15")
    assert len(d) == 1 and d.label.iloc[0] == -1 and not d.complete.iloc[0]
    assert not examples(a, episodes(a), 1, 9, "early").valid.any()


def test_long_right_censored():
    a = np.array([[1, 0, 0, 0, 0, -1, 1]])
    d = examples(a, episodes(a), 1, 7, "post15")
    assert d.label.item() == 1 and not d.complete.item()


def test_split():
    a = np.array([[1, 0, 0, 0, 1, 1, 1, 1, 1]])
    e = episodes(a)
    assert examples(a, e, 1, 4, "post15").label.item() == -1
    assert examples(a, e, 1, 5, "post15").label.item() == 0
    assert not examples(a, e, 1, 8, "early").valid.any()


def test_horizon_exclusive():
    a = np.array([[1, 1, 1, 1, 1, 0, 0, 0, 0, 1]])
    d = examples(a, episodes(a), 1, 10, "early")
    assert d.label.tolist()[:2] == [0, 1] and 6 not in d.t.tolist()


def test_no_future_information():
    def x(after):
        a = np.ones((2, 1100), dtype="i1")
        a[0, 850:858] = 0
        a[0, 899:after] = 0
        y = a.astype("f")
        day = np.arange(1100) // 96 % 7
        return features(
            pd.DataFrame({"j": [0], "t": [900]}),
            y,
            a,
            profile(y, a, 800, day),
            np.array([[1], [0]]),
            past_index(episodes(a), 1100),
            day,
            "post15",
        )

    pd.testing.assert_frame_equal(x(900), x(950))


def test_cooldown():
    j = np.array([0, 0, 0, 0, 1])
    out = suppress(j, np.array([1, 2, 4, 5, 1]), np.ones(5), np.ones(5, bool), 0.4, 4)
    assert out.tolist() == [True, False, False, True, True]


def test_km():
    assert km_median(np.array([0, 15, 45, 90]), np.array([0, 1, 1, 1])) == 45
    assert np.isnan(km_median(np.array([1]), np.array([0])))


def test_update():
    d = pl.DataFrame(
        {
            "tower_id": [1, 1, 1],
            "as_of_ts": pd.date_range("2014-11-01", periods=3, freq="1h"),
            "alert": [True] * 3,
            "scenario": ["early", "post15", "post15"],
        }
    )
    assert notifications(d)["notification"].to_list() == ["new", "update", "new"]


@pytest.mark.parametrize("drop", [0.25, 0.5, 0.75, 1.0])
def test_local_drop_vs_missing(drop):
    y = np.ones((2, 12))
    y[0, 3:7] *= 1 - drop
    a = (y > 0).astype("i1")
    assert len(episodes(a).j) == int(drop == 1)
    a[:, 3:7] = -1
    assert not len(episodes(a).j)


def test_advance_recall_strictly_before_start():
    """advance_recall = unique events alerted strictly before start / eligible_events."""
    from src.downtime_scores import evaluate_policy

    # 3 вышки, у каждой по 1 длинному простою (4 бина нулей) со стартом на t=6
    a = np.ones((3, 16), dtype="i1")
    a[:, 6:10] = 0
    ev = episodes(a)
    d = examples(a, ev, 1, 16, "early", h=4, length=4)
    x = pd.DataFrame(
        {
            "hour": np.full(len(d), 12.0),
            "activity": np.ones(len(d)),
            "usual_active": np.ones(len(d)),
        }
    )
    # Вышка 0: сигнал на t=4 (lead=30m > 0 — строго заранее)
    # Вышка 1: сигнал на t=6 (lead=0m — на границе начала, не строго заранее)
    # Вышка 2: не обнаружена
    p = np.zeros(len(d), dtype=np.float32)
    p[(d["j"] == 0) & (d["t"] == 4)] = 0.9
    p[(d["j"] == 1) & (d["t"] == 6)] = 0.9

    _, stats = evaluate_policy(d, x, p, rule=(0.5, 0.0, 0.0), ev=ev, exposure=1.0, scenario="early", cooldown=4)
    assert stats["eligible_events"] == 3
    assert stats["true_events"] == 2
    assert stats["event_recall"] == pytest.approx(2 / 3)
    assert stats["share_before_start"] == pytest.approx(1 / 2)
    assert stats["advance_recall"] == pytest.approx(1 / 3)

    # При отсутствии срабатываний advance_recall = 0.0
    _, stats_zero = evaluate_policy(d, x, np.zeros(len(d)), rule=(0.5, 0.0, 0.0), ev=ev, exposure=1.0, scenario="early", cooldown=4)
    assert stats_zero["true_events"] == 0
    assert stats_zero["advance_recall"] == 0.0

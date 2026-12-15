import numpy as np
import pandas as pd
import polars as pl
import pytest

from src.load import aggregate, build, features, graphs
from src.load_eval import summarize


def test_example():
    mean, starts, users, peak = aggregate(
        [0, 600, 900, 930], [900, 900, 1000, 930], [1, 2, 2, 3], 2
    )
    assert mean[0] == pytest.approx(4 / 3)
    assert starts.tolist() == [2, 2]
    assert users.tolist() == [2, 1]
    assert peak.tolist() == [2, 1]


def test_half_open_midnight():
    mean, _, users, peak = aggregate(
        [86399, 86400, 86401], [86400, 86401, 86403], [1, 1, 1], 97
    )
    assert np.allclose(mean[-2:], [1 / 900, 3 / 900])
    assert users[-2:].tolist() == [1, 1]
    assert peak[-2:].tolist() == [1, 1]


def test_reference():
    rng = np.random.default_rng(42)
    for _ in range(40):
        s = rng.integers(-2, 10, 35) * 300
        e = s + rng.integers(0, 8, len(s)) * 150
        u = rng.integers(4, size=len(s))
        mean, starts, users, peak = aggregate(s, e, u, 3)
        for k in range(3):
            ticks = np.arange(k * 900, (k + 1) * 900)[:, None]
            active = (s <= ticks) & (ticks < e)
            assert mean[k] == pytest.approx(active.sum(1).mean())
            assert peak[k] == active.sum(1).max()
            assert users[k] == len(set(u[active.any(0)]))
            assert starts[k] == ((s >= k * 900) & (s < (k + 1) * 900)).sum()


@pytest.mark.parametrize("h", [1, 4])
def test_future_end_and_unknown(h):
    def make(end):
        y = np.array([aggregate([899 * 900], [end], [1], 1000)[0]] * 2)
        y[:, 900 + h - 1 - 96] = np.nan
        return features(
            y,
            np.array([0]),
            np.array([900]),
            h,
            np.arange(1000) % 7,
            (np.ones((2, 96)) * 3, np.zeros(2), None),
            (np.array([[1], [0]]), np.array([[1], [0]])),
        )

    a = make(901 * 900)
    pd.testing.assert_frame_equal(a, make(960 * 900))
    assert a.lag96.item() == 3 and a.lag1.item() == 1


def test_coverage_and_no_location(tmp_path):
    g = pd.date_range("2014-06-01", periods=4, freq="15min", tz="Asia/Shanghai")
    pl.DataFrame(
        {
            "bin_start": g,
            "observation_status": ["observed_nominal"] * 2
            + ["suspected_data_gap", "right_truncated_edge"],
        }
    ).write_parquet(tmp_path / "coverage_15min.parquet")
    pl.DataFrame({"tower_id": [1], "lat": [31.0], "lon": [121.0]}).write_parquet(
        tmp_path / "towers.parquet"
    )
    f = tmp_path / "s.parquet"
    pl.DataFrame(
        {
            "tower_id": [1, None],
            "user_id": ["x", "x"],
            "start_ts": g[:2],
            "end_ts": g[1:3],
        }
    ).write_parquet(f)
    y, _, _, _, info = build(tmp_path, tmp_path / "out.parquet", g, f)
    assert info["missing_location"] == 1
    assert y[0, :2].tolist() == [1, 0]
    assert pl.read_parquet(tmp_path / "out.parquet")["session_starts"].to_list() == [
        1,
        0,
        None,
        None,
    ]


def test_graph_break():
    towers = pl.DataFrame(
        {"tower_id": [1, 2], "lat": [31.0, 31.1], "lon": [121.0, 121.1]}
    )
    events = pl.DataFrame(
        {"tower_id": [1, None, 2, 1], "u": [1] * 4, "start": [0, 5, 10, 1000]}
    )
    _, links = graphs(towers, events, np.zeros(2), 1)
    assert (links == -1).all()


def test_metrics():
    r = summarize(np.array([0, 0, 1]), np.zeros(3), np.array([1.0, 1.0, 4.0]))
    assert r["WAPE"] is None and r["macro_MAE"] == 2.5 and r["MAE"] == 2


def test_causal_partition():
    from src.load import profile

    y = np.ones((1, 960), dtype=np.float32)
    y[:, 768:] = 9999
    slots, avg, threshold = profile(y, 768)
    assert np.all(slots == 1) and avg[0] == threshold[0] == 1


def test_classify_load_regimes():
    from src.load_diagnostics import classify_load_regimes

    truth = np.array([0.0, 0.5, 1.5, 2.8, 3.5, 0.1])
    p95 = np.array([2.0, 2.0, 3.0, 3.0, 3.0, 0.0])
    reg = classify_load_regimes(truth, p95, q50_pos=1.0, q90_pos=2.45)
    assert reg.tolist() == [
        "1_zero",
        "2_low",
        "3_medium",
        "4_high_le_P95",
        "5_extreme_gt_P95",
        "5_extreme_gt_P95",
    ]

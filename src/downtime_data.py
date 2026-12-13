"""15-minute grid, censoring, labels and strictly retrospective features."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import polars as pl
import pyarrow.parquet as pq
from scipy.spatial import cKDTree


def read_grid(path, grid):
    """Require the rectangular tower-major export of participant 3."""
    file = pq.ParquetFile(path)
    n = len(grid)
    m, rem = divmod(file.metadata.num_rows, n)
    if rem or not m:
        raise ValueError("Unexpected grid size")
    y = np.empty((m, n), "f")
    active = np.empty((m, n), np.int8)
    ids = np.empty(m, np.uint32)
    pos = 0
    cols = [
        "tower_id",
        "bin_start",
        "observation_status",
        "mean_concurrent_sessions",
        "session_starts",
    ]
    for batch in file.iter_batches(batch_size=n * 32, columns=cols):
        b = pl.from_arrow(batch)
        k = len(b) // n
        t = b["tower_id"].to_numpy().reshape(k, n)
        ticks = b["bin_start"].dt.epoch("ns").to_numpy().reshape(k, n)
        if not (t == t[:, :1]).all() or not (ticks == grid.as_unit("ns").asi8).all():
            raise ValueError("Expected complete sorted tower_id, bin_start grid")
        ids[pos : pos + k] = t[:, 0]
        val = b["mean_concurrent_sessions"].to_numpy()
        starts = b["session_starts"].to_numpy()
        ok = (
            (b["observation_status"] == "observed_nominal").fill_null(False).to_numpy()
            & np.isfinite(val)
            & np.isfinite(starts)
        )
        y[pos : pos + k] = np.where(ok, val, np.nan).reshape(k, n)
        active[pos : pos + k] = np.where(ok, (val > 0) | (starts > 0), -1).reshape(k, n)
        pos += k
    if len(np.unique(ids)) != m or np.any(ids[1:] <= ids[:-1]):
        raise ValueError("Expected unique ascending tower IDs")
    return ids, y, active


@dataclass
class Episodes:
    j: np.ndarray
    s: np.ndarray
    e: np.ndarray
    left: np.ndarray
    right: np.ndarray

    def export(self, ids, clock, path):
        d = (self.e - self.s) * 15
        pl.DataFrame(
            {
                "tower_id": ids[self.j],
                "start_ts": clock.gather(self.s),
                "end_ts": clock.gather(self.e),
                "duration_min": d,
                "censored": self.left | self.right,
                "left_censored": self.left,
                "right_censored": self.right,
                "observed_min": d,
            }
        ).with_columns(
            pl.when(~pl.col("censored")).then("duration_min").alias("duration_min"),
            pl.when(~pl.col("right_censored")).then("end_ts").alias("end_ts"),
        ).write_parquet(path, compression="zstd")


def episodes(a):
    """-1 unknown, 0 zero, 1 active. e is exclusive, possibly a censoring boundary."""
    zero = a == 0
    j, s = np.where(zero & ~np.pad(zero[:, :-1], ((0, 0), (1, 0))))
    _, e = np.where(zero & ~np.pad(zero[:, 1:], ((0, 0), (0, 1))))
    j, s, e = j.astype("i"), s.astype("i"), e.astype("i") + 1
    return Episodes(
        j,
        s,
        e,
        (s == 0) | (a[j, s - 1] < 0),
        (e == a.shape[1]) | (a[j, np.minimum(e, a.shape[1] - 1)] < 0),
    )


def profile(y, a, stop, weekday):
    """Frozen reference up to, but excluding, stop. Smooth rare weekly slots."""
    m = len(a)
    count = np.zeros((m, 672), "f")
    total = count.copy()
    mass = count.copy()
    for b in range(0, stop, 672):
        end = min(b + 672, stop)
        sl = (weekday[b:end] * 96 + np.arange(b, end) % 96).astype(int)
        count[:, sl] += a[:, b:end] >= 0
        total[:, sl] += a[:, b:end] == 1
        mass[:, sl] += np.nan_to_num(y[:, b:end])
    rate = total.sum(1) / count.sum(1).clip(1)
    mean = mass.sum(1) / count.sum(1).clip(1)
    return (
        rate,
        (total + 3 * rate[:, None]) / (count + 3),
        (mass + 3 * mean[:, None]) / (count + 3),
    )


def neighbors(coords, known, k):
    idx = np.flatnonzero(known)
    near = np.full((len(coords), k), -1, "i")
    if len(idx) > 1:
        lat, lon = np.radians(coords[idx]).T
        xyz = np.c_[np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
        rows = idx[cKDTree(xyz).query(xyz, k=min(k + 1, len(idx)))[1]]
        for j, r in zip(idx, rows):
            r = r[r != j][:k]
            near[j, : len(r)] = r
    return near


def examples(a, ev, lo, hi, scenario, h=4, length=4):
    """Only score labels whose outcomes are observable by the split boundary."""
    n = a.shape[1]
    if scenario == "early":
        j, r = np.where(a[:, lo - 1 : hi - 1] == 1)
        j, t = j.astype("i"), r.astype("i") + lo
        valid = t + h + length <= hi
        for offset in range(h + length):
            valid &= a[j, np.minimum(t + offset, n - 1)] >= 0
        ix = np.flatnonzero(~ev.left & (ev.e - ev.s >= length))
        starts = ev.j[ix] * n + ev.s[ix]
        key = j * n + t
        k = np.searchsorted(starts, key)
        match = np.r_[starts, np.int64(10**12)][k] < key + h
        event = np.where(match, np.r_[ix, -1][k], -1)
        return pd.DataFrame(
            {
                "j": j,
                "t": t,
                "event": event,
                "valid": valid,
                "label": np.where(valid, match, -1).astype("i1"),
            }
        )
    ix = np.flatnonzero(~ev.left & (ev.s + 1 >= lo) & (ev.s + 1 < hi))
    j, s, e = ev.j[ix], ev.s[ix], ev.e[ix]
    complete = (~ev.right[ix]) & (e < hi)
    observed = np.minimum(e, hi) - s
    long = observed >= length
    valid = complete | long
    return pd.DataFrame(
        {
            "j": j,
            "t": s + 1,
            "event": np.where(valid & long, ix, -1),
            "valid": valid,
            "label": np.where(valid, long, -1).astype("i1"),
            "complete": complete,
            "remaining": (observed - 1) * 15,
        }
    )


def past_index(ev, n):
    ok = ~(ev.left | ev.right)
    return ev.j[ok] * n + ev.e[ok], (ev.e[ok] - ev.s[ok]) * 15


def features(d, y, a, ref, near, past, weekday, scenario):
    j, t = d.j.to_numpy(), d.t.to_numpy()
    rate, freq, mean = ref
    n = a.shape[1]
    origin = t - int(scenario == "post15")
    slot = weekday[origin] * 96 + origin % 96
    expected = mean[j, slot]
    last = y[j, t - 1]
    x = {
        "hour": t // 4 % 24,
        "weekday": weekday[t],
        "activity": rate[j],
        "usual_active": freq[j, slot],
        "expected_load": expected,
        "last": last,
        "deviation": last - expected,
    }
    for lag in (2, 3, 4, 96, 672):
        x[f"lag{lag}"] = y[j, t - lag]
    x["decline"] = ((last < x["lag2"]) & (x["lag2"] < x["lag3"])).astype(float)
    for width in (4, 16, 96):
        samples = a[j[:, None], t[:, None] - np.arange(1, width + 1)]
        obs = (samples >= 0).sum(1)
        x[f"zero{width}"] = (samples == 0).sum(1) / obs.clip(1)
        x[f"coverage{width}"] = obs / width
    nei = near[j]
    v = np.where(nei >= 0, y[nei, t[:, None] - 1], np.nan)
    x["neighbor_load"] = np.nansum(v, 1) / np.isfinite(v).sum(1).clip(1)
    ends, minutes = past
    k = np.searchsorted(ends, j * n + t) - 1
    if len(ends):
        known = (k >= 0) & (ends[k] // n == j)
        x["previous_min"] = np.where(known, minutes[k], np.nan)
        x["since_previous"] = np.where(known, j * n + t - ends[k], np.nan)
    return pd.DataFrame(x, dtype="float32")

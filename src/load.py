"""15-minute tower load. All time offsets use the Asia/Shanghai project grid."""

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from catboost import CatBoostRegressor
from scipy.spatial import cKDTree

from src.prepare_data import load_config

STEP = 900
CLOCK = time.perf_counter


def aggregate(start, end, user, n):
    """Integer seconds relative to grid origin. Return four exact window statistics."""
    start, end, user = map(np.asarray, (start, end, user))
    if (end < start).any():
        raise ValueError("END < START")
    starts = np.bincount(start[(start >= 0) & (start < n * STEP)] // STEP, minlength=n)
    s, e = start.clip(0, n * STEP), end.clip(0, n * STEP)
    ok = e > s
    s, e, u = s[ok], e[ok], user[ok]
    if not len(s):
        return np.zeros(n), starts, np.zeros(n, int), np.zeros(n, int)
    # Combine simultaneous events before measuring the peak.
    ts, inv = np.unique(np.r_[s, e], return_inverse=True)
    delta = np.bincount(inv.ravel(), weights=np.r_[np.ones(len(s)), -np.ones(len(e))])
    b = ts // STEP
    changes = np.bincount(b, weights=delta, minlength=n + 1)
    carry = np.r_[0, changes.cumsum()[: n - 1]]
    area = (
        carry * STEP
        + np.bincount(b, weights=delta * (STEP - ts % STEP), minlength=n + 1)[:n]
    )
    peak = carry.copy()
    peak[b[(ts % STEP == 0) & (ts < n * STEP)]] = 0
    np.maximum.at(peak, b[ts < n * STEP], delta.cumsum()[ts < n * STEP])
    # Union of touched bin ranges per user. Count only previously uncovered tails.
    left, right = s // STEP, (e - 1) // STEP + 1
    order = np.lexsort((left, u))
    group = np.cumsum(np.r_[True, u[order][1:] != u[order][:-1]])
    offset = group.astype(np.int64) * (n + 1)
    last = np.maximum.accumulate(right[order] + offset)
    lo = np.maximum(left[order], np.r_[0, last[:-1]] - offset)
    hi = right[order]
    unique = (
        np.bincount(lo[hi > lo], minlength=n + 1)
        - np.bincount(hi[hi > lo], minlength=n + 1)
    ).cumsum()[:n]
    assert area.sum() == (e - s).sum()
    return area / STEP, starts, unique, peak.astype(int)


def build(data, path, grid, sessions):
    cov = pl.read_parquet(data / "coverage_15min.parquet").sort("bin_start")
    if not grid.equals(pd.DatetimeIndex(cov["bin_start"].to_pandas()).as_unit("ns")):
        raise ValueError("Coverage grid differs from config")
    status = cov["observation_status"].to_numpy()
    raw = pl.scan_parquet(sessions)
    total = raw.select(pl.len()).collect().item()
    origin = int(grid[0].timestamp())
    events = raw.select(
        "tower_id",
        pl.col("user_id").cast(pl.Categorical).to_physical().alias("u"),
        *[
            (pl.col(k + "_ts").dt.epoch("s") - origin).alias(k)
            for k in ("start", "end")
        ],
    ).collect()
    missing = events["tower_id"].null_count()
    all_events = events
    events = events.drop_nulls("tower_id")
    towers = (
        pl.read_parquet(data / "towers.parquet")
        .join(events.select("tower_id").unique(), on="tower_id", how="semi")
        .sort("tower_id")
    )
    ids = towers["tower_id"].to_numpy()
    n = len(grid)
    y = np.full((len(ids), n), np.nan, np.float32)
    first = np.full(len(ids), n, int)
    rows = []
    bins = cov["bin_start"]
    events = events.sort("tower_id", "start")
    for j, part in enumerate(events.partition_by("tower_id", maintain_order=True)):
        assert part["tower_id"][0] == ids[j]
        s = part["start"].to_numpy()
        first[j] = max(0, int(s[0] // STEP))
        stats = aggregate(s, part["end"].to_numpy(), part["u"].to_numpy(), n)
        valid = (status == "observed_nominal") & (np.arange(n) >= first[j])
        y[j, valid] = stats[0][valid]
        state = status.copy()
        state[: first[j]] = "before_first_start"
        rows.append(
            pl.DataFrame(
                {
                    "tower_id": np.full(n, ids[j], dtype=ids.dtype),
                    "bin_start": bins,
                    "observation_status": state,
                    "valid": valid,
                    "mean_concurrent_sessions": y[j],
                    "session_starts": stats[1],
                    "unique_active_users": stats[2],
                    "max_concurrent_sessions": stats[3],
                }
            )
            .with_columns(
                pl.col("mean_concurrent_sessions").fill_nan(None),
                pl.when("valid")
                .then(
                    pl.col(
                        "session_starts",
                        "unique_active_users",
                        "max_concurrent_sessions",
                    ).cast(pl.UInt32)
                )
                .name.keep(),
            )
            .drop("valid")
        )
        if len(rows) == 64 or j == len(ids) - 1:
            block = pl.concat(rows)
            if j < 64:
                import pyarrow.parquet as pq

                writer = pq.ParquetWriter(
                    str(path), block.to_arrow().schema, compression="zstd"
                )
            writer.write_table(block.to_arrow())
            rows.clear()
    writer.close()
    info = {
        "sessions": total,
        "missing_location": missing,
        "towers": len(ids),
        "bins": n,
        "coverage": cov.group_by("observation_status").len().to_dicts(),
    }
    return y, first, towers, all_events, info


def graphs(towers, events, first, warm):
    """Fixed June registry. Missing coordinates break transitions."""
    known = np.where(first < warm)[0]
    ids = towers["tower_id"].to_numpy()
    lat, lon = np.radians(towers.select("lat", "lon").to_numpy()).T
    xyz = np.c_[np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
    near = np.full((len(ids), 10), -1, int)
    if len(known) > 1:
        idx = cKDTree(xyz[known]).query(xyz[known], k=min(11, len(known)))[1]
        for j, row in zip(known, known[idx]):
            row = row[row != j][:10]
            near[j, : len(row)] = row
    edges = (
        events.filter(pl.col("start") < warm * STEP)
        .sort("u", "start")
        .with_columns(pl.struct("u", "start").is_duplicated().alias("tie"))
        .with_columns(pl.col("tower_id").shift().alias("src"))
        .filter(
            (pl.col("u") == pl.col("u").shift())
            & ~pl.col("tie")
            & ~pl.col("tie").shift()
            & (pl.col("src") != pl.col("tower_id"))
        )
        .group_by("tower_id", "src")
        .len()
        .sort(["tower_id", "len", "src"], descending=[False, True, False])
        .group_by("tower_id")
        .agg(pl.col("src").head(5))
    )
    links = np.full((len(ids), 5), -1, int)
    for dest, sources in edges.iter_rows():
        links[np.searchsorted(ids, dest), : len(sources)] = np.searchsorted(
            ids, sources
        )
    return near, links


def profile(y, stop):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        hist = y[:, :stop]
        slots = np.nanmedian(hist.reshape(len(y), -1, 96), axis=1)
        typical = np.nanmedian(hist, axis=1)
        avg = np.nanmean(hist, axis=1)
        q95 = np.nanpercentile(hist, 95, axis=1)
    return (
        np.nan_to_num(np.where(np.isnan(slots), typical[:, None], slots)),
        np.nan_to_num(avg),
        q95,
    )


def features(y, j, t, h, calendar, profile_data, graphs_data):
    """t is the first unseen bin. h=4 means the last quarter of the next hour."""
    slots, avg, _ = profile_data
    z = t + h - 1
    fallback = slots[j, z % 96]

    def lag(k):
        v = y[j, t - k if k < 96 else z - k]
        return np.where(np.isnan(v), fallback, v)

    x = {
        "slot": z % 96,
        "weekday": calendar[z],
        "weekend": calendar[z] >= 5,
        "activity": avg[j],
        "season": fallback,
    }
    for k in (1, 2, 4, 96, 672):
        x[f"lag{k}"] = lag(k)
    x["unknown"] = np.isnan(y[j, t - 1])
    for width in (4, 12, 96):
        a = y[j[:, None], t[:, None] - np.arange(1, width + 1)]
        count = np.isfinite(a).sum(1)
        x[f"mean{width}"] = np.nansum(a, 1) / count.clip(1)
        x[f"zero{width}"] = (a == 0).sum(1) / count.clip(1)
        x[f"coverage{width}"] = count / width
    near, links = graphs_data
    for name, graph in [("geo5", near[:, :5]), ("geo10", near), ("flow", links)]:
        neigh = graph[j]
        vals = np.where(neigh >= 0, y[neigh, t[:, None] - 1], np.nan)
        x[name] = np.nansum(vals, 1) / np.isfinite(vals).sum(1).clip(1)
    return pd.DataFrame(x, dtype="float32")


def fit(y, first, warm, cut, h, cal, prof, networks, cfg, out):
    rng = np.random.default_rng(cfg["seed"])
    settings = cfg.get("load", {})
    size = settings.get("train_rows", 600000)
    j = rng.integers(len(y), size=size)
    t = rng.integers(warm, cut - h + 1, size)
    valid = (first[j] < t) & np.isfinite(y[j, t + h - 1])
    j, t = j[valid], t[valid]
    X = pd.concat(
        [
            features(y, a, b, h, cal, prof, networks)
            for a, b in zip(np.array_split(j, 10), np.array_split(t, 10))
        ],
        ignore_index=True,
    )
    target = y[j, t + h - 1]
    cols = list(X.columns)
    models, timings = {}, {}
    for name, sel in [
        ("time", cols[:4]),
        ("history", cols[:-3]),
        ("geo5", cols[:-2]),
        ("geo10", cols[:-3] + ["geo10"]),
        ("flow", cols[:-3] + ["flow"]),
        ("both", cols),
    ]:
        tic = CLOCK()
        m = CatBoostRegressor(
            loss_function="MAE",
            iterations=settings.get("iterations", 130),
            depth=7,
            learning_rate=0.13,
            random_seed=cfg["seed"],
            allow_writing_files=False,
            verbose=False,
            thread_count=5,
        )
        m.fit(X[sel], target)
        timings[name] = CLOCK() - tic
        m.save_model(str(out / f"{name}_{h}.cbm"))
        models[name] = m
    return models, timings, len(j)


def _run_load(
    config_path="configs/default.yaml", sessions_override=None, out_dir_override=None
):
    begin = CLOCK()
    cfg = load_config(config_path)
    root = Path(config_path).resolve().parent.parent
    data = root / cfg["paths"]["data_dir"]
    out = Path(
        out_dir_override
        or root / ("results_load_sample" if sessions_override else cfg["paths"].get("load_out_dir", "results_load"))
    )
    out.mkdir(exist_ok=True, parents=True)
    split = cfg["splits"]
    grid = pd.date_range(
        split["train_start"],
        split["end"],
        freq="15min",
        inclusive="left",
        tz=cfg["timezone"],
    )
    warm = cfg.get("load", {}).get("warmup_days", 30) * 96
    cut, test = [
        grid.get_loc(pd.Timestamp(split[k], tz=cfg["timezone"]))
        for k in ("val_start", "test_start")
    ]
    cal = grid.dayofweek.to_numpy()
    y, first, towers, events, info = build(
        data,
        out / "tower_load.parquet",
        grid,
        sessions_override or data / "sessions.parquet",
    )
    print(info, flush=True)
    networks = graphs(towers, events, first, warm)
    del events
    frozen = profile(y, warm)
    history = profile(y, cut)
    info["preparation_seconds"] = CLOCK() - begin
    trained = {}
    fit_start = CLOCK()
    for h in (1, 4):
        trained[h] = fit(y, first, warm, cut, h, cal, frozen, networks, cfg, out)
        print(h, trained[h][1:], flush=True)
    info["fit_wall_seconds"] = CLOCK() - fit_start
    info["model_fit_seconds"] = sum(sum(t[1].values()) for t in trained.values())
    from src.load_eval import evaluate

    eval_start = CLOCK()
    info = evaluate(
        out,
        grid,
        cal,
        cut,
        test,
        y,
        first,
        towers,
        networks,
        history,
        trained,
        info,
        cfg,
        begin,
        None
        if sessions_override or out_dir_override
        else root / cfg["paths"]["metrics_csv"],
    )

    info["evaluation_wall_seconds"] = CLOCK() - eval_start
    return info


def run_load(config_path="configs/default.yaml", sessions_override=None, out_dir_override=None):
    import json
    from src.task35_resources import ResourceMonitor
    cfg = load_config(config_path)
    root = Path(config_path).resolve().parent.parent
    out = Path(out_dir_override or root / ("results_load_sample" if sessions_override else cfg["paths"].get("load_out_dir", "results_load")))
    with ResourceMonitor() as monitor:
        info = _run_load(config_path, sessions_override, out_dir_override)
    info.update(monitor.metadata())
    (out / "run_manifest.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--sessions", type=Path)
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    run_load(args.config, args.sessions, args.out_dir)
    from src.sync_reports import after_module

    after_module("load", args)

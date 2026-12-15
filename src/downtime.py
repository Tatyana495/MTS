"""Forecast inactivity of observed internet sessions. No equipment diagnoses."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import psutil
from catboost import CatBoostClassifier, CatBoostRegressor

from src.downtime_data import (
    episodes,
    examples,
    features,
    neighbors,
    past_index,
    profile,
    read_grid,
)
from src.downtime_scores import (
    seasonal,
    time_baselines,
)
from src.prepare_data import load_config

clock = time.perf_counter


def train(sc, lo, cut, a, ev, day, make_x, cfg, seed, out):
    opts = {
        "iterations": cfg["iterations"],
        "depth": 6,
        "learning_rate": 0.1,
        "thread_count": 5,
        "random_seed": seed,
        "verbose": False,
        "allow_writing_files": False,
    }
    d = examples(a, ev, lo, cut, sc, cfg["horizon_bins"], cfg["long_bins"])
    info = {"candidates": len(d), "unknown": int((~d.valid).sum())}
    start = clock()
    base = seasonal(d, day, sc, len(a))
    timings = {"seasonal": clock() - start}
    reg = {}
    if sc == "post15":
        info["excluded_regression"] = int((~d.complete).sum())
        start = clock()
        ref_x = make_x(d, sc, True)
        reg = time_baselines(ref_x, d)
        timings["median"] = timings["KM"] = clock() - start
        del ref_x
    valid = np.flatnonzero(d.valid)
    take = np.random.default_rng(seed).choice(
        valid, min(len(valid), cfg["train_rows"]), replace=False
    )
    info["sample"] = len(take)
    d = d.iloc[np.sort(take)].reset_index(drop=True)
    x = make_x(d, sc, True)
    candidates = {}
    for name, cols in [
        ("calendar", ["hour", "weekday", "activity", "usual_active"]),
        ("history", [c for c in x if c != "neighbor_load"]),
        ("neighbors", list(x)),
    ]:
        start = clock()
        model = CatBoostClassifier(**opts).fit(x[cols], d.label)
        timings[name] = clock() - start
        model.save_model(str(out / f"{sc}_{name}.cbm"))
        candidates[name] = model
    if sc == "post15":
        start = clock()
        reg["CatBoostMAE"] = CatBoostRegressor(loss_function="MAE", **opts).fit(
            x[d.complete], d.remaining[d.complete]
        )
        reg["CatBoostMAE"].save_model(str(out / "remaining.cbm"))
        timings["CatBoostMAE"] = clock() - start
        info["sample_complete"] = int(d.complete.sum())
    print(sc, info, flush=True)
    return base, candidates, reg, timings, info


def run_downtime(config_path="configs/default.yaml", load_dir=None, out_dir=None):
    begin = clock()
    root = Path(config_path).resolve().parents[1]
    conf = load_config(config_path)
    cfg = conf["downtime"]
    seed = conf["seed"]
    custom = load_dir is not None or out_dir is not None
    load_dir = Path(load_dir or root / conf["paths"].get("load_out_dir", "results_load"))
    out = Path(out_dir or root / conf["paths"].get("downtime_out_dir", "results_downtime"))
    out.mkdir(parents=True, exist_ok=True)
    split = conf["splits"]
    grid = pd.date_range(
        split["train_start"], split["end"], freq="15min", tz=conf["timezone"]
    )
    ticks = pl.Series("ts", grid).cast(pl.Datetime("ns", conf["timezone"]))
    day = grid.dayofweek.to_numpy(dtype="i")
    lo = cfg["warmup_days"] * 96
    cut, test = [
        grid.get_loc(pd.Timestamp(split[k], tz=conf["timezone"]))
        for k in ("val_start", "test_start")
    ]
    h, length = cfg["horizon_bins"], cfg["long_bins"]
    if lo < 672 or lo >= cut or not 1 <= h <= length:
        raise ValueError("Check warmup and horizon")
    ids, y, a = read_grid(load_dir / "tower_load.parquet", grid[:-1])
    towers = pl.read_parquet(root / conf["paths"]["data_dir"] / "towers.parquet")
    coords = (
        pl.DataFrame({"tower_id": ids})
        .join(towers, on="tower_id", how="left", maintain_order="left")
        .select("lat", "lon")
        .to_numpy()
    )
    ev = episodes(a)
    ev.export(ids, ticks, out / "downtime_events.parquet")
    past = past_index(ev, len(grid) - 1)
    near = neighbors(coords, (a[:, :lo] == 1).any(1), cfg["neighbors"])
    refs = {True: profile(y, a, lo, day), False: profile(y, a, cut, day)}

    def make_x(d, sc, training=False):
        return pd.concat(
            [
                features(
                    d.iloc[i : i + 100000], y, a, refs[training], near, past, day, sc
                )
                for i in range(0, len(d), 100000)
            ],
            ignore_index=True,
        )

    report = {
        "towers": len(ids),
        "bins": a.shape[1],
        "episodes": len(ev.s),
        "left": int(ev.left.sum()),
        "right": int(ev.right.sum()),
        "censored": int((ev.left | ev.right).sum()),
        "unknown_bins": int((a < 0).sum()),
        "seed": seed,
        "training": {},
        "evaluation": {},
        "selection": {},
    }
    print(report, flush=True)
    models = {}
    for sc in ("early", "post15"):
        *models_sc, info = train(sc, lo, cut, a, ev, day, make_x, cfg, seed, out)
        report["training"][sc] = info
        models[sc] = models_sc
    from src.downtime_eval import evaluate

    evaluate(
        out,
        load_dir,
        grid,
        ticks,
        ids,
        coords,
        y,
        a,
        ev,
        make_x,
        day,
        models,
        report,
        cut,
        test,
        cfg,
        None if custom else root / "metrics.csv",
    )
    report["seconds"] = clock() - begin
    report["rss_finish_mb"] = psutil.Process().memory_info().rss / 2**20
    (out / "run_manifest.json").write_text(
        json.dumps(report, indent=2, default=float), encoding="utf8"
    )
    if (load_dir / "load_predictions.parquet").exists():
        from src.downtime_demo import demo

        demo(out, load_dir, root / conf["paths"]["data_dir"], h)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--load-dir")
    p.add_argument("--out-dir")
    args = p.parse_args()
    run_downtime(args.config, args.load_dir, args.out_dir)
    from src.sync_reports import after_module

    after_module("downtime", args)

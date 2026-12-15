"""Chronological selection and holdout evaluation for tower load."""

import json
import time

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from src.duration import upsert_metrics_csv
from src.load import features


def summarize(j, truth, pred):
    err = np.abs(pred - truth)
    count = np.bincount(j)
    sums = np.bincount(j, weights=err)
    total = truth.sum(dtype=float)
    return {
        "MAE": err.mean(dtype=float),
        "RMSE": np.sqrt(np.mean(err**2, dtype=float)),
        "WAPE": err.sum(dtype=float) / total if total else None,
        "macro_MAE": (sums[count > 0] / count[count > 0]).mean(),
    }


def evaluate(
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
    common,
):
    import psutil

    ids = towers["tower_id"].to_numpy()
    clocks = pl.Series("bin_start", grid).cast(pl.Datetime("ns", cfg["timezone"]))
    # Peak hours are the four busiest train hours by mean load per observed tower-bin.
    hourly = np.nanmean(y[:, :cut].reshape(-1, 24, 4), axis=(0, 2))
    peak = np.argsort(hourly)[-4:]
    sparse = history[1] <= np.quantile(history[1][first < cut], 0.25)
    info.update(
        peak_hours=peak.tolist(),
        sparse_threshold=float(np.quantile(history[1][first < cut], 0.25)),
        seed=cfg["seed"],
        selected={},
        counts={},
        train_rows={},
        feature_seconds={},
    )
    rows = []
    writer = None
    info["evaluation_predict_seconds"] = 0.0
    for split, start, stop in [("validation", cut, test), ("test", test, len(grid))]:
        for h, (models, timing, ntrain) in trained.items():
            tic = time.perf_counter()
            label = f"{h * 15}m"
            key = split + "_" + label
            info["train_rows"][label] = ntrain
            # Keep forecast origin and entire target within the same split.
            j, t = np.where(first[:, None] < np.arange(start, stop - h + 1))
            j = j.astype("int32")
            t = t.astype("int32") + start
            z = t + h - 1
            truth = y[j, z]
            valid = np.isfinite(truth)
            count = len(ids) * (stop - start)
            info["counts"][key] = {
                "total": count,
                "boundary": len(ids) * (h - 1),
                "not_yet_known": count - len(j) - len(ids) * (h - 1),
                "unknown": int((~valid).sum()),
                "evaluated": int(valid.sum()),
            }
            preds = {k: np.empty(len(j), "f") for k in ["last", "day", "week", *models]}
            seconds = dict.fromkeys(preds, 0.0)
            feat_seconds = 0.0
            for left in range(0, len(j), 100000):
                sl = slice(left, left + 100000)
                start_x = time.perf_counter()
                X = features(y, j[sl], t[sl], h, cal, history, networks)
                feat_seconds += time.perf_counter() - start_x
                for name, k in zip(["last", "day", "week"], [1, 96, 672]):
                    now = time.perf_counter()
                    preds[name][sl] = X[f"lag{k}"]
                    seconds[name] += time.perf_counter() - now
                for name, m in models.items():
                    now = time.perf_counter()
                    preds[name][sl] = np.maximum(
                        0, m.predict(X[m.feature_names_], thread_count=5)
                    )
                    seconds[name] += time.perf_counter() - now
            info["feature_seconds"][key] = feat_seconds
            info["evaluation_predict_seconds"] += sum(seconds.values())
            scores = {}
            masks = {
                "all": valid,
                "peak": valid & np.isin(z // 4 % 24, peak),
                "sparse": valid & sparse[j],
                "cold": valid & (first[j] >= cut),
                "high": valid & (truth > history[2][j]),
            }
            totals = {
                "all": count,
                "peak": int(np.isin(z // 4 % 24, peak).sum()),
                "sparse": int(sparse[j].sum()),
                "cold": int((first[j] >= cut).sum()),
                "high": int(masks["high"].sum()),
            }
            for scenario, mask in masks.items():
                if not mask.any():
                    continue
                truth_s, j_s = truth[mask], j[mask]
                for name, p in preds.items():
                    result = summarize(j_s, truth_s, p[mask])
                    if scenario == "all":
                        scores[name] = result["MAE"]
                    for metric, v in result.items():
                        rows.append(
                            {
                                "task": "load",
                                "split": split,
                                "scenario": scenario,
                                "model": label + "_" + name,
                                "metric": metric,
                                "value": v,
                                "n_evaluable": len(j_s),
                                "n_total": totals[scenario],
                                "seed": cfg["seed"],
                                "train_seconds": timing.get(name, 0.0),
                                "inference_seconds": seconds[name],
                            }
                        )
            if split == "validation":
                info["selected"][label] = min(scores, key=scores.get)
            best = info["selected"][label]
            print(key, best, scores, time.perf_counter() - tic, flush=True)
            for left in range(0, len(j), 500000):
                sl = slice(left, left + 500000)
                a, b = j[sl], z[sl]
                forecast = preds[best][sl]
                tab = (
                    pl.DataFrame(
                        {
                            "as_of_ts": clocks.gather(t[sl]),
                            "tower_id": ids[a],
                            "target_bin_start": clocks.gather(b),
                            "predicted_load": forecast,
                            "horizon_min": np.full(len(a), 15 * h, np.int16),
                            "seasonal_expected": history[0][a, b % 96],
                            "train_p95": history[2][a],
                        }
                    )
                    .with_columns(pl.col("train_p95").fill_nan(None))
                    .with_columns(
                        (pl.col("predicted_load") > pl.col("train_p95")).alias(
                            "predicted_high"
                        )
                    )
                    .to_arrow()
                )
                if writer is None:
                    writer = pq.ParquetWriter(
                        str(out / "load_predictions.parquet"),
                        tab.schema,
                        compression="zstd",
                    )
                writer.write_table(tab)
            if split == "test" and h == 1:
                from src.load_plot import plot

                plot(out, grid, y, j, t, preds[best], history, test)
            del preds, j, t, z, truth, masks
    writer.close()
    metrics = pl.DataFrame(rows)
    metrics.write_csv(out / "metrics.csv")
    if common:
        # The duration manifest hashes its own CSV. Never invalidate that file.
        shared = out.parent / "metrics.csv"
        if common.exists() and common.resolve() != shared.resolve():
            previous = pl.read_csv(common)
            for task in previous["task"].unique():
                if task != "load":
                    upsert_metrics_csv(
                        previous.filter(pl.col("task") == task), shared, task
                    )
        upsert_metrics_csv(metrics, shared, "load")
    info["seconds"] = time.perf_counter() - begin
    info["rss_at_finish_mb"] = psutil.Process().memory_info().rss / 2**20
    (out / "run_manifest.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info

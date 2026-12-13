"""Offline geographical view and a unified stream of notifications."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from matplotlib import pyplot as plt


def notifications(d, h=4):
    alerts = d.filter(pl.col("alert")).sort("tower_id", "as_of_ts")
    early = alerts.filter(pl.col("scenario") == "early").select(
        "tower_id", pl.col("as_of_ts").alias("previous_early")
    )
    return alerts.join_asof(
        early,
        left_on="as_of_ts",
        right_on="previous_early",
        by="tower_id",
        tolerance=f"{h * 15}m",
        check_sortedness=False,
    ).with_columns(
        pl.when(
            (pl.col("scenario") == "post15") & pl.col("previous_early").is_not_null()
        )
        .then(pl.lit("update"))
        .otherwise(pl.lit("new"))
        .alias("notification")
    )


def demo(out, load_dir, data, h=4):
    d = pl.read_parquet(out / "downtime_predictions.parquet")
    alerts = notifications(d, h)
    alerts.write_parquet(out / "notifications.parquet")
    # Fixed local snapshot. No future load or scoring labels appear in the display.
    date = pd.Timestamp("2014-11-12 12:00", tz="Asia/Shanghai")
    if d.filter(pl.col("as_of_ts") == date).is_empty():
        date = d["as_of_ts"].max()
    obs = (
        pl.scan_parquet(load_dir / "tower_load.parquet")
        .filter(pl.col("bin_start") == date - pd.Timedelta(minutes=15))
        .select("tower_id", "observation_status", "mean_concurrent_sessions")
        .collect()
    )
    pred = (
        pl.scan_parquet(load_dir / "load_predictions.parquet")
        .filter((pl.col("as_of_ts") == date) & (pl.col("horizon_min") == 15))
        .select("tower_id", "predicted_load", "seasonal_expected")
        .collect()
    )
    snap = (
        obs.join(pred, on="tower_id", how="left")
        .join(pl.read_parquet(data / "towers.parquet"), on="tower_id")
        .join(
            d.filter(pl.col("as_of_ts") == date).select(
                "tower_id",
                "scenario",
                "long_gap_probability",
                "alert",
                "predicted_remaining_min",
                "zero_share_4h",
                "usual_active",
                "neighbor_load",
                "reason_code",
            ),
            on="tower_id",
            how="left",
        )
        .sort("tower_id")
    )
    snap.write_parquet(out / "risk_snapshot.parquet")
    cfg_path = data.parent / "configs" / "default.yaml"
    gb = {"lat_min": 30.6, "lat_max": 31.9, "lon_min": 120.8, "lon_max": 122.1}
    if cfg_path.exists():
        from src.prepare_data import load_config

        gb = load_config(cfg_path).get("data_preparation", {}).get("geo_box", gb)
    vis = snap.filter(
        pl.col("lat").is_between(gb["lat_min"], gb["lat_max"])
        & pl.col("lon").is_between(gb["lon_min"], gb["lon_max"])
    )
    records = []
    for i, r in enumerate(vis.to_dicts()):
        r["name"] = f"T{i + 1:04}"
        del r["tower_id"]
        r["x"] = round((r.pop("lon") - gb["lon_min"]) * 500, 1)
        r["y"] = round((gb["lat_max"] - r.pop("lat")) * 580, 1)
        records.append(
            {k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()}
        )
    page = Path(__file__).with_name("risk_template.html").read_text(encoding="utf8")
    (out / "risk_map.html").write_text(
        page.replace("DATA_HERE", json.dumps(records, allow_nan=False)).replace(
            "DATE_HERE", date.strftime("%d.%m.%Y %H:%M")
        ),
        encoding="utf8",
    )
    metrics = pd.read_csv(out / "metrics.csv")
    meta = json.loads((out / "run_manifest.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, sc, title in zip(
        axes, ["early", "post15"], ["До первого нулевого окна", "После 15 минут тишины"]
    ):
        best = meta["selection"][sc]["classifier"]
        m = metrics.query("split=='test' and scenario==@sc")
        for delta, model, color, label in [
            (-0.17, "seasonal", "#97b1c8", "Сезонная частота"),
            (0.17, best, "#007b75", "Выбор октября"),
        ]:
            values = (
                m[m.model == model]
                .set_index("metric")
                .value[["AP", "event_precision", "event_recall", "event_F1"]]
            )
            bars = ax.bar(np.arange(4) + delta, values, 0.33, color=color, label=label)
            ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
        ax.set_xticks(range(4), ["AP", "Точность", "Полнота", "F1"])
        ax.set_ylim(0, 1.12)
        ax.set_title(title, loc="left", fontweight="bold", pad=12, color="#16324a")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(
            ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.10), frameon=False
        )
    fig.savefig(out / "performance.png", dpi=155)
    plt.close(fig)
    print(alerts.group_by("notification").len(), vis.height, len(records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results_downtime"))
    parser.add_argument("--load-dir", type=Path, default=Path("results_load"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    demo(args.out, args.load_dir, args.data)

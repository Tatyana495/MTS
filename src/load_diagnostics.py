"""Reproducible regime diagnostics for Part 3 (Tower Load).

Generates:
- reports/load/regime_analysis.csv
- reports/load/regime_comparison.png

Regimes on November holdout (strictly causal thresholds from train June-September):
  1_zero           : truth == 0 and truth <= train_p95
  2_low            : 0 < truth <= Q50(train positive load) and truth <= train_p95
  3_medium         : Q50 < truth <= Q90(train positive load) and truth <= train_p95
  4_high_le_P95    : truth > Q90(train positive load) and truth <= train_p95
  5_extreme_gt_P95 : truth > train_p95

Usage:
    python -m src.load_diagnostics --config configs/default.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

from src.prepare_data import load_config


def classify_load_regimes(
    truth: np.ndarray,
    train_p95: np.ndarray,
    q50_pos: float,
    q90_pos: float,
) -> np.ndarray:
    """Assigns each observed tower-bin to one of 5 load regimes."""
    ext = np.isfinite(train_p95) & (truth > train_p95)
    reg = np.full(len(truth), "4_high_le_P95", dtype=object)
    reg[(truth == 0) & ~ext] = "1_zero"
    reg[(truth > 0) & (truth <= q50_pos) & ~ext] = "2_low"
    reg[(truth > q50_pos) & (truth <= q90_pos) & ~ext] = "3_medium"
    reg[ext] = "5_extreme_gt_P95"
    return reg


def compute_regime_table(
    tower_load_path: Path,
    predictions_path: Path,
    config_path: Path,
) -> pd.DataFrame:
    cfg = load_config(config_path)
    tz = cfg["timezone"]
    val_start = pd.Timestamp(cfg["splits"]["val_start"], tz=tz)
    test_start = pd.Timestamp(cfg["splits"]["test_start"], tz=tz)

    tl = pl.read_parquet(
        tower_load_path,
        columns=["tower_id", "bin_start", "observation_status", "mean_concurrent_sessions"],
    ).sort(["tower_id", "bin_start"])

    # Strictly causal train positive load quantiles (June-September)
    tr_pos = tl.filter(
        (pl.col("bin_start") < val_start)
        & (pl.col("observation_status") == "observed_nominal")
        & (pl.col("mean_concurrent_sessions") > 0)
    )["mean_concurrent_sessions"].to_numpy()
    q50_pos = float(np.quantile(tr_pos, 0.50))
    q90_pos = float(np.quantile(tr_pos, 0.90))

    # Build last-observed-bin lookup (bin_start = as_of_ts - 15 min)
    ts_dtype = tl.schema["bin_start"]
    tl_prev = tl.select(
        "tower_id",
        (pl.col("bin_start") + pl.duration(minutes=15)).cast(ts_dtype).alias("as_of_ts"),
        pl.col("mean_concurrent_sessions").alias("last_obs"),
    )
    tl_tgt = tl.select(
        "tower_id",
        pl.col("bin_start").alias("target_bin_start"),
        pl.col("mean_concurrent_sessions").alias("truth"),
    )

    lp = pl.read_parquet(predictions_path).filter(pl.col("as_of_ts") >= test_start)
    rows: list[dict] = []
    regime_order = [
        "1_zero",
        "2_low",
        "3_medium",
        "4_high_le_P95",
        "5_extreme_gt_P95",
    ]
    for horizon in (15, 60):
        sub = (
            lp.filter(pl.col("horizon_min") == horizon)
            .join(tl_tgt, on=["tower_id", "target_bin_start"], how="inner")
            .join(tl_prev, on=["tower_id", "as_of_ts"], how="left")
            .filter(pl.col("truth").is_not_null())
            .with_columns(
                pl.col("last_obs")
                .fill_null(pl.col("seasonal_expected"))
                .alias("pred_last")
            )
        )
        truth = sub["truth"].to_numpy().astype(np.float64)
        pred_cb = sub["predicted_load"].to_numpy().astype(np.float64)
        pred_last = sub["pred_last"].to_numpy().astype(np.float64)
        p95 = sub["train_p95"].fill_null(np.nan).to_numpy().astype(np.float64)

        regimes = classify_load_regimes(truth, p95, q50_pos, q90_pos)
        for reg_name in regime_order:
            m = regimes == reg_name
            if not m.any():
                continue
            y_m = truth[m]
            cb_m = pred_cb[m]
            ls_m = pred_last[m]
            mae_last = float(np.abs(ls_m - y_m).mean())
            mae_cb = float(np.abs(cb_m - y_m).mean())
            rel_diff = round((mae_cb / mae_last - 1.0) * 100.0, 2) if mae_last > 0 else 0.0
            rows.append(
                {
                    "horizon_min": horizon,
                    "regime": reg_name,
                    "n": int(m.sum()),
                    "mean_truth": float(y_m.mean()),
                    "mae_last": mae_last,
                    "mae_catboost": mae_cb,
                    "rel_diff_pct": rel_diff,
                    "bias_last": float((ls_m - y_m).mean()),
                    "bias_catboost": float((cb_m - y_m).mean()),
                }
            )
    return pd.DataFrame(rows)


def plot_regime_comparison(df: pd.DataFrame, out_png: Path) -> None:
    labels_ru = {
        "1_zero": "Нулевая\n(y = 0)",
        "2_low": "Низкая\n(0 < y ≤ Q50)",
        "3_medium": "Средняя\n(Q50 < y ≤ Q90)",
        "4_high_le_P95": "Высокая\n(Q90 < y ≤ P95)",
        "5_extreme_gt_P95": "Экстремальная\n(y > P95)",
    }
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), layout="constrained")
    for ax, h, title in zip(
        axes,
        (15, 60),
        ("Горизонт 15 минут (CatBoost both vs last)", "Горизонт 60 минут (CatBoost geo5 vs last)"),
    ):
        sub = df[df["horizon_min"] == h].reset_index(drop=True)
        x = np.arange(len(sub))
        w = 0.36
        ax.bar(x - w / 2, sub["mae_last"], w, label="Baseline (last)", color="#97b1c8")
        ax.bar(x + w / 2, sub["mae_catboost"], w, label="CatBoost", color="#007b75")
        for i, r in sub.iterrows():
            ymax = max(r["mae_last"], r["mae_catboost"])
            sign = "+" if r["rel_diff_pct"] > 0 else ""
            color = "#c0392b" if r["rel_diff_pct"] > 0 else "#007b75"
            ax.text(
                i,
                ymax * 1.03 + 0.01,
                f"{sign}{r['rel_diff_pct']:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color=color,
            )
        ax.set_xticks(x, [labels_ru.get(r, r) for r in sub["regime"]], fontsize=8.5)
        ax.set_ylabel("MAE (одновременные сессии)")
        ax.set_title(title, loc="left", fontweight="bold", color="#16324a")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(frameon=False, loc="upper left")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=155)
    plt.close(fig)


def run_load_diagnostics(
    config_path: Path = Path("configs/default.yaml"),
    load_dir: Path | None = None,
    out_dir: Path | None = None,
) -> pd.DataFrame:
    root = Path(config_path).resolve().parents[1]
    load_dir = Path(load_dir or root / "results_load")
    out_dir = Path(out_dir or root / "reports" / "load")
    out_dir.mkdir(parents=True, exist_ok=True)
    df = compute_regime_table(
        load_dir / "tower_load.parquet",
        load_dir / "load_predictions.parquet",
        config_path,
    )
    df.to_csv(out_dir / "regime_analysis.csv", index=False)
    plot_regime_comparison(df, out_dir / "regime_comparison.png")
    from src.task35_review import load_segments, resource_report
    import json
    load_segments(config_path, load_dir, out_dir)
    manifest = json.loads((load_dir / "run_manifest.json").read_text(encoding="utf-8"))
    (out_dir / "resource_usage.md").write_text(resource_report(manifest), encoding="utf-8")
    return df


def main() -> None:
    p = argparse.ArgumentParser(description="Режимная диагностика нагрузки вышек (часть 3)")
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p.add_argument("--load-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    args = p.parse_args()
    df = run_load_diagnostics(args.config, args.load_dir, args.out_dir)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

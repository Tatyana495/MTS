"""Reproducible budget & regression error-bucket diagnostics for Part 5 (Downtime).

Generates:
- reports/downtime/budget_analysis.csv
- reports/downtime/regression_error_buckets.csv

Usage:
    python -m src.downtime_diagnostics --config configs/default.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from src.downtime_data import episodes, examples, read_grid
from src.downtime_scores import suppress
from src.prepare_data import load_config

BUDGETS_PER_DAY = (10, 25, 50, 100, 250)


def _eval_early_or_post15_alerts(
    d: pd.DataFrame,
    ev,
    alert: np.ndarray,
    scenario: str,
    n_days: float,
) -> dict:
    valid = d["valid"].to_numpy()
    pos = d["label"].to_numpy() == 1
    eligible_events = int(len(np.unique(d["event"].to_numpy()[pos])))
    hits = d["event"].to_numpy()[alert & pos]
    # Unique detected events
    if len(hits) != len(np.unique(hits)):
        _, uniq_idx = np.unique(hits, return_index=True)
        hit_mask_idx = np.flatnonzero(alert & pos)[uniq_idx]
        hits = d["event"].to_numpy()[hit_mask_idx]
    else:
        hit_mask_idx = np.flatnonzero(alert & pos)
    tp = int(len(hits))
    scored_alerts = int((alert & valid).sum())
    fp = scored_alerts - tp
    prec = tp / max(1, scored_alerts)
    rec = tp / max(1, eligible_events)
    f1 = 2 * tp / max(1, scored_alerts + eligible_events)
    unique_towers = int(len(np.unique(d["j"].to_numpy()[alert & valid])))
    out = {
        "alerts_per_day": round(scored_alerts / n_days, 2),
        "unique_towers": unique_towers,
        "TP": tp,
        "FP": fp,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "event_F1": round(f1, 4),
        "share_before_start": np.nan,
        "advance_recall": np.nan,
        "median_lead_min": np.nan,
    }
    if scenario == "early":
        if tp:
            lead = (ev.s[hits] - d["t"].to_numpy()[hit_mask_idx]) * 15
            n_before = int((lead > 0).sum())
            out["share_before_start"] = round(n_before / tp, 4)
            out["advance_recall"] = round(n_before / max(1, eligible_events), 4)
            out["median_lead_min"] = round(float(np.median(lead)), 1)
        else:
            out["advance_recall"] = 0.0
    return out


def _calibrate_causal_threshold(
    d_val: pd.DataFrame,
    p_val: np.ndarray,
    target_alerts: int,
    cooldown: int,
) -> float:
    """Binary search on validation (October) to find threshold achieving <= target_alerts."""
    j = d_val["j"].to_numpy()
    t = d_val["t"].to_numpy()
    valid = d_val["valid"].to_numpy()
    allowed = np.ones(len(d_val), dtype=bool)
    lo, hi = 0.0, 1.0
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        al = suppress(j, t, p_val, allowed, mid, cooldown)
        cnt = int((al & valid).sum())
        if cnt > target_alerts:
            lo = mid
        else:
            hi = mid
    return round(float(hi), 5)


def compute_budget_and_buckets(
    config_path: Path,
    load_dir: Path,
    downtime_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    conf = load_config(config_path)
    cfg = conf["downtime"]
    split = conf["splits"]
    tz = conf["timezone"]
    grid = pd.date_range(split["train_start"], split["end"], freq="15min", tz=tz)
    cut = grid.get_loc(pd.Timestamp(split["val_start"], tz=tz))
    test = grid.get_loc(pd.Timestamp(split["test_start"], tz=tz))
    h, length = cfg["horizon_bins"], cfg["long_bins"]

    ids, _, a = read_grid(load_dir / "tower_load.parquet", grid[:-1])
    ev = episodes(a)
    id_to_j = {int(tid): idx for idx, tid in enumerate(ids)}
    ts_to_t = {int(ts.value): idx for idx, ts in enumerate(grid[:-1])}

    preds = pl.read_parquet(
        downtime_dir / "downtime_predictions.parquet",
        columns=["tower_id", "as_of_ts", "scenario", "long_gap_probability", "predicted_remaining_min"],
    )

    val_days = float((test - cut) / 96.0)
    test_days = float((a.shape[1] - test) / 96.0)

    budget_rows: list[dict] = []
    bucket_df = pd.DataFrame()

    for sc in ("early", "post15"):
        cooldown = h if sc == "early" else 1
        sub_p = preds.filter(pl.col("scenario") == sc)
        p_j = np.array([id_to_j[int(x)] for x in sub_p["tower_id"].to_numpy()], dtype=np.int32)
        p_t = np.array([ts_to_t[int(x)] for x in sub_p["as_of_ts"].dt.epoch("ns").to_numpy()], dtype=np.int32)
        p_prob = sub_p["long_gap_probability"].to_numpy().astype(np.float32)
        p_rem = sub_p["predicted_remaining_min"].to_numpy().astype(np.float32)

        # Build lookup keyed by (j * n_bins + t)
        n_bins = a.shape[1]
        p_key = p_j.astype(np.int64) * n_bins + p_t.astype(np.int64)
        order_p = np.argsort(p_key)
        p_key_s = p_key[order_p]
        p_prob_s = p_prob[order_p]
        p_rem_s = p_rem[order_p]

        def _align_probs(d_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
            dk = d_df["j"].to_numpy().astype(np.int64) * n_bins + d_df["t"].to_numpy().astype(np.int64)
            idx = np.searchsorted(p_key_s, dk)
            assert np.all(p_key_s[idx] == dk), f"Alignment mismatch for {sc}"
            return p_prob_s[idx], p_rem_s[idx]

        d_val = examples(a, ev, cut, test, sc, h, length)
        d_test = examples(a, ev, test, a.shape[1], sc, h, length)
        prob_val, _ = _align_probs(d_val)
        prob_test, rem_test = _align_probs(d_test)

        # 1. Budget analysis (online causal calibrated on Oct vs retrospective top-K/day on Nov)
        j_test = d_test["j"].to_numpy()
        t_test = d_test["t"].to_numpy()
        allowed_test = np.ones(len(d_test), dtype=bool)
        day_idx = (t_test - test) // 96

        for b_day in BUDGETS_PER_DAY:
            thr_val = _calibrate_causal_threshold(
                d_val, prob_val, target_alerts=int(round(b_day * val_days)), cooldown=cooldown
            )
            al_online = suppress(j_test, t_test, prob_test, allowed_test, thr_val, cooldown)
            st_on = _eval_early_or_post15_alerts(d_test, ev, al_online, sc, test_days)
            budget_rows.append(
                {
                    "scenario": sc,
                    "policy": "online_causal",
                    "budget_per_day": b_day,
                    "val_threshold": thr_val,
                    **st_on,
                }
            )

            # Retrospective upper bound: top b_day scored alerts per day (post-hoc)
            al_retro = np.zeros(len(d_test), dtype=bool)
            for day_i in range(int(test_days)):
                dm = (day_idx == day_i) & d_test["valid"].to_numpy()
                idxs = np.flatnonzero(dm)
                if len(idxs) == 0:
                    continue
                ord_d = idxs[np.argsort(-prob_test[idxs], kind="mergesort")]
                # Respect cooldown greedily by highest probability
                chosen: list[int] = []
                last_by_j: dict[int, list[int]] = {}
                for k_idx in ord_d:
                    jj = int(j_test[k_idx])
                    tt = int(t_test[k_idx])
                    prev_ts = last_by_j.get(jj, [])
                    if any(abs(tt - pt) < cooldown for pt in prev_ts):
                        continue
                    chosen.append(k_idx)
                    last_by_j.setdefault(jj, []).append(tt)
                    if len(chosen) >= b_day:
                        break
                al_retro[chosen] = True
            st_re = _eval_early_or_post15_alerts(d_test, ev, al_retro, sc, test_days)
            budget_rows.append(
                {
                    "scenario": sc,
                    "policy": "retrospective_upper_bound",
                    "budget_per_day": b_day,
                    "val_threshold": np.nan,
                    **st_re,
                }
            )

        # 2. Regression error buckets for post15 complete episodes
        if sc == "post15":
            comp = d_test["complete"].to_numpy()
            y_true = d_test["remaining"].to_numpy()[comp].astype(np.float64)
            y_pred = rem_test[comp].astype(np.float64)
            buckets = [
                ("0-45m", (y_true >= 0) & (y_true <= 45)),
                ("46-120m", (y_true > 45) & (y_true <= 120)),
                ("121-360m", (y_true > 120) & (y_true <= 360)),
                ("361-1440m", (y_true > 360) & (y_true <= 1440)),
                (">1440m", y_true > 1440),
            ]
            b_rows = []
            for label, mask in buckets:
                yt = y_true[mask]
                yp = y_pred[mask]
                diff = yp - yt
                b_rows.append(
                    {
                        "bucket": label,
                        "n": int(mask.sum()),
                        "mean_y": round(float(yt.mean()), 2),
                        "mean_p": round(float(yp.mean()), 2),
                        "MAE": round(float(np.abs(diff).mean()), 2),
                        "MedAE": round(float(np.median(np.abs(diff))), 2),
                        "bias": round(float(diff.mean()), 2),
                    }
                )
            bucket_df = pd.DataFrame(b_rows)

    return pd.DataFrame(budget_rows), bucket_df


def run_downtime_diagnostics(
    config_path: Path = Path("configs/default.yaml"),
    load_dir: Path | None = None,
    downtime_dir: Path | None = None,
    out_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = Path(config_path).resolve().parents[1]
    load_dir = Path(load_dir or root / "results_load")
    downtime_dir = Path(downtime_dir or root / "results_downtime")
    out_dir = Path(out_dir or root / "reports" / "downtime")
    out_dir.mkdir(parents=True, exist_ok=True)
    budget_df, bucket_df = compute_budget_and_buckets(config_path, load_dir, downtime_dir)
    budget_df.to_csv(out_dir / "budget_analysis.csv", index=False)
    bucket_df.to_csv(out_dir / "regression_error_buckets.csv", index=False)
    from src.task35_review import downtime_extended, budget_plot
    downtime_extended(config_path, load_dir, downtime_dir, out_dir)
    budget_plot(budget_df, out_dir / "budget_precision_recall.png")
    return budget_df, bucket_df


def main() -> None:
    p = argparse.ArgumentParser(description="Диагностика бюджетов и ошибок регрессии простоев (часть 5)")
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p.add_argument("--load-dir", type=Path, default=None)
    p.add_argument("--downtime-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    args = p.parse_args()
    budget_df, bucket_df = run_downtime_diagnostics(
        args.config, args.load_dir, args.downtime_dir, args.out_dir
    )
    print("=== BUDGET ANALYSIS ===")
    print(budget_df.to_string(index=False))
    print("\n=== REGRESSION ERROR BUCKETS ===")
    print(bucket_df.to_string(index=False))


if __name__ == "__main__":
    main()

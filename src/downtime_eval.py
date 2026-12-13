"""October policy choice, November holdout, Parquet export."""

import time

import numpy as np
import pandas as pd
import polars as pl
import pyarrow.parquet as pq

from src.downtime_scores import (
    evaluate_policy,
    gate,
    group_id,
    probability_scores,
    seasonal_key,
    select_rule,
)
from src.duration import upsert_metrics_csv


def export(writer, out, d, x, p, remaining, alerts, rule, ids, ticks, sc):
    allowed = gate(x, *rule[1:])
    reason = np.select(
        [
            ~allowed,
            ~alerts & (p >= rule[0]),
            ~alerts,
            x.decline > 0,
            x.usual_active >= 0.5,
            x.zero16 >= 0.5,
        ],
        [
            "policy_filter",
            "merged",
            "below_threshold",
            "declining_load",
            "usually_active",
            "frequent_zeros",
        ],
        default="seasonal_risk",
    )
    for start in range(0, len(d), 250000):
        sl = slice(start, start + 250000)
        n = len(d.iloc[sl])
        tab = (
            pl.DataFrame(
                {
                    "tower_id": ids[d.j.to_numpy()[sl]],
                    "as_of_ts": ticks.gather(d.t.to_numpy()[sl]),
                    "long_gap_probability": p[sl].astype("f"),
                    "predicted_remaining_min": remaining[sl].astype("f"),
                    "alert": alerts[sl],
                    "reason_code": reason[sl],
                    "last_load": x["last"].to_numpy()[sl],
                    "expected_load": x.expected_load.to_numpy()[sl],
                    "usual_active": x.usual_active.to_numpy()[sl],
                    "zero_share_4h": x.zero16.to_numpy()[sl],
                    "neighbor_load": x.neighbor_load.to_numpy()[sl],
                    "eligible_for_scoring": d.valid.to_numpy()[sl],
                }
            )
            .with_columns(
                pl.lit(sc).alias("scenario"),
                pl.col("predicted_remaining_min").fill_nan(None),
            )
            .to_arrow()
        )
        if writer is None:
            writer = pq.ParquetWriter(
                str(out / "downtime_predictions.parquet"),
                tab.schema,
                compression="zstd",
            )
        assert tab.num_rows == n
        writer.write_table(tab)
    return writer


def evaluate(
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
    shared,
):
    from src.downtime_data import examples

    h, length = cfg["horizon_bins"], cfg["long_bins"]
    rows = []
    writer = None
    for split, start, stop in [("validation", cut, test), ("test", test, a.shape[1])]:
        exposure = float((a[:, start:stop] >= 0).sum() / 96)
        for sc, (base, ml, reg, timings) in models.items():
            cooldown = h if sc == "early" else 1
            d = examples(a, ev, start, stop, sc, h, length)
            x = make_x(d, sc)
            valid = d.valid.to_numpy()
            labels = d.label.to_numpy()[valid]
            key = split + "_" + sc
            summary = {
                "rows": len(d),
                "unknown": int((~valid).sum()),
                "positives": int(labels.sum()),
            }
            report["evaluation"][key] = summary
            scores = {}
            runtime = {}

            total_rows = len(d)

            def log(
                name,
                stats,
                count,
                split=split,
                sc=sc,
                total=total_rows,
                timings=timings,
                runtime=runtime,
            ):
                for metric, value in stats.items():
                    rows.append(
                        {
                            "task": "downtime",
                            "split": split,
                            "scenario": sc,
                            "model": name,
                            "metric": metric,
                            "value": float(value),
                            "n_evaluable": int(count),
                            "n_total": total,
                            "seed": report["seed"],
                            "train_seconds": timings[name],
                            "inference_seconds": runtime[name],
                        }
                    )

            probs = {}
            for name in ["seasonal", *ml]:
                tic = time.perf_counter()
                if name == "seasonal":
                    prob = base[seasonal_key(d, day, sc)]
                else:
                    model = ml[name]
                    prob = model.predict_proba(x[model.feature_names_], thread_count=5)[
                        :, 1
                    ].astype("f")
                runtime[name] = time.perf_counter() - tic
                probs[name] = prob
                m = probability_scores(labels, prob[valid])
                scores[name] = m["AP"]
                log(name, m, len(labels))
            if split == "validation":
                report["selection"][sc] = {
                    "classifier": max(scores, key=scores.get),
                    "rules": {},
                }
            policy = report["selection"][sc]
            winner = policy["classifier"]
            for name in dict.fromkeys(["seasonal", winner]):
                if split == "validation":
                    rule, trials = select_rule(d, x, probs[name], cfg, cooldown)
                    policy["rules"][name] = rule
                    pd.DataFrame(
                        trials,
                        columns=[
                            "threshold",
                            "min_activity",
                            "night_min_expected",
                            "event_F1",
                            "alerts",
                            "TP",
                        ],
                    ).to_csv(out / f"grid_{sc}_{name}.csv", index=False)
                rule = policy["rules"][name]
                alert, stats = evaluate_policy(
                    d, x, probs[name], rule, ev, exposure, sc, cooldown
                )
                log(name, stats, len(labels))
                if name == winner:
                    summary.update(stats)
            remaining = np.full(len(d), np.nan, dtype="f")
            if reg:
                all_reg = {}
                errors = {}
                complete = d.complete.to_numpy()
                summary["excluded_regression"] = int((~complete).sum())
                for name, model in reg.items():
                    tic = time.perf_counter()
                    pred = (
                        model[group_id(x)]
                        if isinstance(model, np.ndarray)
                        else model.predict(x, thread_count=5).clip(0)
                    )
                    runtime[name] = time.perf_counter() - tic
                    all_reg[name] = pred
                    diff = pred[complete] - d.remaining.to_numpy()[complete]
                    errors[name] = np.abs(diff).mean()
                    log(
                        name,
                        {
                            "MAE_min": errors[name],
                            "MedAE_min": np.median(np.abs(diff)),
                            "bias_min": diff.mean(),
                            "P90_AE_min": np.quantile(np.abs(diff), 0.9),
                        },
                        complete.sum(),
                    )
                if split == "validation":
                    policy["regressor"] = min(errors, key=errors.get)
                remaining = all_reg[policy["regressor"]]
            writer = export(
                writer, out, d, x, probs[winner], remaining, alert, rule, ids, ticks, sc
            )
            print(key, policy, summary, flush=True)
            del d, x, probs
    writer.close()
    metrics = pl.DataFrame(rows)
    metrics.write_csv(out / "metrics.csv")
    if shared:
        upsert_metrics_csv(metrics, shared, "downtime")

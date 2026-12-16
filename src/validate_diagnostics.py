"""Cross-check published task 3/5 diagnostics without local models or Parquet."""
from itertools import product
from math import isclose

import numpy as np
import pandas as pd
from PIL import Image

from src.task35_review import resource_report


def require(ok, name, detail):
    if not ok:
        raise ValueError(f"{name}: {detail}")


def close(name, field, actual, expected, tol=1e-8):
    require(isclose(actual, expected, abs_tol=tol, rel_tol=1e-7),
            name, f"{field}: {actual} != {expected}")


def table(path, keys, expected, values):
    df = pd.read_csv(path)
    cols = keys + values
    require(set(cols) <= set(df), path.name, "отсутствуют обязательные столбцы")
    require(not df.duplicated(keys).any(), path.name, "повтор ключа")
    df = df.set_index(keys)
    require(set(df.index) == set(expected), path.name, "неверный набор ключей")
    for key in values:
        v = df[key]
        require(pd.api.types.is_numeric_dtype(v) and np.isfinite(v).all(), path.name, key)
        if key != "bias":
            require((v >= 0).all(), path.name, key)
        if key in {"n", "n_towers", "TP", "FP"}:
            require((v % 1 == 0).all(), path.name, key)
    return df


def check_load(folder, manifest, metrics, regimes):
    name = "segment_analysis.csv"
    groups = ["top20", "top10pct", "top25pct"]
    segments = ["all", "nonzero", *groups, *(g + "_nonzero" for g in groups)]
    rows = table(folder / name, ["horizon_min", "segment", "model"],
                 product([15, 60], segments, ["last", "selected"]),
                 ["n", "n_towers", "MAE", "RMSE", "WAPE", "bias"])
    for h in (15, 60):
        rg = regimes[regimes.horizon_min == h]
        for seg in segments:
            base = rows.loc[h, seg, "last"]
            for model in ("selected", "last"):
                row = rows.loc[h, seg, model]
                tag = f"{h} {seg} {model}"
                require(0 < row.n_towers <= row.n == base.n and row.n_towers == base.n_towers,
                        name, tag + " n/n_towers")
                require(abs(row.bias) <= row.MAE + 1e-8 and row.MAE <= row.RMSE + 1e-8,
                        name, tag + " bias/MAE/RMSE")
                # For a given slice both methods must use the same sum of targets.
                close(name, tag + " WAPE", row.MAE * base.WAPE, base.MAE * row.WAPE)
                if seg == "all":
                    suffix = manifest["selected"][f"{h}m"] if model == "selected" else "last"
                    block = metrics[(metrics.split == "test") & (metrics.scenario == "all")
                                    & (metrics.model == f"{h}m_{suffix}")].set_index("metric")
                    for key in ("MAE", "RMSE", "WAPE"):
                        close(name, tag + key, row[key], block.at[key, "value"])
                        require(row.n == block.at[key, "n_evaluable"], name, tag + " n")
                if seg in ("all", "nonzero"):
                    part = rg if seg == "all" else rg[rg.regime != "1_zero"]
                    require(part.n.sum() == row.n, name, tag + " regime_analysis n")
                    method = "catboost" if model == "selected" else "last"
                    for key in ("MAE", "bias"):
                        ref = np.average(part[f"{key.lower()}_{method}"], weights=part.n)
                        close(name, tag + key, row[key], ref, 1e-6)
            if seg.endswith("_nonzero"):
                full = rows.loc[h, seg.removesuffix("_nonzero"), "last"]
                require(base.n <= full.n and base.n_towers <= full.n_towers, name, seg)
    usage = (folder / "resource_usage.md").read_text(encoding="utf-8")
    require(usage == resource_report(manifest), "resource_usage.md", "расхождение с run_manifest.json")


def check_events(folder, data):
    name = "lead_distribution.csv"
    te = data["te"]
    leads = ["0", "15", "30", "45"]
    rows = table(folder / name, ["lead_min"], leads + ["missed"], ["n", "share_all"])
    total = te["eligible_events"]
    hits = rows.loc[leads, "n"].sum()
    early = hits - rows.loc["0", "n"]
    require(total > 0 and rows.n.sum() == total and hits == te["true_events"], name, "число эпизодов")
    for row in rows.itertuples():
        close(name, row.Index, row.share_all, row.n / total)
    for key, ref in (("event_recall", hits / total), ("advance_recall", early / total),
                     ("share_before_start", early / max(hits, 1))):
        close(name, key, te[key], ref)
        close(name, key, data["early_cb"][key], ref)

    name = "budget_analysis.csv"
    budgets = table(folder / name, ["scenario", "policy", "budget_per_day"],
                    product(["early", "post15"], ["online_causal", "retrospective_upper_bound"],
                            [10, 25, 50, 100, 250]), ["TP", "FP", "precision", "recall", "event_F1"])
    for (scenario, policy, k), r in budgets.iterrows():
        n = (te if scenario == "early" else data["tp15"])["eligible_events"]
        alerts = r.TP + r.FP
        require(r.TP <= n, name, "TP")
        for key, ref in (("precision", r.TP / max(1, alerts)), ("recall", r.TP / max(1, n)),
                         ("event_F1", 2 * r.TP / max(1, alerts + n))):
            close(name, f"{scenario} {policy} {k} {key}", r[key], ref, 0.000051)
    path = folder / "budget_precision_recall.png"
    try:
        with Image.open(path) as image:
            require(image.format == "PNG", path.name, "формат")
            image.verify()
    except (OSError, SyntaxError) as exc:
        raise ValueError(f"{path.name}: повреждённый PNG") from exc


def check_regression(folder, data, metrics):
    name = "regression_comparison.csv"
    models = {data["sel_reg"], "median", "KM"}
    buckets = ["0-45m", "46-120m", "121-360m", "361-1440m", ">1440m"]
    cols = ["n", "mean_y", "mean_p", "MAE", "MedAE", "bias"]
    rows = table(folder / name, ["model", "bucket"], product(models, buckets),
                 cols + ["P90_AE", "share_episodes", "share_absolute_error"])
    prior = table(folder / "regression_error_buckets.csv", ["bucket"], buckets, cols)
    for model in models:
        block = rows.loc[model]
        n = block.n.sum()
        require(n == data["reg_n"] and n > 0, name, model + " n")
        ref = metrics[(metrics.split == "test") & (metrics.scenario == "post15")
                      & (metrics.model == model)].set_index("metric")
        for key in ("MAE", "bias"):
            require(n == ref.at[key + "_min", "n_evaluable"], name, model + " n_evaluable")
            close(name, model + key, np.average(block[key], weights=block.n), ref.at[key + "_min", "value"])
        total_error = (block.MAE * block.n).sum()
        for bucket, r in block.iterrows():
            tag = f"{model} {bucket}"
            close(name, tag + " share_episodes", r.share_episodes, r.n / n)
            close(name, tag + " share_absolute_error", r.share_absolute_error,
                  r.n * r.MAE / total_error if total_error else 0)
            close(name, tag + " bias", r.bias, r.mean_p - r.mean_y)
            require(abs(r.bias) <= r.MAE + 1e-7 and r.MedAE <= r.P90_AE, name, tag)
            for key in cols if model == data["sel_reg"] else ["n", "mean_y"]:
                close(name, tag + " " + key, r[key], prior.at[bucket, key], 0.00501)

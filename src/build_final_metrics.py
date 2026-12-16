"""Воспроизводимая генерация и валидация итогового отчёта reports/FINAL_METRICS.md.

Собирает метрики всех пяти частей проекта исключительно из фактических CSV и JSON
артефактов, проверяет уникальность ключей, согласованность объёмов выборок,
отсутствие NaN/inf, различие train/validation/test и односидовых/многосидовых оценок.

Запуск:
    python -m src.build_final_metrics
    python -m src.build_final_metrics --check
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd


def _fmt_int(v: int | float) -> str:
    return f"{int(round(v)):,}".replace(",", " ")


def _fmt_f(v: float, ndigits: int = 4) -> str:
    return f"{float(v):.{ndigits}f}".replace(".", ",")


def _fmt_pct(v: float, ndigits: int = 2) -> str:
    return f"{float(v) * 100.0:.{ndigits}f}%".replace(".", ",")


def _fmt_signed_pct(ratio_change: float, ndigits: int = 2) -> str:
    pct = ratio_change * 100.0
    sign = "+" if pct > 0 else ("−" if pct < 0 else "")
    return f"{sign}{abs(pct):.{ndigits}f}%".replace(".", ",")


def _fmt_signed_pp(diff: float, ndigits: int = 2) -> str:
    pp = diff * 100.0
    sign = "+" if pp > 0 else ("−" if pp < 0 else "")
    num = f"{abs(pp):.{ndigits}f}".replace(".", ",")
    return f"{sign}{num} п.п."


def _check_finite(val: Any, label: str) -> float:
    if val is None:
        raise ValueError(f"Отсутствует обязательное значение: {label}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Некорректное нефинитное значение ({val}) для {label}")
    return f


def _validate_unique_keys(df: pd.DataFrame, cols: list[str], source: str) -> None:
    if df.empty:
        raise ValueError(f"Пустая таблица метрик: {source}")
    dups = df.duplicated(subset=cols, keep=False)
    if dups.any():
        sample = df.loc[dups, cols].head(5).to_dict(orient="records")
        raise ValueError(f"Нарушена уникальность ключей {cols} в {source}: {sample}")


def _validate_n_bounds(df: pd.DataFrame, source: str) -> None:
    if "n_evaluable" in df.columns and "n_total" in df.columns:
        bad = df[df["n_evaluable"] > df["n_total"]]
        if not bad.empty:
            raise ValueError(
                f"Несогласованность n_evaluable > n_total в {source}: "
                f"{bad[['split', 'scenario', 'model', 'metric', 'n_evaluable', 'n_total']].head(3).to_dict(orient='records')}"
            )


def _lookup(
    df: pd.DataFrame,
    source: str,
    **filters: Any,
) -> pd.Series:
    mask = pd.Series(True, index=df.index)
    for k, v in filters.items():
        mask &= df[k] == v
    sub = df[mask]
    if len(sub) != 1:
        raise ValueError(f"Ожидалась ровно 1 строка для {filters} в {source}, найдено {len(sub)}")
    return sub.iloc[0]


REQUIRED = (
    "data/data_quality.json",
    "results_duration/duration_metrics.csv",
    "results_duration/duration_quantile_metrics.csv",
    "results_duration/cqr_diagnostics.json",
    "results_duration/duration_segments.csv",
    "results_duration/run_manifest.json",
    "results_next_tower/next_tower_metrics.csv",
    "results_next_tower/run_manifest.json",
    "results_next_tower/model_metadata.json",
    "reports/load/segment_analysis.csv",
    "reports/load/resource_usage.md",
    "reports/downtime/lead_distribution.csv",
    "reports/downtime/regression_comparison.csv",
    "reports/downtime/budget_precision_recall.png",
    "reports/load/metrics.csv",
    "reports/load/regime_analysis.csv",
    "reports/load/run_manifest.json",
    "reports/clustering/metrics.csv",
    "reports/clustering/cluster_profiles.csv",
    "reports/clustering/run_manifest.json",
    "reports/anomalies/metrics.csv",
    "reports/anomalies/run_manifest.json",
    "reports/downtime/metrics.csv",
    "reports/downtime/budget_analysis.csv",
    "reports/downtime/regression_error_buckets.csv",
    "reports/downtime/run_manifest.json",
)


def validate_and_collect(root: Path) -> dict[str, Any]:
    """Читает и валидирует все обязательные CSV и JSON артефакты проекта."""
    missing = [rel for rel in REQUIRED if not (root / rel).exists()]
    if missing:
        raise FileNotFoundError(f"Отсутствуют обязательные файлы для FINAL_METRICS: {missing}")

    data: dict[str, Any] = {}

    # 0. Data quality
    dq = json.loads((root / "data/data_quality.json").read_text(encoding="utf-8"))
    data["dq"] = dq

    # 1. Part 1 — Duration
    dm = pd.read_csv(root / "results_duration/duration_metrics.csv")
    _validate_unique_keys(dm, ["split", "model"], "results_duration/duration_metrics.csv")
    dqm = pd.read_csv(root / "results_duration/duration_quantile_metrics.csv")
    _validate_unique_keys(dqm, ["split", "model"], "results_duration/duration_quantile_metrics.csv")
    dseg = pd.read_csv(root / "results_duration/duration_segments.csv")
    dman = json.loads((root / "results_duration/run_manifest.json").read_text(encoding="utf-8"))

    d_twostage = _lookup(dm, "duration_metrics.csv", split="test", model="Two-stage Long/Short")
    d_twostage_excl = _lookup(dm, "duration_metrics.csv", split="test_excl_right_edge", model="Two-stage Long/Short")
    d_cb_mae = _lookup(dm, "duration_metrics.csv", split="test", model="CatBoost MAE")
    d_cb_log = _lookup(dm, "duration_metrics.csv", split="test", model="CatBoost log")
    d_uh28 = _lookup(dm, "duration_metrics.csv", split="test", model="user_hour 28d")
    d_glob = _lookup(dm, "duration_metrics.csv", split="test", model="Global median")
    cqr = json.loads((root / "results_duration/cqr_diagnostics.json").read_text(encoding="utf-8"))
    delta = _check_finite(cqr["conservative_cqr_delta_sec"], "p1.cqr_delta")
    if delta < 0:
        raise ValueError("Консервативная поправка CQR не может быть отрицательной")
    q_model = "CatBoost MultiQuantile + CQR (conservative)"
    d_q_cqr = _lookup(dqm, "duration_quantile_metrics.csv", split="test", model=q_model)
    d_q_global = _lookup(dqm, "duration_quantile_metrics.csv", split="test", model="Global quantiles")
    d_q_val = _lookup(dqm, "duration_quantile_metrics.csv", split="val_select", model=q_model)
    assert int(d_twostage["n"]) == int(d_uh28["n"]) == int(d_q_cqr["n"]), "Несогласованность n в части 1"

    data["p1"] = {
        "n_test": int(d_twostage["n"]),
        "n_excl_edge": int(d_twostage_excl["n"]),
        "twostage_mae": _check_finite(d_twostage["MAE"], "p1.twostage_mae"),
        "twostage_medae": _check_finite(d_twostage["MedianAE"], "p1.twostage_medae"),
        "twostage_rmse": _check_finite(d_twostage["RMSE"], "p1.twostage_rmse"),
        "twostage_excl_mae": _check_finite(d_twostage_excl["MAE"], "p1.twostage_excl_mae"),
        "cb_mae": _check_finite(d_cb_mae["MAE"], "p1.cb_mae"),
        "cb_rmse": _check_finite(d_cb_mae["RMSE"], "p1.cb_rmse"),
        "cb_log_mae": _check_finite(d_cb_log["MAE"], "p1.cb_log_mae"),
        "uh28_mae": _check_finite(d_uh28["MAE"], "p1.uh28_mae"),
        "uh28_medae": _check_finite(d_uh28["MedianAE"], "p1.uh28_medae"),
        "uh28_rmse": _check_finite(d_uh28["RMSE"], "p1.uh28_rmse"),
        "glob_mae": _check_finite(d_glob["MAE"], "p1.glob_mae"),
        "global_width": _check_finite(d_q_global["mean_width_sec"], "p1.global_width"),
        "global_coverage": _check_finite(d_q_global["coverage_P10_P90"], "p1.global_coverage"),
        "cqr_delta": delta,
        "coverage": _check_finite(d_q_cqr["coverage_P10_P90"], "p1.coverage"),
        "val_coverage": _check_finite(d_q_val["coverage_P10_P90"], "p1.val_coverage"),
        "mean_width": _check_finite(d_q_cqr["mean_width_sec"], "p1.mean_width"),
        "pinball_p50": _check_finite(d_q_cqr["pinball_P50"], "p1.pinball_p50"),
        "n_outputs": len(dman.get("outputs", {})),
        "segments": dseg,
    }

    # 2. Part 2 — Next Tower
    ntm = pd.read_csv(root / "results_next_tower/next_tower_metrics.csv")
    _validate_unique_keys(ntm, ["task", "split", "scenario", "model", "metric"], "next_tower_metrics.csv")
    _validate_n_bounds(ntm, "next_tower_metrics.csv")
    ntman = json.loads((root / "results_next_tower/run_manifest.json").read_text(encoding="utf-8"))
    ntmeta = json.loads((root / "results_next_tower/model_metadata.json").read_text(encoding="utf-8"))

    def _nt(split: str, sc: str, mod: str, met: str) -> float:
        r = _lookup(ntm, "next_tower_metrics.csv", split=split, scenario=sc, model=mod, metric=met)
        return _check_finite(r["value"], f"p2.{split}.{sc}.{mod}.{met}")

    def _nt_n(split: str, sc: str) -> int:
        r = _lookup(ntm, "next_tower_metrics.csv", split=split, scenario=sc, model="ranker", metric="hit@1")
        return int(r["n_evaluable"])

    n_all = _nt_n("test", "all")
    n_rep = _nt_n("test", "repeated")
    n_chg = _nt_n("test", "changed")
    n_cold = _nt_n("test", "cold")
    n_excl = _nt_n("test", "excl_gap_edge")
    if n_rep + n_chg != n_all:
        raise ValueError(f"Несогласованность Part 2: repeated ({n_rep}) + changed ({n_chg}) != all ({n_all})")

    data["p2"] = {
        "n_all": n_all,
        "n_repeated": n_rep,
        "n_changed": n_chg,
        "n_cold": n_cold,
        "n_excl": n_excl,
        "n_features": int(ntmeta["n_features"]),
        "train_groups": int(ntman["train_groups"]),
        "train_include_target": str(ntman["train_include_target"]),
        "total_seconds": float(ntman["total_seconds"]),
        "save_load_verified": bool(ntmeta["save_load_verified"]),
        "all_ranker": {k: _nt("test", "all", "ranker", k) for k in ("hit@1", "hit@3", "hit@5", "mrr@5")},
        "all_markov": {k: _nt("test", "all", "markov", k) for k in ("hit@1", "hit@3", "hit@5", "mrr@5")},
        "all_user_top": {k: _nt("test", "all", "user_top", k) for k in ("hit@1", "hit@3", "hit@5", "mrr@5")},
        "all_cur": {k: _nt("test", "all", "current_tower", k) for k in ("hit@1", "hit@3", "hit@5", "mrr@5")},
        "all_cand_recall": _nt("test", "all", "candidate_generator", "candidate_recall"),
        "chg_ranker": {k: _nt("test", "changed", "ranker", k) for k in ("hit@1", "hit@3", "hit@5", "mrr@5")},
        "chg_user_top": {k: _nt("test", "changed", "user_top", k) for k in ("hit@1", "hit@3", "hit@5", "mrr@5")},
        "chg_markov": {k: _nt("test", "changed", "markov", k) for k in ("hit@1", "hit@3", "hit@5", "mrr@5")},
        "chg_cand_recall": _nt("test", "changed", "candidate_generator", "candidate_recall"),
        "rep_ranker": {k: _nt("test", "repeated", "ranker", k) for k in ("hit@1", "hit@3", "hit@5", "mrr@5")},
        "cold_ranker": {k: _nt("test", "cold", "ranker", k) for k in ("hit@1", "hit@3", "hit@5", "mrr@5")},
        "excl_ranker": {k: _nt("test", "excl_gap_edge", "ranker", k) for k in ("hit@1", "hit@3", "hit@5", "mrr@5")},
    }

    # 3. Part 3 — Load
    lm = pd.read_csv(root / "reports/load/metrics.csv")
    _validate_unique_keys(lm, ["task", "split", "scenario", "model", "metric"], "reports/load/metrics.csv")
    _validate_n_bounds(lm, "reports/load/metrics.csv")
    lman = json.loads((root / "reports/load/run_manifest.json").read_text(encoding="utf-8"))
    lreg = pd.read_csv(root / "reports/load/regime_analysis.csv")

    def _ld(split: str, sc: str, mod: str, met: str) -> float:
        r = _lookup(lm, "reports/load/metrics.csv", split=split, scenario=sc, model=mod, metric=met)
        return _check_finite(r["value"], f"p3.{split}.{sc}.{mod}.{met}")

    sel_15 = lman["selected"]["15m"]
    sel_60 = lman["selected"]["60m"]
    data["p3"] = {
        "sel_15": sel_15,
        "sel_60": sel_60,
        "n_15": int(_lookup(lm, "reports/load/metrics.csv", split="test", scenario="all", model=f"15m_{sel_15}", metric="MAE")["n_evaluable"]),
        "n_60": int(_lookup(lm, "reports/load/metrics.csv", split="test", scenario="all", model=f"60m_{sel_60}", metric="MAE")["n_evaluable"]),
        "m15_cb": {k: _ld("test", "all", f"15m_{sel_15}", k) for k in ("MAE", "RMSE", "WAPE", "macro_MAE")},
        "m15_last": {k: _ld("test", "all", "15m_last", k) for k in ("MAE", "RMSE", "WAPE")},
        "m15_peak_cb": _ld("test", "peak", f"15m_{sel_15}", "MAE"),
        "m15_peak_last": _ld("test", "peak", "15m_last", "MAE"),
        "m15_high_cb": _ld("test", "high", f"15m_{sel_15}", "MAE"),
        "m15_high_last": _ld("test", "high", "15m_last", "MAE"),
        "m60_cb": {k: _ld("test", "all", f"60m_{sel_60}", k) for k in ("MAE", "RMSE", "WAPE", "macro_MAE")},
        "m60_last": {k: _ld("test", "all", "60m_last", k) for k in ("MAE", "RMSE", "WAPE")},
        "m60_peak_cb": _ld("test", "peak", f"60m_{sel_60}", "MAE"),
        "m60_peak_last": _ld("test", "peak", "60m_last", "MAE"),
        "m60_high_cb": _ld("test", "high", f"60m_{sel_60}", "MAE"),
        "m60_high_last": _ld("test", "high", "60m_last", "MAE"),
        "regimes": lreg,
    }

    # 4a. Part 4a — Clustering
    cm = pd.read_csv(root / "reports/clustering/metrics.csv")
    _validate_unique_keys(cm, ["task", "split", "scenario", "model", "metric"], "reports/clustering/metrics.csv")
    _validate_n_bounds(cm, "reports/clustering/metrics.csv")
    cman = json.loads((root / "reports/clustering/run_manifest.json").read_text(encoding="utf-8"))
    cprof = pd.read_csv(root / "reports/clustering/cluster_profiles.csv")
    if cman.get("tower_count_policy") != "distinct_non_null_tower_id":
        raise ValueError("Устаревший расчёт clustering (tower_count_policy). Перезапустите python -m src.clustering")
    uf = cman["user_funnel"]
    if (uf["below_min_sessions"] + uf["below_min_towers_after_sessions"]
            != uf["excluded_insufficient_history"]
            or cprof.loc[cprof.cluster_id >= 0, "n_users"].sum() != uf["clustered_users"]
            or not cm.loc[cm.split == "validation", "n_evaluable"].eq(uf["clustered_users"]).all()):
        raise ValueError("Не согласованы профили, метрики и причины исключения пользователей clustering")
    if (
        uf["clustered_users"]
        + uf["excluded_insufficient_history"]
        + uf["excluded_no_sessions_in_window"]
        != uf["active_before_as_of"]
    ):
        raise ValueError(f"Несогласованность воронки пользователей кластеризации: {uf}")

    data["p4a"] = {
        "k": int(cman["best_k"]),
        "funnel": uf,
        "train_rows": int(cman["train_profiles_rows"]),
        "val_sil": _check_finite(_lookup(cm, "clustering/metrics.csv", split="validation", scenario="as_of_oct01", model="kmeans", metric="silhouette")["value"], "p4a.val_sil"),
        "val_db": _check_finite(_lookup(cm, "clustering/metrics.csv", split="validation", scenario="as_of_oct01", model="kmeans", metric="davies_bouldin")["value"], "p4a.val_db"),
        "val_ch": _check_finite(_lookup(cm, "clustering/metrics.csv", split="validation", scenario="as_of_oct01", model="kmeans", metric="calinski_harabasz")["value"], "p4a.val_ch"),
        "tr_sil": _check_finite(_lookup(cm, "clustering/metrics.csv", split="train", scenario="all", model="kmeans", metric="silhouette")["value"], "p4a.tr_sil"),
        "tr_db": _check_finite(_lookup(cm, "clustering/metrics.csv", split="train", scenario="all", model="kmeans", metric="davies_bouldin")["value"], "p4a.tr_db"),
        "tr_ch": _check_finite(_lookup(cm, "clustering/metrics.csv", split="train", scenario="all", model="kmeans", metric="calinski_harabasz")["value"], "p4a.tr_ch"),
        "seed_ari": cman["diagnostics"]["seed_stability_ari"],
        "wf_ari": cman["diagnostics"]["walk_forward_ari"],
        "cluster_sizes": cman["cluster_sizes"],
        "profiles": cprof,
    }

    # 4b. Part 4b — Anomalies
    am = pd.read_csv(root / "reports/anomalies/metrics.csv")
    _validate_unique_keys(am, ["task", "split", "scenario", "model", "metric"], "reports/anomalies/metrics.csv")
    _validate_n_bounds(am, "reports/anomalies/metrics.csv")
    aman = json.loads((root / "reports/anomalies/run_manifest.json").read_text(encoding="utf-8"))
    if aman.get("benchmark_version") != "v3_clean_prefix":
        raise ValueError("Устаревший бенчмарк аномалий. Пересчитайте results_anomalies или используйте --published-only.")
    for split in ("validation", "test"):
        n = aman["n_transitions_by_split"][split]
        for seed in aman["synthetic_seeds"]:
            run = aman.get("synthetic_realized", {}).get(split, {}).get(str(seed), {})
            counts = run.get("counts", {})
            if (set(counts) != {"fast_jump", "unusual_gap", "rare_route", "unusual_hour", "multivariate_combo"}
                    or min(counts.values()) <= 0 or sum(counts.values()) > round(n * aman["synthetic_rate"])
                    or not math.isclose(run.get("rate", -1), sum(counts.values()) / n)):
                raise ValueError(f"Неполная синтетика anomalies: {split}, seed={seed}")
        for model in ("rule", "isolation_forest"):
            for name, size in aman["synthetic_realized"][split]["42"]["counts"].items():
                row = _lookup(am, "anomalies/metrics.csv", split=split, scenario="synthetic_seed42",
                              model=model, metric=f"recall_{name}")
                if int(row["n_evaluable"]) != size or int(row["n_total"]) != n:
                    raise ValueError(f"Число примеров anomalies не совпадает: {split}, {model}, {name}")
            for budget, values in aman["budget_comparison_equal_k"][split][model].items():
                scenario = f"synthetic_equal_k_{budget[:-1]}pct_{len(aman['synthetic_seeds'])}seeds"
                row = _lookup(am, "anomalies/metrics.csv", split=split, scenario=scenario,
                              model=model, metric="F1@k")
                if not math.isclose(float(row["value"]), values["F1_at_k"], abs_tol=1e-6):
                    raise ValueError(f"Несогласованный F1@K anomalies: {split}, {model}, {budget}")
    if aman.get("primary_detector") != aman.get("primary_detector_by_val_ap"):
        raise ValueError(
            f"Несогласованность primary_detector ({aman.get('primary_detector')}) "
            f"и primary_detector_by_val_ap ({aman.get('primary_detector_by_val_ap')})"
        )
    data["p4b"] = {
        "manifest": aman,
        "metrics": am,
        "n_test": int(_lookup(am, "anomalies/metrics.csv", split="test", scenario="observed", model="isolation_forest", metric="n_alerts")["n_evaluable"]),
    }

    # 5. Part 5 — Downtime
    dtm = pd.read_csv(root / "reports/downtime/metrics.csv")
    _validate_unique_keys(dtm, ["task", "split", "scenario", "model", "metric"], "reports/downtime/metrics.csv")
    _validate_n_bounds(dtm, "reports/downtime/metrics.csv")
    dtman = json.loads((root / "reports/downtime/run_manifest.json").read_text(encoding="utf-8"))
    dt_bud = pd.read_csv(root / "reports/downtime/budget_analysis.csv")
    dt_bkt = pd.read_csv(root / "reports/downtime/regression_error_buckets.csv")

    def _dt(split: str, sc: str, mod: str, met: str) -> float:
        r = _lookup(dtm, "downtime/metrics.csv", split=split, scenario=sc, model=mod, metric=met)
        return _check_finite(r["value"], f"p5.{split}.{sc}.{mod}.{met}")

    sel_early = dtman["selection"]["early"]["classifier"]
    sel_post15 = dtman["selection"]["post15"]["classifier"]
    sel_reg = dtman["selection"]["post15"]["regressor"]
    te = dtman["evaluation"]["test_early"]
    tp15 = dtman["evaluation"]["test_post15"]
    if "advance_recall" not in te:
        raise ValueError("В reports/downtime/run_manifest.json отсутствует метрика advance_recall")

    data["p5"] = {
        "sel_early": sel_early,
        "sel_post15": sel_post15,
        "sel_reg": sel_reg,
        "early_thr": dtman["selection"]["early"]["rules"][sel_early][0],
        "post15_thr": dtman["selection"]["post15"]["rules"][sel_post15][0],
        "te": te,
        "tp15": tp15,
        "early_cb": {k: _dt("test", "early", sel_early, k) for k in ("AP", "PR_AUC", "Brier", "event_precision", "event_recall", "event_F1", "false_per_tower_day", "advance_recall", "share_before_start", "median_lead_min")},
        "early_base": {k: _dt("test", "early", "seasonal", k) for k in ("AP", "Brier", "event_precision", "event_recall", "event_F1", "false_per_tower_day", "advance_recall")},
        "post15_cb": {k: _dt("test", "post15", sel_post15, k) for k in ("AP", "PR_AUC", "Brier", "event_precision", "event_recall", "event_F1", "false_per_tower_day")},
        "post15_base": {k: _dt("test", "post15", "seasonal", k) for k in ("AP", "Brier", "event_precision", "event_recall", "event_F1", "false_per_tower_day")},
        "reg_cb": {k: _dt("test", "post15", sel_reg, k) for k in ("MAE_min", "MedAE_min", "bias_min", "P90_AE_min")},
        "reg_km": {k: _dt("test", "post15", "KM", k) for k in ("MAE_min", "MedAE_min", "P90_AE_min")},
        "reg_med": {k: _dt("test", "post15", "median", k) for k in ("MAE_min", "MedAE_min", "P90_AE_min")},
        "reg_n": int(_lookup(dtm, "downtime/metrics.csv", split="test", scenario="post15", model=sel_reg, metric="MAE_min")["n_evaluable"]),
        "budget": dt_bud,
        "buckets": dt_bkt,
    }
    from src.validate_diagnostics import check_load, check_events, check_regression

    check_load(root / "reports/load", lman, lm, lreg)
    check_events(root / "reports/downtime", data["p5"])
    check_regression(root / "reports/downtime", data["p5"], dtm)
    return data


def render_markdown(d: dict[str, Any]) -> str:
    dq = d["dq"]
    p1, p2, p3, p4a, p4b, p5 = d["p1"], d["p2"], d["p3"], d["p4a"], d["p4b"], d["p5"]
    aman = p4b["manifest"]

    delta = p1["cqr_delta"]
    cqr_note = (
        "Поправка CQR не изменила границы (delta = 0,0 с)"
        if delta == 0
        else f"Поправка CQR расширила интервал (delta = {_fmt_f(delta, 4).rstrip('0').rstrip(',')} с)"
    )

    # Relative deltas
    p1_imp_uh = (p1["twostage_mae"] - p1["uh28_mae"]) / p1["uh28_mae"]
    p1_imp_gl = (p1["twostage_mae"] - p1["glob_mae"]) / p1["glob_mae"]

    p2_h5_diff = p2["all_ranker"]["hit@5"] - p2["all_markov"]["hit@5"]
    p2_mrr_diff = p2["all_ranker"]["mrr@5"] - p2["all_markov"]["mrr@5"]
    p2_chg_h5_ut = p2["chg_ranker"]["hit@5"] - p2["chg_user_top"]["hit@5"]
    p2_chg_h1_ut = p2["chg_ranker"]["hit@1"] - p2["chg_user_top"]["hit@1"]
    p2_chg_mrr_ut = p2["chg_ranker"]["mrr@5"] - p2["chg_user_top"]["mrr@5"]

    p3_15_all = (p3["m15_cb"]["MAE"] - p3["m15_last"]["MAE"]) / p3["m15_last"]["MAE"]
    p3_15_peak = (p3["m15_peak_cb"] - p3["m15_peak_last"]) / p3["m15_peak_last"]
    p3_15_high = (p3["m15_high_cb"] - p3["m15_high_last"]) / p3["m15_high_last"]
    p3_60_all = (p3["m60_cb"]["MAE"] - p3["m60_last"]["MAE"]) / p3["m60_last"]["MAE"]
    p3_60_peak = (p3["m60_peak_cb"] - p3["m60_peak_last"]) / p3["m60_peak_last"]
    p3_60_high = (p3["m60_high_cb"] - p3["m60_high_last"]) / p3["m60_high_last"]

    a_stab_t = aman["stability_mean_std"]["test"]
    a_oct_1 = aman["budget_comparison_fixed_oct_threshold"]["test"]
    a_eqk_1 = aman["budget_comparison_equal_k"]["test"]
    a_seeds = aman["synthetic_seeds"]

    p5_e_ap = p5["early_cb"]["AP"] - p5["early_base"]["AP"]
    p5_e_fp = (p5["early_cb"]["false_per_tower_day"] - p5["early_base"]["false_per_tower_day"]) / p5["early_base"]["false_per_tower_day"]
    p5_p_ap = p5["post15_cb"]["AP"] - p5["post15_base"]["AP"]
    p5_p_fp = (p5["post15_cb"]["false_per_tower_day"] - p5["post15_base"]["false_per_tower_day"]) / p5["post15_base"]["false_per_tower_day"]
    p5_r_mae = (p5["reg_cb"]["MAE_min"] - p5["reg_km"]["MAE_min"]) / p5["reg_km"]["MAE_min"]

    # Budget 50/day rows
    b50_e = p5["budget"].query("scenario == 'early' and policy == 'online_causal' and budget_per_day == 50").iloc[0]
    b50_p = p5["budget"].query("scenario == 'post15' and policy == 'online_causal' and budget_per_day == 50").iloc[0]

    lines = [
        "# Итоговые метрики проекта (части 1–5)",
        "",
        "Отчёт формируется автоматически командой `python -m src.build_final_metrics` из фактических CSV и JSON артефактов репозитория. Ручная правка чисел не допускается.",
        "",
        f"Общие параметры выборки: **{_fmt_int(dq['rows_after'])}** очищенных сессий (из {_fmt_int(dq['rows_before'])} исходных), **{_fmt_int(dq['n_users'])}** пользователей, **{_fmt_int(dq['n_towers'])}** базовых станций; тестовый период — **ноябрь 2014** (для кластеризации — отложенный срез `as_of_ts = 2014-10-01`).",
        "",
        "---",
        "",
        "## 1. Сводная таблица результатов (test / holdout)",
        "",
        "| Часть | Задача / сценарий | Baseline | Итоговый метод | Ключевые метрики (test) | Изменение vs baseline | Объём оценки | Ограничения |",
        "|---|---|---|---|---|---|---|---|",
        (
            f"| **1** | Длительность сессии (точечный прогноз, `all`) | `user_hour 28d`: MAE {_fmt_f(p1['uh28_mae'], 2)} с (`Global median`: {_fmt_f(p1['glob_mae'], 2)} с) "
            f"| `Two-stage Long/Short` (CatBoost) "
            f"| MAE **{_fmt_f(p1['twostage_mae'], 2)} с**, MedAE **{_fmt_f(p1['twostage_medae'], 2)} с**, RMSE {_fmt_f(p1['twostage_rmse'], 2)} с (`excl. edge`: {_fmt_f(p1['twostage_excl_mae'], 2)} с) "
            f"| **{_fmt_signed_pct(p1_imp_uh)}** MAE ({_fmt_signed_pct(p1_imp_gl)} vs Global) "
            f"| {_fmt_int(p1['n_test'])} сессий ({_fmt_int(p1['n_excl_edge'])} без правого края) "
            f"| По RMSE уступает `CatBoost MAE` ({_fmt_f(p1['cb_rmse'], 2)} с) из-за тяжёлого хвоста |"
        ),
        (
            f"| **1** | Интервальный прогноз длительности (`P10–P90`) | Номинал 80,00% (`Global quantiles`: {_fmt_pct(p1['global_coverage'])}, ширина {_fmt_int(p1['global_width'])} с) "
            f"| `CatBoost MultiQuantile + CQR` "
            f"| Покрытие **{_fmt_pct(p1['coverage'])}**, ширина {_fmt_int(p1['mean_width'])} с, pinball P50 = {_fmt_f(p1['pinball_p50'], 2)} с "
            f"| Ширина {_fmt_signed_pct(p1['mean_width'] / p1['global_width'] - 1, 1)} vs Global (val_select: {_fmt_pct(p1['val_coverage'])}) "
            f"| {_fmt_int(p1['n_test'])} сессий "
            f"| {cqr_note}. Точечный прогноз строит отдельная модель. |"
        ),
        (
            f"| **2** | Следующая базовая станция (`all`) | `markov`: Hit@1 {_fmt_f(p2['all_markov']['hit@1'])}, Hit@5 {_fmt_f(p2['all_markov']['hit@5'])}, MRR@5 {_fmt_f(p2['all_markov']['mrr@5'])} "
            f"| `CatBoostRanker` (21 признак, `drop`) "
            f"| Hit@1 **{_fmt_f(p2['all_ranker']['hit@1'])}**, Hit@3 **{_fmt_f(p2['all_ranker']['hit@3'])}**, Hit@5 **{_fmt_f(p2['all_ranker']['hit@5'])}**, MRR@5 **{_fmt_f(p2['all_ranker']['mrr@5'])}** (cand_recall {_fmt_f(p2['all_cand_recall'])}) "
            f"| **{_fmt_signed_pp(p2_h5_diff)}** Hit@5, **+{_fmt_f(p2_mrr_diff)}** MRR@5 vs `markov` "
            f"| {_fmt_int(p2['n_all'])} запросов ({_fmt_int(p2['n_excl'])} без gap/edge) "
            f"| {_fmt_pct(p2['n_repeated'] / p2['n_all'], 1)} — повтор текущей станции (`repeated`); отбор непересекающихся пар ретроспективный |"
        ),
        (
            f"| **2** | Следующая базовая станция при смене вышки (`changed`) | `user_top`: Hit@1 **{_fmt_f(p2['chg_user_top']['hit@1'])}**, Hit@5 {_fmt_f(p2['chg_user_top']['hit@5'])}, MRR@5 **{_fmt_f(p2['chg_user_top']['mrr@5'])}** "
            f"| `CatBoostRanker` "
            f"| Hit@1 {_fmt_f(p2['chg_ranker']['hit@1'])}, Hit@3 **{_fmt_f(p2['chg_ranker']['hit@3'])}**, Hit@5 **{_fmt_f(p2['chg_ranker']['hit@5'])}**, MRR@5 {_fmt_f(p2['chg_ranker']['mrr@5'])} (cand_recall {_fmt_f(p2['chg_cand_recall'])}) "
            f"| **{_fmt_signed_pp(p2_chg_h5_ut)}** Hit@5, но **{_fmt_signed_pp(p2_chg_h1_ut)}** Hit@1 и −{_fmt_f(abs(p2_chg_mrr_ut))} MRR@5 vs `user_top` "
            f"| {_fmt_int(p2['n_changed'])} запросов ({_fmt_pct(p2['n_changed'] / p2['n_all'], 1)}) "
            f"| Важность `is_current` не показывает, как часто модель ставит текущую станцию на первое место. |"
        ),
        (
            f"| **3** | Нагрузка базовой станции, горизонт 15 мин (`all`) | `last`: MAE {_fmt_f(p3['m15_last']['MAE'], 5)}, WAPE {_fmt_pct(p3['m15_last']['WAPE'])} "
            f"| `CatBoost MAE ({p3['sel_15']})` "
            f"| MAE **{_fmt_f(p3['m15_cb']['MAE'], 5)}**, RMSE {_fmt_f(p3['m15_cb']['RMSE'], 5)}, WAPE **{_fmt_pct(p3['m15_cb']['WAPE'])}** "
            f"| **{_fmt_signed_pct(p3_15_all)}** MAE; часы пик (`peak`): **{_fmt_signed_pct(p3_15_peak)}**; `high (>P95)`: **{_fmt_signed_pct(p3_15_high)}** "
            f"| {_fmt_int(p3['n_15'])} пар «станция × 15 мин» "
            f"| На экстремальных всплесках `> P95` уступает `last` (сглаживание пиков) |"
        ),
        (
            f"| **3** | Нагрузка базовой станции, горизонт 60 мин (`all`) | `last`: MAE {_fmt_f(p3['m60_last']['MAE'], 5)}, WAPE {_fmt_pct(p3['m60_last']['WAPE'])} "
            f"| `CatBoost MAE ({p3['sel_60']})` "
            f"| MAE **{_fmt_f(p3['m60_cb']['MAE'], 5)}**, RMSE {_fmt_f(p3['m60_cb']['RMSE'], 5)}, WAPE **{_fmt_pct(p3['m60_cb']['WAPE'])}** "
            f"| **{_fmt_signed_pct(p3_60_all)}** MAE; часы пик (`peak`): **{_fmt_signed_pct(p3_60_peak)}**; `high (>P95)`: **{_fmt_signed_pct(p3_60_high)}** "
            f"| {_fmt_int(p3['n_60'])} пар «станция × окно» "
            f"| На экстремальных всплесках `> P95` уступает `last` (+{_fmt_f(p3_60_high * 100, 2)}% MAE) |"
        ),
        (
            f"| **4a** | Кластеризация пользователей (`as_of = 2014-10-01`) | Перебор `K = 2..8` на train ({_fmt_int(p4a['train_rows'])} профилей) "
            f"| `KMeans (K={p4a['k']}, n_init=50)` "
            f"| Holdout: Silhouette **{_fmt_f(p4a['val_sil'])}**, DB **{_fmt_f(p4a['val_db'])}**, CH **{_fmt_f(p4a['val_ch'], 2)}** (seed ARI {_fmt_f(p4a['seed_ari']['mean'])}) "
            f"| Walk-forward ARI: {', '.join(_fmt_f(row['ari']) for row in p4a['wf_ari'])} "
            f"| {_fmt_int(p4a['funnel']['clustered_users'])} кластеризовано из {_fmt_int(p4a['funnel']['active_before_as_of'])} известных ({_fmt_pct(p4a['funnel']['clustered_users'] / p4a['funnel']['active_before_as_of'])}) "
            f"| {_fmt_int(p4a['funnel']['below_min_sessions'])} с <4 сессиями, {_fmt_int(p4a['funnel']['below_min_towers_after_sessions'])} с ≥4 сессиями без известной БС, {_fmt_int(p4a['funnel']['excluded_no_sessions_in_window'])} неактивны в 28-дн. окне |"
        ),
        (
            f"| **4b** | Аномалии перемещений (бенчмарк v3, {len(a_seeds)} seed) | `ECDF Rule` (по train ECDF): AP **{_fmt_f(a_stab_t['rule']['AP']['mean'])} ± {_fmt_f(a_stab_t['rule']['AP']['std'])}** "
            f"| `primary = {aman['primary_detector']}` (выбор по val AP); `IF` (`max_samples={aman['max_samples']}`): AP {_fmt_f(a_stab_t['isolation_forest']['AP']['mean'])} ± {_fmt_f(a_stab_t['isolation_forest']['AP']['std'])} "
            f"| Equal-K 1% (`K={a_eqk_1['rule']['1.0%']['k']}`): Rule F1@K **{_fmt_f(a_eqk_1['rule']['1.0%']['F1_at_k'])}** vs IF F1@K {_fmt_f(a_eqk_1['isolation_forest']['1.0%']['F1_at_k'])} "
            f"| Сравнение при одинаковом числе предупреждений и при фиксированных порогах октября приведено в разделе 3 отчёта "
            f"| {_fmt_int(p4b['n_test'])} переходов ноября (исключено {_fmt_int(aman['n_transitions_dropped_crossing_gap'])} пар через сбой 11–12 окт) "
            f"| Нет истинной разметки инцидентов; оценка по 5-классовой синтетике |"
        ),
        (
            f"| **5** | Раннее предупреждение о простое (`early`, `≥60 мин`) | `seasonal`: AP {_fmt_f(p5['early_base']['AP'])}, event F1 {_fmt_f(p5['early_base']['event_F1'])}, FP/d {_fmt_f(p5['early_base']['false_per_tower_day'], 3)} "
            f"| `CatBoost ({p5['sel_early']})`, thr={_fmt_f(p5['early_thr'], 2)} "
            f"| AP **{_fmt_f(p5['early_cb']['AP'])}**, event F1 **{_fmt_f(p5['early_cb']['event_F1'])}** (`P={_fmt_pct(p5['early_cb']['event_precision'], 1)}`, `R={_fmt_pct(p5['early_cb']['event_recall'], 1)}`), `advance_recall` **{_fmt_pct(p5['early_cb']['advance_recall'])}**, FP/d {_fmt_f(p5['early_cb']['false_per_tower_day'], 3)} "
            f"| **+{_fmt_f(p5_e_ap)}** AP, **{_fmt_signed_pct(p5_e_fp, 1)}** FP/tower-day; при номинальном бюджете 50/сут: `P={_fmt_pct(b50_e['precision'], 1)}`, `R={_fmt_pct(b50_e['recall'], 2)}` "
            f"| {_fmt_int(p5['te']['rows'] - p5['te']['unknown'])} решений ({_fmt_int(p5['te']['eligible_events'])} эпизодов) "
            f"| Медиана опережения {_fmt_f(p5['early_cb']['median_lead_min'], 0)} мин; строго до начала {_fmt_pct(p5['early_cb']['share_before_start'])} от TP; тишина ≠ авария |"
        ),
        (
            f"| **5** | Подтверждение простоя после 15 мин (`post15`, `≥60 мин`) | `seasonal`: AP {_fmt_f(p5['post15_base']['AP'])}, event F1 {_fmt_f(p5['post15_base']['event_F1'])}, FP/d {_fmt_f(p5['post15_base']['false_per_tower_day'], 3)} "
            f"| `CatBoost ({p5['sel_post15']})`, thr={_fmt_f(p5['post15_thr'], 2)} "
            f"| AP **{_fmt_f(p5['post15_cb']['AP'])}**, event F1 **{_fmt_f(p5['post15_cb']['event_F1'])}** (`P={_fmt_pct(p5['post15_cb']['event_precision'], 1)}`, `R={_fmt_pct(p5['post15_cb']['event_recall'], 1)}`), FP/d {_fmt_f(p5['post15_cb']['false_per_tower_day'], 3)} "
            f"| **+{_fmt_f(p5_p_ap)}** AP, **{_fmt_signed_pct(p5_p_fp, 1)}** FP/tower-day; при номинальном бюджете 50/сут: `P={_fmt_pct(b50_p['precision'], 1)}`, `R={_fmt_pct(b50_p['recall'], 2)}` "
            f"| {_fmt_int(p5['tp15']['rows'] - p5['tp15']['unknown'])} эпизодов ({_fmt_int(p5['tp15']['eligible_events'])} длинных) "
            f"| На малоактивных станциях длительная тишина — нормальный профиль спроса |"
        ),
        (
            f"| **5** | Прогноз остаточной длительности простоя (`post15`) | `KM`: MAE {_fmt_f(p5['reg_km']['MAE_min'], 2)} мин, MedAE **{_fmt_f(p5['reg_km']['MedAE_min'], 2)} мин**, P90 AE {_fmt_f(p5['reg_km']['P90_AE_min'], 2)} мин "
            f"| `{p5['sel_reg']}` (CatBoost MAE) "
            f"| MAE **{_fmt_f(p5['reg_cb']['MAE_min'], 2)} мин**, MedAE {_fmt_f(p5['reg_cb']['MedAE_min'], 2)} мин, P90 AE **{_fmt_f(p5['reg_cb']['P90_AE_min'], 2)} мин**, bias {_fmt_f(p5['reg_cb']['bias_min'], 2)} мин "
            f"| **{_fmt_signed_pct(p5_r_mae)}** MAE vs KM (уступает по MedAE) "
            f"| {_fmt_int(p5['reg_n'])} полных эпизодов ({_fmt_int(p5['tp15']['excluded_regression'])} неполных исключены) "
            f"| На хвосте `>24 ч` сильное занижение прогноза (bias {_fmt_f(p5['buckets'].loc[p5['buckets']['bucket'] == '>1440m', 'bias'].item(), 0)} мин) |"
        ),
        "",
        "---",
        "",
        "## 2. Детализация части 2 (следующая базовая станция, ноябрь)",
        "",
        f"Параметры актуального запуска: `{p2['n_features']}` признаков, `train_include_target = {p2['train_include_target']}`, `train_groups = {_fmt_int(p2['train_groups'])}`, сохранение/загрузка `catboost_ranker.cbm` подтверждены (`save_load_verified = {p2['save_load_verified']}`). Отбор непересекающихся пар (`filter_touches_gap = true`, `filter_right_edge = true`) ретроспективен и даёт **{_fmt_int(p2['n_all'])}** оценимых запросов (прямое сопоставление с ранней выборкой из 904 493 запросов без фильтрации пересечений некорректно).",
        "",
        "| Срез | n | Модель | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Candidate Recall |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
        f"| `all` | {_fmt_int(p2['n_all'])} | `current_tower` | {_fmt_f(p2['all_cur']['hit@1'], 6)} | {_fmt_f(p2['all_cur']['hit@3'], 6)} | {_fmt_f(p2['all_cur']['hit@5'], 6)} | {_fmt_f(p2['all_cur']['mrr@5'], 6)} | {_fmt_f(p2['all_cand_recall'], 6)} |",
        f"| `all` | {_fmt_int(p2['n_all'])} | `user_top` | {_fmt_f(p2['all_user_top']['hit@1'], 6)} | {_fmt_f(p2['all_user_top']['hit@3'], 6)} | {_fmt_f(p2['all_user_top']['hit@5'], 6)} | {_fmt_f(p2['all_user_top']['mrr@5'], 6)} | {_fmt_f(p2['all_cand_recall'], 6)} |",
        f"| `all` | {_fmt_int(p2['n_all'])} | `markov` | {_fmt_f(p2['all_markov']['hit@1'], 6)} | {_fmt_f(p2['all_markov']['hit@3'], 6)} | {_fmt_f(p2['all_markov']['hit@5'], 6)} | {_fmt_f(p2['all_markov']['mrr@5'], 6)} | {_fmt_f(p2['all_cand_recall'], 6)} |",
        f"| `all` | {_fmt_int(p2['n_all'])} | `CatBoostRanker` | **{_fmt_f(p2['all_ranker']['hit@1'], 6)}** | **{_fmt_f(p2['all_ranker']['hit@3'], 6)}** | **{_fmt_f(p2['all_ranker']['hit@5'], 6)}** | **{_fmt_f(p2['all_ranker']['mrr@5'], 6)}** | {_fmt_f(p2['all_cand_recall'], 6)} |",
        f"| `changed` | {_fmt_int(p2['n_changed'])} | `user_top` | **{_fmt_f(p2['chg_user_top']['hit@1'], 6)}** | {_fmt_f(p2['chg_user_top']['hit@3'], 6)} | {_fmt_f(p2['chg_user_top']['hit@5'], 6)} | **{_fmt_f(p2['chg_user_top']['mrr@5'], 6)}** | {_fmt_f(p2['chg_cand_recall'], 6)} |",
        f"| `changed` | {_fmt_int(p2['n_changed'])} | `markov` | {_fmt_f(p2['chg_markov']['hit@1'], 6)} | {_fmt_f(p2['chg_markov']['hit@3'], 6)} | {_fmt_f(p2['chg_markov']['hit@5'], 6)} | {_fmt_f(p2['chg_markov']['mrr@5'], 6)} | {_fmt_f(p2['chg_cand_recall'], 6)} |",
        f"| `changed` | {_fmt_int(p2['n_changed'])} | `CatBoostRanker` | {_fmt_f(p2['chg_ranker']['hit@1'], 6)} | **{_fmt_f(p2['chg_ranker']['hit@3'], 6)}** | **{_fmt_f(p2['chg_ranker']['hit@5'], 6)}** | {_fmt_f(p2['chg_ranker']['mrr@5'], 6)} | {_fmt_f(p2['chg_cand_recall'], 6)} |",
        f"| `repeated` | {_fmt_int(p2['n_repeated'])} | `CatBoostRanker` | {_fmt_f(p2['rep_ranker']['hit@1'], 6)} | {_fmt_f(p2['rep_ranker']['hit@3'], 6)} | {_fmt_f(p2['rep_ranker']['hit@5'], 6)} | {_fmt_f(p2['rep_ranker']['mrr@5'], 6)} | 1,000000 |",
        f"| `cold` | {_fmt_int(p2['n_cold'])} | `CatBoostRanker` | {_fmt_f(p2['cold_ranker']['hit@1'], 6)} | {_fmt_f(p2['cold_ranker']['hit@3'], 6)} | {_fmt_f(p2['cold_ranker']['hit@5'], 6)} | {_fmt_f(p2['cold_ranker']['mrr@5'], 6)} | — |",
        f"| `excl_gap_edge` | {_fmt_int(p2['n_excl'])} | `CatBoostRanker` | {_fmt_f(p2['excl_ranker']['hit@1'], 6)} | {_fmt_f(p2['excl_ranker']['hit@3'], 6)} | {_fmt_f(p2['excl_ranker']['hit@5'], 6)} | {_fmt_f(p2['excl_ranker']['mrr@5'], 6)} | — |",
        "",
        "---",
        "",
        "## 3. Детализация части 4b (аномалии перемещений: фиксированный порог октября vs Equal-K)",
        "",
        f"После исключения **{_fmt_int(aman['n_transitions_dropped_crossing_gap'])}** переходов, пересекавших сбой покрытия 11–12 октября, всего валидных переходов: **{_fmt_int(aman['n_transitions'])}** (в тесте: **{_fmt_int(p4b['n_test'])}**). Признаки Isolation Forest: `{', '.join(aman['features_if'])}` (с явной конечной обработкой NaN/inf `{aman.get('if_nan_handling', 'finite')}`, `max_samples = {aman['max_samples']}`). Основной детектор, выбранный строго по validation AP: **`{aman['primary_detector']}`**.",
        "",
        "В v3 каждое изменение проверяется по исходной истории до события. Для замены вышки используется каталог train. Частоты учитывают изменённое событие один раз. Для длинной паузы сокращается предыдущая сессия. Другие события сохраняются. Оценки v2 и v3 напрямую несопоставимы.",
        "",
        "### Сравнение при одинаковом фактическом числе предупреждений (Equal-K, среднее по 5 seed, test)",
        "",
        "| Бюджет | K (алертов) | ECDF Rule P@K | ECDF Rule R@K | ECDF Rule F1@K | IF P@K | IF R@K | IF F1@K |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for b_lbl in ("0.5%", "1.0%", "2.0%", "5.0%"):
        r_eq = a_eqk_1["rule"][b_lbl]
        i_eq = a_eqk_1["isolation_forest"][b_lbl]
        lines.append(
            f"| {b_lbl} | {_fmt_int(r_eq['k'])} | {_fmt_f(r_eq['precision_at_k'])} | {_fmt_f(r_eq['recall_at_k'])} | {_fmt_f(r_eq['F1_at_k'])} "
            f"| {_fmt_f(i_eq['precision_at_k'])} | {_fmt_f(i_eq['recall_at_k'])} | {_fmt_f(i_eq['F1_at_k'])} |"
        )

    lines += [
        "",
        "### Сравнение при фиксированных порогах, откалиброванных на октябре (среднее по 5 seed, test)",
        "",
        "| Номинальный бюджет | ECDF Rule факт. алертов | ECDF Rule P | ECDF Rule R | ECDF Rule F1 | IF факт. алертов | IF P | IF R | IF F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for b_lbl in ("0.5%", "1.0%", "2.0%", "5.0%"):
        r_oc = a_oct_1["rule"][b_lbl]
        i_oc = a_oct_1["isolation_forest"][b_lbl]
        lines.append(
            f"| {b_lbl} | {_fmt_f(r_oc['n_alerts'], 1)} | {_fmt_f(r_oc['precision'])} | {_fmt_f(r_oc['recall'])} | {_fmt_f(r_oc['F1'])} "
            f"| {_fmt_f(i_oc['n_alerts'], 1)} | {_fmt_f(i_oc['precision'])} | {_fmt_f(i_oc['recall'])} | {_fmt_f(i_oc['F1'])} |"
        )

    # Single-seed vs 5-seed note
    s42_r_ap = float(_lookup(p4b["metrics"], "anomalies/metrics.csv", split="test", scenario="synthetic_seed42", model="rule", metric="AP")["value"])
    s42_i_ap = float(_lookup(p4b["metrics"], "anomalies/metrics.csv", split="test", scenario="synthetic_seed42", model="isolation_forest", metric="AP")["value"])
    lines += [
        "",
        f"Контроль воспроизводимости по seed (test): один seed (`seed=42`) — Rule AP = {_fmt_f(s42_r_ap, 6)}, IF AP = {_fmt_f(s42_i_ap, 6)}; среднее по {len(a_seeds)} seed `{a_seeds}` — Rule AP = {_fmt_f(a_stab_t['rule']['AP']['mean'], 6)} ± {_fmt_f(a_stab_t['rule']['AP']['std'], 6)}, IF AP = {_fmt_f(a_stab_t['isolation_forest']['AP']['mean'], 6)} ± {_fmt_f(a_stab_t['isolation_forest']['AP']['std'], 6)}.",
        "",
        "---",
        "",
        "## 4. Детализация части 5 (простои и предупреждения, ноябрь)",
        "",
        f"- **Сценарий `early`** (`{_fmt_int(p5['te']['eligible_events'])}` оценимых эпизодов): `true_events = {_fmt_int(p5['te']['true_events'])}`, `false_alerts = {_fmt_int(p5['te']['false_alerts'])}`, `event_precision = {_fmt_pct(p5['early_cb']['event_precision'])}`, `event_recall = {_fmt_pct(p5['early_cb']['event_recall'])}`, `share_before_start = {_fmt_pct(p5['early_cb']['share_before_start'])}` (доля TP строго до начала простоя), **`advance_recall = {_fmt_pct(p5['early_cb']['advance_recall'])}`** (доля всех оценимых эпизодов, обнаруженных строго до начала), `median_lead_min = {_fmt_f(p5['early_cb']['median_lead_min'], 1)}` мин.",
        f"- **Сценарий `post15`** (`{_fmt_int(p5['tp15']['eligible_events'])}` длинных эпизодов): `true_events = {_fmt_int(p5['tp15']['true_events'])}`, `false_alerts = {_fmt_int(p5['tp15']['false_alerts'])}`, `event_precision = {_fmt_pct(p5['post15_cb']['event_precision'])}`, `event_recall = {_fmt_pct(p5['post15_cb']['event_recall'])}`, `event_F1 = {_fmt_f(p5['post15_cb']['event_F1'])}`.",
        "- **Интерпретация:** отсутствие зарегистрированных сессий в журнале фиксирует наблюдаемую неактивность (предполагаемый простой), но на имеющихся данных без сетевой телеметрии не доказывает техническую неисправность оборудования базовой станции.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Сборка и валидация reports/FINAL_METRICS.md")
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--check", action="store_true", help="Проверить актуальность без перезаписи")
    p.add_argument("--published-only", action="store_true",
                   help="Для частей 3–5 использовать только опубликованные reports/")
    args = p.parse_args(argv)

    root = args.root.resolve()
    out_path = (args.out or (root / "reports" / "FINAL_METRICS.md")).resolve()
    from src.sync_reports import summary, sync_reports

    if not args.check and args.out is None:
        sync_reports(root, tasks=[] if args.published_only else None)
        return 0
    data = validate_and_collect(root)
    content = render_markdown(data)

    if args.check:
        if not out_path.exists():
            print(f"[FAIL] Файл отсутствует: {out_path}", file=sys.stderr)
            return 1
        existing = out_path.read_text(encoding="utf-8").replace("\r\n", "\n")
        if existing != content:
            print(f"[FAIL] {out_path} не синхронизирован с актуальными CSV/JSON метриками!", file=sys.stderr)
            return 1
        if args.out is None:
            readme = (root / "README.md").read_text(encoding="utf-8")
            if summary(readme, content) != readme:
                print("[FAIL] README.md: устарела сводная таблица", file=sys.stderr)
                return 1
        print(f"[OK] {out_path} актуален и прошёл все проверки согласованности.")
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(content, encoding="utf-8", newline="\n")
    print(f"[OK] Сформирован {out_path} ({len(content)} байт).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

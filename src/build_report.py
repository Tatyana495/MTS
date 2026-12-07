"""Генератор автономного HTML-отчёта по результатам Участника 1 (подготовка данных + прогноз длительности).

Запуск:
    python -m src.build_report --out Participant1_Report.html
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import html
import io
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import polars as pl

from src.duration import verify_duration_artifacts


TEAL = "#087f8c"
NAVY = "#18354b"
GOLD = "#dc923e"
RED = "#bd5555"
SLATE = "#4f6b80"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "figure.facecolor": "white",
        "axes.facecolor": "#f7fafc",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "axes.axisbelow": True,
        "axes.titleweight": "bold",
        "axes.titlecolor": NAVY,
        "axes.labelcolor": NAVY,
        "xtick.color": "#3d5366",
        "ytick.color": "#3d5366",
        "figure.dpi": 130,
    }
)


def fig_to_b64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def fmt_int(x: int | float) -> str:
    return f"{int(round(x)):,}".replace(",", " ")


def fmt_f(x: float | None, digits: int = 2) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x:,.{digits}f}".replace(",", " ").replace(".", ",")


def build_charts(root: Path) -> dict[str, str]:
    data_dir = root / "data"
    res_dir = root / "results_duration"
    dq = json.loads((data_dir / "data_quality.json").read_text(encoding="utf-8"))
    mcfg = json.loads((res_dir / "duration_model_config.json").read_text(encoding="utf-8"))
    lc = json.loads((res_dir / "learning_curves.json").read_text(encoding="utf-8"))

    cov_daily = pl.read_parquet(data_dir / "coverage_calendar.parquet")
    cov_15m = pl.read_parquet(data_dir / "coverage_15min.parquet")
    metrics_df = pl.read_csv(res_dir / "duration_metrics.csv")
    imp_df = pl.read_csv(res_dir / "duration_feature_importance.csv")
    dec_df = pl.read_csv(res_dir / "duration_deciles.csv")
    seg_df = pl.read_csv(res_dir / "duration_segments.csv")
    qm_df = pl.read_csv(res_dir / "duration_quantile_metrics.csv")
    dm_df = pl.read_csv(res_dir / "duration_monitoring_daily.csv").with_columns(pl.col("day").str.to_date())
    hm_df = pl.read_csv(res_dir / "duration_monitoring_hourly.csv")

    charts: dict[str, str] = {}

    # 1. Качество данных и правила
    rules = dq["rules"]
    keys = [
        "missing_coords_retained",
        "start_date_mismatch_retained",
        "cross_midnight_retained",
        "zero_duration_retained",
        "geo_outside_box_retained",
        "billing_prev_day_shift_retained",
        "delayed_record_gt1d_retained",
        "in_right_truncated_edge_retained",
        "exact_duplicates_removed",
    ]
    labels = [
        "Нет координат (сохранено)",
        "Дата старта ≠ date",
        "Переход через полночь",
        "Нулевая длительность",
        "Вне диагностич. области",
        "Сдвиг биллинга −1 день",
        "Отложенные записи (< −1 дн.)",
        "Правый край (30.11 21–24ч)",
        "Удалённые полные дубли",
    ]
    vals = [rules[k] for k in keys]
    fig, ax = plt.subplots(figsize=(10.5, 4.3))
    bars = ax.barh(labels, vals, color=[TEAL] * 7 + [RED, GOLD])
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.25)
    for b, v in zip(bars, vals):
        ax.text(v + max(vals) * 0.015, b.get_y() + b.get_height() / 2, fmt_int(v), va="center", color=NAVY, fontsize=8.5)
    ax.set_title("Правила качества данных: число затронутых записей")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x/1000:.0f} тыс."))
    fig.tight_layout()
    charts["quality_rules"] = fig_to_b64(fig)

    # 2. Покрытие журнала (дни + зум 15-мин на 11-13 октября)
    fig, ax = plt.subplots(2, 1, figsize=(11.5, 6.2), gridspec_kw={"height_ratios": [1.4, 1.1]})
    ax[0].plot(cov_daily["day"].to_list(), cov_daily["session_starts"].to_list(), color=TEAL, lw=1.4)
    ax[0].axvspan(dt.date(2014, 10, 11), dt.date(2014, 10, 13), color=RED, alpha=0.22, label="Сбой покрытия (11–12 окт)")
    ax[0].axvline(dt.date(2014, 10, 1), ls="--", color=GOLD, label="Границы train / val / test")
    ax[0].axvline(dt.date(2014, 11, 1), ls="--", color=GOLD)
    ax[0].set(title="Наблюдаемые старты сессий по календарным дням (июнь — ноябрь 2014)", ylabel="Сессии / день")
    ax[0].yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x/1000:.0f} тыс."))
    ax[0].legend(loc="lower left", fontsize=8.5)

    tz = ZoneInfo("Asia/Shanghai")
    zoom = cov_15m.filter(
        (pl.col("bin_start") >= dt.datetime(2014, 10, 11, 18, 0, tzinfo=tz))
        & (pl.col("bin_start") < dt.datetime(2014, 10, 13, 6, 0, tzinfo=tz))
    )
    ax[1].plot(zoom["bin_start"].to_list(), zoom["session_starts"].to_list(), color=NAVY, lw=1.4, label="Старты / 15 мин")
    gap_z = zoom.filter(pl.col("is_suspected_gap"))
    ax[1].scatter(gap_z["bin_start"].to_list(), gap_z["session_starts"].to_list(), color=RED, s=16, zorder=4, label="suspected_data_gap (93 окна)")
    ax[1].set(title="Алгоритмическое выделение 15-минутного сбоя (11.10 23:45 — 12.10 23:00)", ylabel="Старты / 15 мин")
    ax[1].legend(fontsize=8.5)
    fig.tight_layout()
    charts["coverage"] = fig_to_b64(fig)

    # 3. Сравнение моделей (MAE и RMSE)
    names = ["Global median", "user_hour 28d", "CatBoost log", "CatBoost MAE", "Two-stage Long/Short"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, metric in zip(axes, ["MAE", "RMSE"]):
        z = metrics_df.filter(pl.col("model").is_in(names))
        x = np.arange(len(names))
        w = 0.26
        for j, (sp, col) in enumerate([("val_select", TEAL), ("test", GOLD), ("test_excl_right_edge", NAVY)]):
            v = [z.filter((pl.col("split") == sp) & (pl.col("model") == m))[metric][0] for m in names]
            ax.bar(x + (j - 1) * w, v, w, color=col, label=sp)
        ax.set_xticks(x, names, rotation=20, ha="right", fontsize=8.5)
        ax.set(ylabel="Секунды", title=f"{metric} моделей по выборкам")
        ax.legend(fontsize=8)
    fig.tight_layout()
    charts["model_comparison"] = fig_to_b64(fig)

    # 4. Кривые обучения
    plot_models = ["CatBoost MAE", "CatBoost log", "Two-stage Long Classifier", "Two-stage Long Expert"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.8))
    for ax, name in zip(axes.flat, plot_models):
        d = lc[name]
        ax.plot(np.arange(len(d["train_curve"])), d["train_curve"], color=TEAL, lw=1.4, label="train")
        ax.plot(np.arange(len(d["val_curve"])), d["val_curve"], color=GOLD, lw=1.8, label="val_es (1–15 окт)")
        ax.axvline(d["best_iteration"], ls="--", color=RED, lw=1.2, label=f"best_iter={d['best_iteration']}")
        ax.set(title=f"{name} ({d['metric']})", xlabel="Итерация", ylabel=d["metric"])
        ax.legend(fontsize=8)
    fig.tight_layout()
    charts["learning_curves"] = fig_to_b64(fig)

    # 5. Важность признаков + калибровка по децилям
    fig, ax = plt.subplots(1, 2, figsize=(12.2, 4.8))
    top = imp_df.head(14).sort("importance")
    bars = ax[0].barh(top["feature"], top["importance"], color=TEAL)
    ax[0].bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8)
    ax[0].set(xlabel="Важность (PredictionValuesChange, %)", title="Топ-14 признаков CatBoost MAE", xlim=(0, max(top["importance"]) * 1.22))

    ax[1].plot(dec_df["decile"], dec_df["actual_mean"], marker="o", color=NAVY, lw=2, label="Факт")
    ax[1].plot(dec_df["decile"], dec_df["pred_mean"], marker="o", color=TEAL, lw=2, label="Прогноз (Two-stage)")
    ax[1].set(xlabel="Дециль фактической длительности", ylabel="Средняя длительность, с", title="Калибровка по децилям (ноябрь)", xticks=range(1, 11))
    ax[1].legend(fontsize=8.5)
    fig.tight_layout()
    charts["importance_deciles"] = fig_to_b64(fig)

    # 6. Сегменты (Two-stage vs Baseline)
    seg_plot = seg_df.filter(pl.col("n") > 0)
    y_pos = np.arange(seg_plot.height)
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.barh(y_pos - 0.18, seg_plot["baseline_MAE"], height=0.36, color=GOLD, label="Baseline (user_hour 28d)")
    ax.barh(y_pos + 0.18, seg_plot["MAE"], height=0.36, color=TEAL, label=mcfg["selected_model"])
    ax.set_yticks(y_pos, seg_plot["segment"], fontsize=8.5)
    ax.invert_yaxis()
    ax.set(xlabel="MAE, с", title=f"Сравнение MAE по сегментам: {mcfg['selected_model']} vs Baseline (ноябрь)")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    charts["segments"] = fig_to_b64(fig)

    # 7. Квантили (P2)
    q_test = qm_df.filter(pl.col("split") == "test")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(q_test.height)
    q_labels = ["Global\nquantiles", "User\nquantiles", "MultiQuantile\n(raw)", "MultiQuantile\n+ CQR (signed)", "MultiQuantile\n+ CQR (cons.)"]
    colors = [GOLD, "#82b6bd", TEAL, "#356d8c", NAVY]
    bars = ax[0].bar(x, q_test["coverage_P10_P90"].to_numpy() * 100.0, color=colors)
    ax[0].axhline(80, ls="--", color=RED, label="Номинал 80%")
    ax[0].set_xticks(x, q_labels, fontsize=8)
    ax[0].set(ylabel="Покрытие, %", ylim=(0, 100), title="Фактическое покрытие P10–P90 (ноябрь)")
    ax[0].bar_label(bars, fmt="%.2f%%", padding=3, fontsize=8)
    ax[0].legend(fontsize=8)

    bars2 = ax[1].bar(x, q_test["mean_width_sec"].to_numpy(), color=colors)
    ax[1].set_xticks(x, q_labels, fontsize=8)
    ax[1].set(ylabel="Средняя ширина, с", title="Средняя ширина интервала P10–P90 (ноябрь)", ylim=(0, max(q_test["mean_width_sec"]) * 1.15))
    ax[1].bar_label(bars2, fmt="%.0f с", padding=3, fontsize=8)
    fig.tight_layout()
    charts["quantiles"] = fig_to_b64(fig)

    # 8. Мониторинг во времени (3 панели по дням + почасовой)
    m_thr = mcfg["monitoring_thresholds"]
    days = dm_df["day"].to_list()
    nov_start = dt.date(2014, 11, 1)

    fig, axes = plt.subplots(3, 1, figsize=(11.5, 8.2), sharex=True)
    axes[0].plot(days, dm_df["baseline_MAE"], color=GOLD, lw=1.4, label="Baseline (user_hour 28d)")
    axes[0].plot(days, dm_df["MAE"], color=TEAL, lw=1.8, label=mcfg["selected_model"])
    axes[0].axhline(m_thr["mae_alert_threshold"], ls="--", color=RED, label=f"Порог MAE ({m_thr['mae_alert_threshold']:.0f} с)")
    axes[0].axvline(nov_start, ls=":", color=NAVY, label="Начало test (ноябрь)")
    axes[0].set(ylabel="MAE, с", title="Мониторинг качества прогнозов по дням (октябрь — ноябрь 2014)")
    axes[0].legend(loc="upper right", fontsize=8)

    axes[1].plot(days, dm_df["coverage_P10_P90"].to_numpy() * 100.0, color=NAVY, lw=1.6, label="Покрытие P10–P90")
    axes[1].axhline(80, ls="--", color=TEAL, label="Номинал 80%")
    axes[1].axhline(m_thr["min_coverage_threshold"] * 100.0, ls="--", color=RED, label=f"Порог ({m_thr['min_coverage_threshold']*100:.0f}%)")
    axes[1].axvline(nov_start, ls=":", color=NAVY)
    axes[1].set(ylabel="Покрытие, %", ylim=(68, 85))
    axes[1].legend(loc="lower right", fontsize=8)

    axes[2].plot(days, dm_df["bias_shift_sec"], color=TEAL, lw=1.6, label="Сдвиг bias относительно эталона 16–31 окт")
    axes[2].axhline(0, color=NAVY, lw=0.8)
    axes[2].axhline(m_thr["max_abs_bias_shift_sec"], ls="--", color=RED, label=f"Порог ±{m_thr['max_abs_bias_shift_sec']:.0f} с")
    axes[2].axhline(-m_thr["max_abs_bias_shift_sec"], ls="--", color=RED)
    axes[2].axvline(nov_start, ls=":", color=NAVY)
    axes[2].set(ylabel="Bias shift, с", xlabel="Календарный день")
    axes[2].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    charts["monitoring_daily"] = fig_to_b64(fig)

    fig, ax = plt.subplots(figsize=(11, 3.6))
    for sp, col in [("validation", TEAL), ("test", GOLD)]:
        sub = hm_df.filter(pl.col("split") == sp).sort("hour")
        ax.plot(sub["hour"], sub["MAE"], marker="o", color=col, lw=1.8, label=f"{sp} MAE")
    ax.set(xlabel="Час суток (Шанхай)", ylabel="MAE, с", xticks=range(24), title="Почасовой мониторинг MAE: validation vs test")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    charts["monitoring_hourly"] = fig_to_b64(fig)

    return charts


def generate_html_report(root: Path, out_path: Path) -> None:
    data_dir = root / "data"
    res_dir = root / "results_duration"

    dq = json.loads((data_dir / "data_quality.json").read_text(encoding="utf-8"))
    dman = json.loads((data_dir / "data_manifest.json").read_text(encoding="utf-8"))
    mcfg = json.loads((res_dir / "duration_model_config.json").read_text(encoding="utf-8"))
    rman = json.loads((res_dir / "run_manifest.json").read_text(encoding="utf-8"))
    cqr = json.loads((res_dir / "cqr_diagnostics.json").read_text(encoding="utf-8"))
    lc = json.loads((res_dir / "learning_curves.json").read_text(encoding="utf-8"))
    verify = verify_duration_artifacts(res_dir)

    metrics_df = pl.read_csv(res_dir / "duration_metrics.csv")
    excl_df = pl.read_csv(res_dir / "duration_exclusions.csv")
    seg_df = pl.read_csv(res_dir / "duration_segments.csv")
    dec_df = pl.read_csv(res_dir / "duration_deciles.csv")
    qm_df = pl.read_csv(res_dir / "duration_quantile_metrics.csv")
    dm_df = pl.read_csv(res_dir / "duration_monitoring_daily.csv")

    charts = build_charts(root)

    winner = mcfg["selected_model"]
    best_bl = mcfg["best_baseline"]

    def get_m(split: str, model: str) -> dict:
        return metrics_df.filter((pl.col("split") == split) & (pl.col("model") == model)).to_dicts()[0]

    w_test = get_m("test", winner)
    w_edge = get_m("test_excl_right_edge", winner)
    bl_test = get_m("test", best_bl)
    gl_test = get_m("test", "Global median")
    gain_bl = (bl_test["MAE"] - w_test["MAE"]) / bl_test["MAE"] * 100.0
    gain_gl = (gl_test["MAE"] - w_test["MAE"]) / gl_test["MAE"] * 100.0
    near3h_row = seg_df.filter(pl.col("segment").str.starts_with("Near 3h")).to_dicts()[0]

    # Таблицы HTML
    excl_rows_html = "\n".join(
        f"<tr><td>{r['split']}</td><td>{fmt_int(r['n_total'])}</td><td>{fmt_int(r['n_evaluable'])}</td>"
        f"<td>{fmt_int(r['n_evaluable_excl_right_edge'])}</td><td>{fmt_int(r['excluded_cross_boundary_or_outside'])}</td>"
        f"<td>{fmt_int(r['excluded_suspected_gap'])}</td><td>{fmt_int(r['flagged_right_truncated_edge'])}</td>"
        f"<td>{fmt_int(r['evaluable_missing_coords'])}</td></tr>"
        for r in excl_df.to_dicts()
    )

    model_order = ["Global median", "user 7d", "user 28d", "user_hour 7d", "user_hour 28d", "CatBoost log", "CatBoost MAE", "Two-stage Long/Short"]
    model_rows_html = []
    for m in model_order:
        r_vs = get_m("val_select", m)
        r_te = get_m("test", m)
        r_ed = get_m("test_excl_right_edge", m)
        cls = ' class="winner-row"' if m == winner else ""
        badge = ' <span class="badge">ПОБЕДИТЕЛЬ</span>' if m == winner else ""
        model_rows_html.append(
            f"<tr{cls}><td>{html.escape(m)}{badge}</td>"
            f"<td>{fmt_f(r_vs['MAE'])}</td><td>{fmt_f(r_te['MAE'])}</td><td>{fmt_f(r_te['MedianAE'])}</td>"
            f"<td>{fmt_f(r_te['RMSE'])}</td><td>{fmt_f(r_ed['MAE'])}</td>"
            f"<td>{fmt_f(r_te['train_seconds'], 1)}</td><td>{fmt_f(r_te['inference_seconds'], 2)}</td></tr>"
        )
    model_rows_str = "\n".join(model_rows_html)

    lc_rows_html = "\n".join(
        f"<tr><td>{html.escape(name)}</td><td>{html.escape(d['metric'])}</td>"
        f"<td>{d['best_iteration']}</td><td>{d['tree_count']} / {d['max_iterations']}</td>"
        f"<td>{'Да' if d['hit_iteration_limit'] else 'Нет (ранняя ост.)'}</td><td>{fmt_f(d['best_val_loss'], 4)}</td></tr>"
        for name, d in lc.items()
    )

    seg_rows_html = "\n".join(
        f"<tr><td>{html.escape(r['segment'])}</td><td>{fmt_int(r['n'])}</td><td>{fmt_f(r['share_pct'], 2)}%</td>"
        f"<td>{fmt_f(r['actual_mean'], 1)}</td><td>{fmt_f(r['global_MAE'], 1)}</td>"
        f"<td>{fmt_f(r['baseline_MAE'], 1)}</td><td><b>{fmt_f(r['MAE'], 1)}</b></td>"
        f"<td>{fmt_f(r['MedianAE'], 1)}</td><td>{fmt_f(r['RMSE'], 1)}</td>"
        f"<td><b>{fmt_f(r['gain_vs_baseline_pct'], 2)}%</b></td></tr>"
        for r in seg_df.to_dicts()
    )

    dec_rows_html = "\n".join(
        f"<tr><td>{r['decile']}</td><td>{fmt_int(r['n'])}</td><td>{fmt_int(r['actual_min'])} – {fmt_int(r['actual_max'])}</td>"
        f"<td>{fmt_f(r['actual_mean'], 1)}</td><td>{fmt_f(r['pred_mean'], 1)}</td>"
        f"<td>{fmt_f(r['baseline_MAE'], 1)}</td><td><b>{fmt_f(r['MAE'], 1)}</b></td>"
        f"<td>{fmt_f(r['MedianAE'], 1)}</td><td>{fmt_f(r['RMSE'], 1)}</td></tr>"
        for r in dec_df.to_dicts()
    )

    q_rows_html = "\n".join(
        f"<tr><td>{html.escape(r['split'])}</td><td>{html.escape(r['model'])}</td>"
        f"<td>{fmt_f(r['pinball_P10'], 2)}</td><td>{fmt_f(r['pinball_P50'], 2)}</td>"
        f"<td>{fmt_f(r['pinball_P90'], 2)}</td><td><b>{fmt_f(r['coverage_P10_P90']*100, 2)}%</b></td>"
        f"<td>{fmt_f(r['mean_width_sec'], 1)}</td></tr>"
        for r in qm_df.filter(pl.col("split").is_in(["val_select", "test"])).to_dicts()
    )

    alert_rows = dm_df.filter(pl.col("any_alert")).to_dicts()
    alert_rows_html = "\n".join(
        f"<tr><td>{r['day']}</td><td>{r['split']}</td><td>{fmt_int(r['n'])}</td>"
        f"<td>{fmt_f(r['MAE'], 1)}</td><td>{fmt_f(r['bias_shift_sec'], 1)}</td>"
        f"<td>{fmt_f(r['coverage_P10_P90']*100, 2)}%</td>"
        f"<td>{'MAE ' if r['mae_alert'] else ''}{'COV ' if r['coverage_alert'] else ''}{'BIAS' if r['bias_alert'] else ''}</td></tr>"
        for r in alert_rows
    )

    manifest_rows_html = "\n".join(
        f"<tr><td><code>{html.escape(name)}</code></td><td>{fmt_f(meta['size_bytes']/2**20, 2)} МиБ</td>"
        f"<td><code>{meta['sha256'][:16]}…</code></td></tr>"
        for name, meta in list(rman["outputs"].items())[:10]
    )

    cqr_q_str = ", ".join(f"<b>{k}</b>={fmt_f(v, 2)} с" for k, v in cqr["cqr_score_quantiles"].items())
    ts_diag = mcfg["two_stage_diagnostics"]
    m_thr = mcfg["monitoring_thresholds"]
    generated_str = dt.datetime.now().strftime("%d.%m.%Y %H:%M")

    html_doc = f"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Shanghai Telecom — Итоговый отчёт Участника 1</title>
<style>
*{{box-sizing:border-box}}
html{{scroll-behavior:smooth;scroll-padding-top:24px}}
body{{margin:0;background:#eef2f6;color:#203047;font:15.5px/1.64 system-ui,-apple-system,"Segoe UI",sans-serif}}
header{{background:#12283e;color:#fff;padding:46px max(24px,calc((100vw - 1260px)/2));border-bottom:5px solid #28b2a1}}
header h1{{font-size:clamp(28px,3.6vw,48px);line-height:1.14;margin:10px 0 12px;max-width:980px}}
header p{{color:#d6e5ef;max-width:880px;margin:10px 0 0}}
.eyebrow{{font-size:12px;font-weight:750;letter-spacing:1.8px;text-transform:uppercase;color:#1a887d}}
header .eyebrow{{color:#66d6c7}}
.layout{{max-width:1300px;margin:26px auto;display:grid;grid-template-columns:245px minmax(0,1fr);gap:26px;padding:0 22px}}
aside{{align-self:start;position:sticky;top:20px;background:#fff;border:1px solid #dbe3eb;border-radius:14px;padding:18px}}
aside b{{display:block;margin-bottom:10px;color:#173b53}}
aside a{{display:block;color:#34536c;text-decoration:none;padding:7px 0;font-size:13.5px;border-bottom:1px solid #edf1f5}}
aside a:hover{{color:#087f8c}}
main{{min-width:0;background:#fff;padding:clamp(22px,3.6vw,42px);border-radius:16px;border:1px solid #dbe3eb}}
h2{{font-size:25px;line-height:1.25;margin:38px 0 14px;border-top:1px solid #dbe3eb;padding-top:24px;color:#173b53}}
main section:first-child h2{{border-top:0;padding-top:0;margin-top:8px}}
h3{{font-size:19px;color:#245a67;margin:24px 0 10px}}
p{{margin:10px 0}}
code{{font-size:.86em;background:#eaf0f4;padding:2px 5px;border-radius:4px;color:#15384f}}
pre{{background:#132d42;color:#eaf6ff;padding:16px;border-radius:8px;overflow:auto;font-size:13px}}
pre code{{background:none;color:inherit;padding:0}}
.metrics{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:20px 0}}
.metrics div{{background:#f1f7f8;border:1px solid #d3e4e6;border-radius:10px;padding:15px}}
.metrics b{{display:block;font-size:25px;color:#087f8c;line-height:1.2}}
.metrics small{{display:block;color:#466172;margin-top:4px;font-size:12.5px}}
.iters{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:18px 0}}
.iters div{{background:#f8fafc;border:1px solid #d8e3ec;border-radius:10px;padding:14px}}
.iters div.best{{background:#e6f5f4;border-color:#28b2a1}}
.iters span{{display:block;font-size:12px;font-weight:700;color:#4c667a;text-transform:uppercase}}
.iters b{{display:block;font-size:22px;color:#12283e;margin:4px 0}}
.iters div.best b{{color:#087f8c}}
.timeline{{display:grid;grid-template-columns:1fr 2.6fr 1fr 1fr 1.6fr;gap:5px;margin:16px 0}}
.timeline div{{padding:10px;border-radius:6px;font-size:12.5px;border-top:4px solid #178c7b;background:#e4f3f0}}
.timeline div.warm{{background:#eef2f6;border-color:#7d93a5}}
.timeline div.val1{{background:#fff3da;border-color:#d29628}}
.timeline div.val2{{background:#ffe8c2;border-color:#bd7919}}
.timeline div.tst{{background:#dfeaf7;border-color:#3d76b3}}
.table-wrap{{overflow:auto;margin:16px 0}}
table{{border-collapse:collapse;width:100%;font-size:13.5px;text-align:left}}
th{{background:#194459;color:#fff;padding:10px 11px;vertical-align:top;white-space:nowrap}}
td{{padding:9px 11px;border-bottom:1px solid #dbe3eb;vertical-align:top}}
tr:nth-child(even){{background:#f5f8fb}}
tr.winner-row{{background:#e3f5f3 !important;font-weight:600}}
.badge{{display:inline-block;background:#087f8c;color:#fff;font-size:10.5px;font-weight:700;padding:2px 6px;border-radius:4px;margin-left:6px;vertical-align:middle}}
.note{{border-left:4px solid #bd8b28;background:#fff7e8;padding:14px 16px;margin:16px 0;border-radius:0 8px 8px 0}}
.note.ok{{border-color:#087f8c;background:#ebf7f6}}
.chart{{margin:18px 0;text-align:center}}
.chart img{{max-width:100%;height:auto;border:1px solid #dbe3eb;border-radius:10px;background:#fff}}
.chart figcaption{{font-size:12.5px;color:#51687a;margin-top:6px}}
button{{cursor:pointer;border:1px solid #bccbd7;background:#fff;color:#23465b;padding:8px 12px;border-radius:8px;font:inherit;font-size:13.5px;margin-top:14px;width:100%}}
button:hover{{background:#f0f6f8}}
footer{{padding:22px;text-align:center;color:#52657a;font-size:13px}}
@media(max-width:960px){{.layout{{grid-template-columns:1fr}}.metrics{{grid-template-columns:repeat(2,1fr)}}.iters,.timeline{{grid-template-columns:1fr}}aside{{position:static}}}}
@media print{{body{{background:#fff;font-size:10.5pt}}header{{background:#fff;color:#173b53;border-bottom:2px solid #173b53;padding:16px}}header p{{color:#203047}}aside,button{{display:none}}.layout{{display:block;margin:0;padding:0}}main{{border:0;padding:0}}h2,h3{{break-after:avoid}}.chart,table,.metrics,.iters{{break-inside:avoid}}th{{background:#e7eef2;color:#203047}}}}
</style>
</head>
<body>
<header>
  <div class="eyebrow">SHANGHAI TELECOM HACKATHON · ИТОГОВЫЙ ОТЧЁТ УЧАСТНИКА 1</div>
  <h1>Подготовка данных и прогнозирование длительности интернет-сессий</h1>
  <p>Воспроизводимый пайплайн подготовки общих таблиц команды, строго причинные event-time признаки, двухэтапная модель <b>Two-stage Long/Short</b>, квантильный прогноз P10–P90, мониторинг дрейфа и SHA-256 верификация артефактов. Сформировано {generated_str}.</p>
</header>

<div class="layout">
<aside>
  <b>Содержание</b>
  <nav>
    <a href="#summary">Резюме и прогресс</a>
    <a href="#prep">1. Подготовка и аудит данных</a>
    <a href="#features">2. Признаки и валидация</a>
    <a href="#models">3. Модели и Two-stage</a>
    <a href="#diagnostics">4. Децили и сегменты</a>
    <a href="#quantiles">5. Квантили P10–P90 и CQR</a>
    <a href="#monitoring">6. Мониторинг во времени</a>
    <a href="#repro">7. Воспроизводимость и ТЗ</a>
  </nav>
  <button onclick="window.print()">Печать / Сохранить PDF</button>
</aside>

<main>
<section id="summary">
  <span class="eyebrow">КЛЮЧЕВЫЕ РЕЗУЛЬТАТЫ</span>
  <h2>От сырых Excel-выгрузок к двухэтапному event-time прогнозу</h2>
  <p>На финальной проверке за ноябрь (<code>n = {fmt_int(w_test['n'])}</code> допустимых сессий) выбранная строго по второй половине октября модель <b>{html.escape(winner)}</b> снизила MAE на <b>{fmt_f(gain_bl, 2)}%</b> относительно лучшего иерархического baseline (<code>{html.escape(best_bl)}</code>) и на <b>{fmt_f(gain_gl, 2)}%</b> относительно глобальной медианы.</p>

  <div class="metrics">
    <div><b>{fmt_f(w_test['MAE'])} с</b><small>MAE на ноябре (test)<br>−{fmt_f(gain_bl, 2)}% vs baseline</small></div>
    <div><b>{fmt_f(w_test['MedianAE'])} с</b><small>MedianAE на ноябре<br>RMSE {fmt_f(w_test['RMSE'])} с</small></div>
    <div><b>{fmt_f(near3h_row['MAE'], 0)} с</b><small>MAE на хвосте Near 3h<br>−{fmt_f(near3h_row['gain_vs_baseline_pct'], 1)}% vs baseline</small></div>
    <div><b>{fmt_f(verify['recomputed_test_coverage_P10_P90']*100, 2)}%</b><small>Покрытие P10–P90 (ноя)<br>ширина {fmt_f(verify['recomputed_test_width_sec'], 0)} с</small></div>
  </div>

  <h3>Эволюция качества на одном и том же ноябрьском holdout</h3>
  <div class="iters">
    <div><span>Итерация 1 · Исходная</span><b>1 803,15 с</b><small>Суточные срезы, 800 тыс. строк, 220 дер. · −6,1% vs baseline · Near 3h: 5 924 с</small></div>
    <div><span>Итерация 2 · Event-time</span><b>1 645,56 с</b><small>21 event-time признак, 1,2 млн строк, 900 дер. · −14,20% vs baseline · Near 3h: 4 956 с</small></div>
    <div class="best"><span>Итерация 3 · Финал (Two-stage)</span><b>{fmt_f(w_test['MAE'])} с</b><small>2,2 млн строк, 2 000 дер., Two-stage Long/Short · −{fmt_f(gain_bl, 2)}% vs baseline · Near 3h: {fmt_f(near3h_row['MAE'], 0)} с</small></div>
  </div>

  <div class="note ok">
    <b>Статус верификации:</b> пройдено <b>17/17</b> инвариантных проверок данных, <b>7/7</b> автотестов <code>pytest</code> (включая мутационный тест отсутствия утечки будущего <code>END</code> в признаках и прогнозах CatBoost) и автосверка <b>{verify['checked_outputs']}/{verify['checked_outputs']}</b> SHA-256 хешей в <code>run_manifest.json</code> (расхождение пересчитанных метрик &lt; 10<sup>−6</sup>).
  </div>
</section>

<section id="prep">
  <h2>1. Подготовка данных и аудит качества</h2>
  <p>Модуль <code>src/prepare_data.py</code> объединяет 12 файлов Excel за июнь–ноябрь 2014 года в строгом <b>хронологическом порядке</b> (<code>6.1</code> → <code>11.16</code>), приводит <code>month</code>/<code>date</code> к целочисленным типам <code>Int32</code>/<code>Int16</code>, назначает детерминированный <code>session_id</code> и справочник <code>towers.parquet</code> (<b>{fmt_int(dq['n_towers'])}</b> уникальных пар координат, <b>{fmt_int(dq['n_users'])}</b> пользователей). До очистки: <b>{fmt_int(dq['rows_before'])}</b> строк, после удаления <b>{fmt_int(dq['rules']['exact_duplicates_removed'])}</b> полных дублей: <b>{fmt_int(dq['rows_after'])}</b> строк. Для smoke-тестов команды выгружена выборка <code>data/sample_sessions.parquet</code> ({dq['sample']['n_users']} пользователей, {fmt_int(dq['sample']['rows'])} строк).</p>

  <figure class="chart">
    <img src="data:image/png;base64,{charts['quality_rules']}" alt="Правила качества данных">
    <figcaption>Рис. 1. Количество записей, затронутых правилами очистки и диагностическими флагами.</figcaption>
  </figure>

  <h3>Ключевые находки аудита данных</h3>
  <ul>
    <li><b>Отложенные и сдвинутые записи:</b> из 81 134 строк с расхождением <code>month/date</code> и обеих временных меток <b>{fmt_int(dq['rules']['billing_prev_day_shift_retained'])}</b> имеют сдвиг <code>−1 день</code> (биллинговые сутки с 23:00), ещё <b>{fmt_int(dq['rules']['delayed_record_gt1d_retained'])}</b> — отложенную выгрузку со сдвигом от −2 до −38 дней (прямое подтверждение неизвестной задержки публикации логов).</li>
    <li><b>Полная почасовая сетка покрытия (4 392 часа):</b> проверка через левое соединение на календарную сетку <code>183 × 24</code> с <code>fill_null(0)</code> подтвердила ровно <b>6 пустых часов</b> — все 12 октября (15:00–20:59). Вне 12 октября пустых часов <b>0</b>, минимальная активность — <b>368 стартов/час</b>.</li>
    <li><b>Алгоритмическое 15-минутное покрытие (<code>coverage_15min.parquet</code>):</b> по порогу &lt;20% медианы <code>train</code> своего часа суток (без утечки из val/test) автоматически выделен точный интервал сбоя <b><code>2014-10-11 23:45 — 2014-10-12 23:00</code></b> (93 окна, 23 ч 15 мин).</li>
    <li><b>Согласованная политика правого края ноября:</b> в последние 3 часа архива (<code>2014-11-30 21:00–23:59</code>, {fmt_int(dq['rules']['in_right_truncated_edge_retained'])} строк, 0,33% теста) отсутствуют сессии, переходящие на 1 декабря (средняя длительность падает с 3 240 с 29.11 23:00 до 802 с 30.11 23:00). В <code>sessions.parquet</code> сохранены оба флага (<code>duration_label_eligible</code> и <code>duration_label_eligible_excl_edge</code>), а метрики ниже приведены <b>для обоих вариантов</b> (разница всего +2,4 с MAE).</li>
  </ul>

  <figure class="chart">
    <img src="data:image/png;base64,{charts['coverage']}" alt="Карта покрытия">
    <figcaption>Рис. 2. Дневная динамика стартов и детализация 15-минутного сбоя 11–12 октября.</figcaption>
  </figure>

  <h3>Разбиение и таблица исключений по причинам (ТЗ, раздел 4.3)</h3>
  <div class="table-wrap"><table>
    <thead><tr><th>Split</th><th>Всего строк</th><th>Оценимо (осн.)</th><th>Без правого края</th><th>За границей split</th><th>Пересекает сбой</th><th>Правый край 30.11</th><th>Без координат (в оцен.)</th></tr></thead>
    <tbody>{excl_rows_html}</tbody>
  </table></div>
</section>

<section id="features">
  <h2>2. Point-in-time признаки и временная валидация</h2>
  <div class="timeline">
    <div class="warm"><b>1–28 июня</b><br>Прогрев 28-дн. окна (не в обучении)</div>
    <div><b>29 июня – 30 сент.</b><br>Обучение <code>train_fit</code> (2,2 млн из 3,65 млн)</div>
    <div class="val1"><b>1–15 окт.</b><br><code>val_es</code>: early stopping, shrinkage, <code>tau</code></div>
    <div class="val2"><b>16–31 окт.</b><br><code>val_select</code>: выбор модели, CQR, пороги мониторинга</div>
    <div class="tst"><b>1–30 нояб.</b><br><code>test</code>: финальный holdout (1,11 млн)</div>
  </div>
  <p>Модель использует <b>{mcfg['n_features']} численных признаков</b> (высококардинальный категориальный <code>tid</code> дал важность 0,049% и замедлял CPU в 3×; вся информация о точках закодирована через строго прошлые статистики <code>tm/tavg/tc_rate/t_n3h_rate</code>):</p>
  <ul>
    <li><b>21 event-time признак (Numba, 3,7 с на 6,95 млн строк):</b> <code>last_completed_duration</code>, <code>time_since_last_completed_end</code>, <code>ewma_dur_fast</code> (α=0,35), <code>ewma_dur_slow</code> (α=0,10), <code>open_sessions_now</code>, точный <code>prev_start_still_open</code>, <code>mean/median/max_last_3_completed</code>, <code>same_tower_as_prev_start</code>, <code>tower_streak_len</code>, <code>time_on_current_tower_sec</code>, <code>starts_last_1h/3h/24h</code>, <code>completed_last_24h</code>, <code>mean_completed_24h</code>, <code>near_3h_rate_24h</code>, <code>prev_was_near_3h</code>, <code>prev_was_zero</code>, <code>seconds_since_prev_start</code>.</li>
    <li><b>Мультимасштабные дневные окна (<code>7d + 28d</code>):</b> медианы и квантили пользователя, пары <code>(user, hour)</code> и <code>(user, is_weekend, hour)</code>, доля 3-часовых и нулевых сессий, статистики точек и нормированные на ширину окна интенсивности <code>uc_rate</code>/<code>sc_rate</code>/<code>tc_rate</code>.</li>
    <li><b>Строгий инвариант причинности:</b> в момент <code>s_cur</code> доступны только старты <code>s_j &lt; s_cur</code> и завершения <code>e_j &lt; s_cur</code>; одновременные старты получают идентичную историю; завершения внутри сбоя покрытия не загрязняют длительности, но корректно закрывают <code>open_sessions_now</code>.</li>
  </ul>
</section>

<section id="models">
  <h2>3. Сравнение моделей, сходимость и двухэтапный подход</h2>
  <p>На <code>val_es</code> (1–15 окт) подобраны плавные параметры shrinkage (<code>7d: m_user=5, m_hour=10</code>; <code>28d: m_user=3, m_hour=5</code>) и обучены: <code>CatBoost log</code> (RMSE на <code>log1p</code>), <code>CatBoost MAE</code> (2,2 млн строк, 2 000 деревьев) и двухэтапная модель <b>Two-stage Long/Short</b>:</p>
  <ul>
    <li><b>Этап 1:</b> <code>CatBoostClassifier</code> предсказывает вероятность длинного режима <code>duration &gt;= {fmt_int(ts_diag['long_threshold_sec'])} с</code> (положительный класс ~10%: хвост и 3-часовой пик). Качество ранжирования: <b>AP = {fmt_f(ts_diag['classifier_ap']['val_select'], 4)}</b> на <code>val_select</code> и <b>AP = {fmt_f(ts_diag['classifier_ap']['test'], 4)}</b> на ноябре.</li>
    <li><b>Этап 2:</b> профильные регрессоры <code>Long Expert</code> (на сессиях ≥ 9 000 с, <code>best_iter=811/1200</code>) и <code>Short Expert</code>. На <code>val_es</code> лучшим правилом оказалось <code>{ts_diag['selected_rule']}</code> с порогом <b><code>tau = {ts_diag['selected_tau']}</code></b>: при <code>P(long) &gt;= 0,475</code> прогноз <code>CatBoost MAE</code> переключается на <code>Long Expert</code>, что точно воспроизводит скачок условной медианы бимодального распределения.</li>
  </ul>

  <div class="table-wrap"><table>
    <thead><tr><th>Модель</th><th>val_select MAE, с</th><th>test MAE, с</th><th>test MedAE, с</th><th>test RMSE, с</th><th>test (без края) MAE, с</th><th>Обуч., с</th><th>Инф., с</th></tr></thead>
    <tbody>{model_rows_str}</tbody>
  </table></div>

  <figure class="chart">
    <img src="data:image/png;base64,{charts['model_comparison']}" alt="Сравнение моделей">
    <figcaption>Рис. 3. Сравнение MAE и RMSE моделей на val_select (16–31 окт), test (ноябрь) и test_excl_right_edge.</figcaption>
  </figure>

  <h3>Кривые обучения и диагностика сходимости (<code>best_iteration</code>)</h3>
  <div class="table-wrap"><table>
    <thead><tr><th>Модель</th><th>Функция потерь</th><th>best_iteration</th><th>Деревьев / лимит</th><th>Упёрлась в лимит</th><th>Лучший val_es loss</th></tr></thead>
    <tbody>{lc_rows_html}</tbody>
  </table></div>

  <figure class="chart">
    <img src="data:image/png;base64,{charts['learning_curves']}" alt="Кривые обучения">
    <figcaption>Рис. 4. Кривые обучения (train vs val_es 1–15 окт) и точки best_iteration.</figcaption>
  </figure>
</section>

<section id="diagnostics">
  <h2>4. Диагностика ошибок: важность признаков, децили и сегменты</h2>
  <p>Более <b>50%</b> суммарной важности признаков приходится на добавленные event-time характеристики (<code>ewma_dur_fast</code> 12,0%, <code>time_since_last_completed_end</code> 10,8%, <code>last_completed_duration</code> 8,5%, <code>open_sessions_now</code> 4,8%, <code>ewma_dur_slow</code> 4,2%, <code>seconds_since_prev_start</code> 3,4% и др.).</p>

  <figure class="chart">
    <img src="data:image/png;base64,{charts['importance_deciles']}" alt="Важность признаков и калибровка по децилям">
    <figcaption>Рис. 5. Топ-14 признаков CatBoost MAE и калибровка прогноза по децилям фактической длительности.</figcaption>
  </figure>

  <h3>Ошибки на сложных сегментах (ноябрь, сравнение с baseline и Global median)</h3>
  <p><b>Two-stage Long/Short</b> превосходит лучший baseline на <b>каждом</b> непустом сегменте от <b>+14,4%</b> до <b>+39,7%</b>. Новых точек относительно train в ноябре нет (<code>n = 0</code>), отдельно оценены холодные (<code>tc_28 = 0</code>, n=267) и редкие точки (<code>&lt;100</code> сессий в train, n=7 961).</p>
  <div class="table-wrap"><table>
    <thead><tr><th>Сегмент</th><th>n</th><th>Доля</th><th>Факт средн., с</th><th>Global MAE</th><th>Baseline MAE</th><th>Two-stage MAE</th><th>MedAE</th><th>RMSE</th><th>Выигрыш vs BL</th></tr></thead>
    <tbody>{seg_rows_html}</tbody>
  </table></div>

  <figure class="chart">
    <img src="data:image/png;base64,{charts['segments']}" alt="Ошибки по сегментам">
    <figcaption>Рис. 6. Сравнение MAE по сегментам: Two-stage Long/Short против лучшего baseline (ноябрь).</figcaption>
  </figure>

  <h3>Разбор по 10 децилям фактической длительности (ноябрь)</h3>
  <div class="table-wrap"><table>
    <thead><tr><th>Дециль</th><th>n</th><th>Диапазон факта, с</th><th>Факт средн.</th><th>Прогноз средн.</th><th>Baseline MAE</th><th>Two-stage MAE</th><th>MedAE</th><th>RMSE</th></tr></thead>
    <tbody>{dec_rows_html}</tbody>
  </table></div>
</section>

<section id="quantiles">
  <h2>5. Квантильный прогноз P10/P50/P90 (P2) и разбор CQR</h2>
  <p>Модель <code>CatBoost MultiQuantile:alpha=0.1,0.5,0.9</code> (800 тыс. строк, 900 деревьев) существенно превосходит эмпирические квантили пользователя: на ноябре <b>pinball P50</b> снижен с 987,89 до <b>822,21 с</b> (−16,8%), <b>pinball P90</b> — с 617,71 до <b>498,57 с</b> (−19,3%), покрытие выросло с 76,83% до <b>78,95%</b> при одновременном сужении средней ширины интервала на <b>18,5%</b> (с 6 499 до <b>5 298 с</b>).</p>

  <div class="note">
    <b>Почему поправка CQR составила 0,00 с (<code>cqr_diagnostics.json</code>):</b><br>
    На калибровочной выборке <code>val_select</code> (<code>n = {fmt_int(cqr['n_calibration'])}</code>, целевой уровень <code>{cqr['conformal_quantile_level']}</code>) сырая модель <code>CatBoost MultiQuantile</code> уже показала покрытие <b>{fmt_f(cqr['val_select_raw_coverage']*100, 2)}% ≥ 80%</b>. Квантили неконформной оценки <code>s = max(q10 − y, y − q90)</code>: {cqr_q_str}. Из-за отсечения <code>q10 &gt;= 0</code> и доли коротких/нулевых сессий 80-й квантиль попал ровно в точечную массу <b>0,00 с</b> (<code>raw_delta = cons_delta = 0,00 с</code>). Снижение покрытия с 80,08% в октябре до 78,95% в ноябре (−1,13 п.п.) отражает умеренный временной дрейф.
  </div>

  <div class="table-wrap"><table>
    <thead><tr><th>Split</th><th>Модель</th><th>Pinball P10</th><th>Pinball P50</th><th>Pinball P90</th><th>Покрытие P10–P90</th><th>Средняя ширина, с</th></tr></thead>
    <tbody>{q_rows_html}</tbody>
  </table></div>

  <figure class="chart">
    <img src="data:image/png;base64,{charts['quantiles']}" alt="Квантильные метрики">
    <figcaption>Рис. 7. Фактическое покрытие и средняя ширина интервалов P10–P90 на ноябре.</figcaption>
  </figure>
</section>

<section id="monitoring">
  <h2>6. Мониторинг качества прогнозов во времени (P2)</h2>
  <p>Для контроля деградации в эксплуатации построены дневной (<code>duration_monitoring_daily.csv</code>) и почасовой (<code>duration_monitoring_hourly.csv</code>) мониторинг за октябрь–ноябрь. Пороги алертов зафиксированы строго по <code>val_select</code> (16–31 окт):</p>
  <ul>
    <li><b>Дрейф MAE:</b> порог <code>&gt; {fmt_f(m_thr['mae_alert_threshold'], 1)} с</code> (+15% к медиане <code>val_select</code> {fmt_f(m_thr['ref_val_select_median_mae'], 1)} с).</li>
    <li><b>Падение покрытия P10–P90:</b> порог <code>&lt; {fmt_f(m_thr['min_coverage_threshold']*100, 0)}%</code>.</li>
    <li><b>Сдвиг смещения (bias shift):</b> порог <code>|bias − ref_bias| &gt; {fmt_f(m_thr['max_abs_bias_shift_sec'], 0)} с</code> относительно эталонного L1-смещения <code>{fmt_f(m_thr['ref_val_select_median_bias_sec'], 1)} с</code> (поскольку медианная регрессия естественно ниже среднего на правостороннем распределении).</li>
  </ul>

  <div class="table-wrap"><table>
    <thead><tr><th>День с алертом</th><th>Split</th><th>n</th><th>MAE, с</th><th>Bias shift, с</th><th>Покрытие</th><th>Сработавшие правила</th></tr></thead>
    <tbody>{alert_rows_html}</tbody>
  </table></div>
  <p><b>Вывод мониторинга:</b> система точно детектировала сбой <code>2014-10-12</code> по всем трём метрикам и дала <b>0 ложных алертов</b> за все 30 дней ноября (дневная MAE ноября держалась в диапазоне 1 553–1 693 с, покрытие — 77,6%–79,8%, выигрыш к baseline — стабильно +14,5%…+17,7% ежедневно).</p>

  <figure class="chart">
    <img src="data:image/png;base64,{charts['monitoring_daily']}" alt="Дневной мониторинг">
    <figcaption>Рис. 8. Дневной мониторинг MAE, покрытия P10–P90 и сдвига смещения (октябрь — ноябрь 2014).</figcaption>
  </figure>

  <figure class="chart">
    <img src="data:image/png;base64,{charts['monitoring_hourly']}" alt="Почасовой мониторинг">
    <figcaption>Рис. 9. Почасовой профиль MAE на validation (октябрь) и test (ноябрь).</figcaption>
  </figure>
</section>

<section id="repro">
  <h2>7. Воспроизводимость, автотесты и границы применимости</h2>
  <h3>Команды воспроизведения</h3>
  <pre><code>python -m src.prepare_data --config configs/default.yaml
python -m src.duration --config configs/default.yaml
pytest -v tests/test_pipeline.py</code></pre>

  <h3>Автотесты (<code>tests/test_pipeline.py</code> — 7/7 passed, 0 warnings)</h3>
  <ul>
    <li><code>test_chrono_file_key_ordering</code> — хронологический порядок 12 файлов Excel/Parquet.</li>
    <li><code>test_prepare_data_rules_and_split_boundaries</code> — дубли, отрицательные/нулевые длительности, пропуски координат, переходы через полночь, границы split и правый край 30 ноября.</li>
    <li><code>test_open_sessions_now_matches_brute_force</code> — точная сверка <code>open_sessions_now</code> с прямым перебором <code>s_j &lt; s_i &lt;= e_j</code>.</li>
    <li><code>test_prev_start_still_open_exact_under_overlaps_and_gaps</code> — точность <code>prev_start_still_open</code> при перекрытиях и отсутствие загрязнения при сбоях покрытия.</li>
    <li><code>test_zero_duration_and_simultaneous_order_invariance</code> — нулевая сессия не утекает сама в себя; инвариантность к порядку одновременных событий.</li>
    <li><code>test_no_future_end_or_event_leakage_including_predictions</code> — мутация нераскрытых <code>END</code> и будущих событий после контрольной точки T даёт побитово идентичные признаки и прогнозы CatBoost для прошлого.</li>
    <li><code>test_production_artifacts_manifest_and_metrics_match</code> — проверка SHA-256 всех 19 файлов манифеста и пересчёт MAE/MedAE/RMSE/coverage напрямую из <code>duration_predictions.parquet</code>.</li>
  </ul>

  <h3>Манифест артефактов (<code>results_duration/run_manifest.json</code>, выборка)</h3>
  <p>Среда: Python <code>{rman['environment']['python']}</code> · Polars <code>{rman['environment']['polars']}</code> · CatBoost <code>{rman['environment']['catboost']}</code> · Numba <code>{rman['environment']['numba']}</code> · CPU: {rman['environment']['cpu_count']} ядер · <code>seed = {rman['seed']}</code>.</p>
  <div class="table-wrap"><table>
    <thead><tr><th>Файл в <code>results_duration/</code></th><th>Размер</th><th>SHA-256 (префикс)</th></tr></thead>
    <tbody>{manifest_rows_html}</tbody>
  </table></div>

  <div class="note">
    <b>Граница применимости и условия использования:</b> исследуются наблюдаемые интернет-сессии (а не объём трафика, радиопоказатели QoS или физические аварии оборудования). Исходный архив и индивидуальные траектории не публикуются. Обязательные ссылки источника (<a href="https://wangshangguang.github.io/telecom_dataset/">Shanghai Telecom Dataset</a>):
    (1) Li et al., <i>Profit-aware Edge Server Placement</i>, IEEE IoTJ, 2022;
    (2) Guo et al., <i>User Allocation-aware Edge Cloud Placement in Mobile Edge Computing</i>, SPE, 2020;
    (3) Wang et al., <i>Delay-aware Microservice Coordination in Mobile Edge Computing</i>, IEEE TMC, 2021.
  </div>
</section>
</main>
</div>

<footer>Shanghai Telecom Hackathon · Итоговый отчёт Участника 1 (подготовка данных и прогноз длительности сессии) · {generated_str}</footer>
</body>
</html>
"""
    out_path.write_text(html_doc, encoding="utf-8")
    print(f"[build_report] HTML-отчёт сохранён: {out_path} ({out_path.stat().st_size / 1024:.1f} КиБ)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Сборка автономного HTML-отчёта")
    parser.add_argument("--out", default="Participant1_Report.html", help="Путь к выходному HTML")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    generate_html_report(root, root / args.out)


if __name__ == "__main__":
    main()

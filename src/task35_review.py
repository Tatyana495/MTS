"""Additional holdout diagnostics for tasks 3 and 5, without model selection on test."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def load_group_ids(train_means: pd.DataFrame) -> dict[str, list[int]]:
    """Rank only by train mean; tower ID resolves ties deterministically."""
    ranked = train_means.sort_values(['mean_load', 'tower_id'], ascending=[False, True])
    n = len(ranked)
    return {name: ranked.head(k).tower_id.tolist() for name, k in (
        ('top20', 20), ('top10pct', math.ceil(n * .10)), ('top25pct', math.ceil(n * .25))
    )}


def load_segments(config_path: Path, load_dir: Path, out_dir: Path) -> pd.DataFrame:
    """Join saved forecasts to observed targets and causal persistence baseline."""
    import polars as pl
    from src.prepare_data import load_config

    cfg = load_config(config_path)
    val = pd.Timestamp(cfg['splits']['val_start'], tz=cfg['timezone'])
    test = pd.Timestamp(cfg['splits']['test_start'], tz=cfg['timezone'])
    end = pd.Timestamp(cfg['splits']['end'], tz=cfg['timezone'])
    tl = pl.scan_parquet(load_dir / 'tower_load.parquet').select(
        'tower_id', 'bin_start', 'observation_status', 'mean_concurrent_sessions'
    )
    obs = tl.filter((pl.col('observation_status') == 'observed_nominal') & pl.col('mean_concurrent_sessions').is_finite())
    means = (obs.filter(pl.col('bin_start') < val).group_by('tower_id')
             .agg(pl.col('mean_concurrent_sessions').mean().alias('mean_load')).collect().to_pandas())
    groups = load_group_ids(means)
    ts_dtype = tl.collect_schema()['bin_start']
    prev = obs.select('tower_id', (pl.col('bin_start') + pl.duration(minutes=15)).cast(ts_dtype).alias('as_of_ts'), pl.col('mean_concurrent_sessions').alias('last_obs'))
    tgt = obs.filter((pl.col('bin_start') >= test) & (pl.col('bin_start') < end)).select('tower_id', pl.col('bin_start').alias('target_bin_start'), pl.col('mean_concurrent_sessions').alias('truth'))
    lp = pl.scan_parquet(load_dir / 'load_predictions.parquet').filter((pl.col('as_of_ts') >= test) & (pl.col('as_of_ts') < end))
    rows = []
    for h in (15, 60):
        sub = (lp.filter(pl.col('horizon_min') == h).join(tgt, on=['tower_id', 'target_bin_start'], how='inner')
               .join(prev, on=['tower_id', 'as_of_ts'], how='left')
               .select('tower_id', 'truth', 'predicted_load', pl.col('last_obs').fill_null(pl.col('seasonal_expected')).alias('last'))
               .collect())
        if sub.select((~pl.col('last').is_finite() | ~pl.col('predicted_load').is_finite()).fill_null(True).any()).item():
            raise ValueError('Non-finite predictions in observed holdout')
        masks = {'all': pl.lit(True), 'nonzero': pl.col('truth') > 0}
        for name, ids in groups.items():
            m = pl.col('tower_id').is_in(ids)
            masks[name] = m
            masks[name + '_nonzero'] = m & (pl.col('truth') > 0)
        for name, mask in masks.items():
            part = sub.filter(mask)
            for model, col in [('last', 'last'), ('selected', 'predicted_load')]:
                diff = pl.col(col).cast(pl.Float64) - pl.col('truth').cast(pl.Float64)
                n, nt, mae, rmse, bias, total, sae = part.select(
                    pl.len(), pl.col('tower_id').n_unique(), diff.abs().mean().alias('mae'),
                    (diff.pow(2).mean().sqrt()).alias('rmse'), diff.mean().alias('bias'),
                    pl.col('truth').cast(pl.Float64).sum().alias('total'), diff.abs().sum().alias('sae')
                ).row(0)
                rows.append(dict(horizon_min=h, segment=name, model=model, n=n, n_towers=nt,
                                 MAE=mae, RMSE=rmse, WAPE=sae/total if total else None, bias=bias))
        del sub
    result = pd.DataFrame(rows)
    result.to_csv(out_dir / 'segment_analysis.csv', index=False)
    return result


def lead_distribution(eligible: np.ndarray, hits: np.ndarray, lead_min: np.ndarray, horizon_bins: int = 4) -> pd.DataFrame:
    """One event per true alert; shares use ALL evaluable episodes."""
    eligible, hits, lead_min = map(np.asarray, (eligible, hits, lead_min))
    n = len(np.unique(eligible))
    if len(hits) != len(lead_min) or len(np.unique(hits)) != len(hits) or not np.isin(hits, eligible).all():
        raise ValueError('Invalid event matching')
    leads = np.arange(horizon_bins) * 15
    if not np.isin(lead_min, leads).all():
        raise ValueError('Unexpected lead time')
    rows = [{'lead_min': str(k), 'n': int((lead_min == k).sum())} for k in leads]
    rows.append({'lead_min': 'missed', 'n': n - len(hits)})
    for r in rows:
        r['share_all'] = r['n'] / n if n else np.nan
    return pd.DataFrame(rows)


def regression_buckets(y: np.ndarray, predictions: dict[str, np.ndarray]) -> pd.DataFrame:
    """Same complete episodes for all regressors, including absolute-error contribution."""
    y = np.asarray(y, dtype=float)
    if not np.isfinite(y).all() or (y < 0).any():
        raise ValueError('Invalid remaining duration')
    masks = [('0-45m', y <= 45), ('46-120m', (y > 45) & (y <= 120)),
             ('121-360m', (y > 120) & (y <= 360)), ('361-1440m', (y > 360) & (y <= 1440)), ('>1440m', y > 1440)]
    rows = []
    for name, pred in predictions.items():
        p = np.asarray(pred, dtype=float)
        if p.shape != y.shape or not np.isfinite(p).all():
            raise ValueError(f'Invalid prediction array: {name}')
        error = p-y
        total = np.abs(error).sum()
        for bucket, mask in masks:
            n = int(mask.sum())
            d = error[mask]
            rows.append(dict(model=name, bucket=bucket, n=n, share_episodes=n/len(y) if len(y) else np.nan,
                mean_y=y[mask].mean() if n else np.nan, mean_p=p[mask].mean() if n else np.nan,
                MAE=np.abs(d).mean() if n else np.nan, MedAE=np.median(np.abs(d)) if n else np.nan,
                P90_AE=np.quantile(np.abs(d), .9) if n else np.nan, bias=d.mean() if n else np.nan,
                share_absolute_error=np.abs(d).sum()/total if total else np.nan))
    return pd.DataFrame(rows)


def downtime_extended(config_path: Path, load_dir: Path, downtime_dir: Path, out_dir: Path) -> None:
    """Replay evaluation from saved alerts; reproduce the train-only KM/median baselines."""
    import polars as pl
    from src.prepare_data import load_config
    from src.downtime_data import read_grid, episodes, examples, profile
    from src.downtime_scores import time_baselines, group_id

    cfg = load_config(config_path)
    dc = cfg['downtime']
    sp, tz = cfg['splits'], cfg['timezone']
    grid = pd.date_range(sp['train_start'], sp['end'], freq='15min', tz=tz)
    cut, test = [grid.get_loc(pd.Timestamp(sp[k], tz=tz)) for k in ('val_start', 'test_start')]
    lo = dc['warmup_days'] * 96
    h, length = dc['horizon_bins'], dc['long_bins']
    ids, y, a = read_grid(load_dir / 'tower_load.parquet', grid[:-1])
    ev = episodes(a)
    weekday = grid.dayofweek.to_numpy(dtype='i')
    predictions = pl.read_parquet(downtime_dir / 'downtime_predictions.parquet', columns=['tower_id','as_of_ts','scenario','alert','predicted_remaining_min'])
    def align(d, scenario, column):
        q = pl.DataFrame({'tower_id': ids[d.j.to_numpy()], 'as_of_ts': pl.Series('as_of_ts', grid.take(d.t.to_numpy())).cast(predictions.schema['as_of_ts'])})
        p = predictions.filter(pl.col('scenario') == scenario).select('tower_id','as_of_ts',column)
        joined = q.join(p, on=['tower_id','as_of_ts'], how='left', validate='1:1', maintain_order='left')
        if joined[column].null_count():
            # Remaining values may be null for early, but this column is only requested for post15.
            raise ValueError(f'Missing saved {column} for {scenario}')
        return joined[column].to_numpy()
    early = examples(a, ev, test, a.shape[1], 'early', h, length)
    positive = early.label.to_numpy() == 1
    hit = positive & align(early, 'early', 'alert')
    hits = early.event.to_numpy()[hit]
    lead = (ev.s[hits] - early.t.to_numpy()[hit]) * 15
    lead_distribution(early.event.to_numpy()[positive], hits, lead, h).to_csv(out_dir / 'lead_distribution.csv', index=False)
    del early
    # Same reference windows and group features as src.downtime.train / evaluate.
    train = examples(a, ev, lo, cut, 'post15', h, length)
    def group_features(d, stop):
        rate, _, _ = profile(y, a, stop, weekday)
        return pd.DataFrame({'activity': rate[d.j.to_numpy()], 'hour': (d.t.to_numpy() // 4) % 24}, dtype='float32')
    base = time_baselines(group_features(train, lo), train)
    del train
    post = examples(a, ev, test, a.shape[1], 'post15', h, length)
    comp = post.complete.to_numpy()
    actual = post.remaining.to_numpy()[comp]
    groups = group_id(group_features(post, cut))
    manifest = json.loads((downtime_dir / 'run_manifest.json').read_text(encoding='utf-8'))
    selected = manifest['selection']['post15']['regressor']
    all_pred = {name: values[groups][comp] for name, values in base.items()}
    all_pred[selected] = align(post, 'post15', 'predicted_remaining_min')[comp]
    regression_buckets(actual, all_pred).to_csv(out_dir / 'regression_comparison.csv', index=False)


def budget_plot(budget: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), layout='constrained', sharex='col')
    for col, sc in enumerate(('early', 'post15')):
        sub = budget[(budget.scenario == sc) & (budget.policy == 'online_causal')].sort_values('budget_per_day')
        for row, metric in enumerate(('precision', 'recall')):
            ax = axes[row,col]
            ax.plot(sub.budget_per_day, sub[metric]*100, marker='o')
            ax.set_title(f'{sc}: {metric}')
            ax.set_ylabel('%')
            ax.set_xticks(sub.budget_per_day)
            ax.grid(alpha=.2)
            for x, v in zip(sub.budget_per_day, sub[metric]*100):
                ax.annotate(f'{v:.2f}%', (x,v), xytext=(0,6), textcoords='offset points', ha='center', fontsize=8)
        axes[1,col].set_xlabel('Номинальный бюджет предупреждений в сутки')
    fig.savefig(path, dpi=155)
    plt.close(fig)


def resource_report(manifest: dict) -> str:
    def fmt(key, scale=1, unit='с'):
        v = manifest.get(key)
        return 'не измерено' if v is None else f'{v/scale:.2f} {unit}'
    lines = ['# Ресурсы расчёта нагрузки', '', 'По манифесту опубликованного запуска модуля; без подготовки исходного архива и публикации отчётов.', '',
        '| Показатель | Значение |', '|---|---:|',
        f'| Полное время | {fmt("seconds")} |', f'| Подготовка внутри модуля | {fmt("preparation_seconds")} |',
        f'| RSS на завершении | {fmt("rss_at_finish_mb",1024,"ГиБ")} |',
        f'| Пиковый RSS по периодическим замерам | {fmt("rss_sampled_peak_mb",1024,"ГиБ")} |']
    for key, title in [('fit_wall_seconds','Обучение с подготовкой признаков и сохранением'), ('model_fit_seconds','Суммарное время fit моделей (без сохранения)'), ('evaluation_wall_seconds','Оценка и экспорт')]:
        lines.append(f'| {title} | {fmt(key)} |')
    features = manifest.get('feature_seconds', {})
    if features:
        lines.append(f'| Подготовка признаков при оценке (сумма) | {sum(features.values()):.2f} с |')
    if 'evaluation_predict_seconds' in manifest:
        lines.append(f'| Сумма времени прогнозирования всех методов при оценке | {manifest["evaluation_predict_seconds"]:.2f} с |')
    lines += ['', 'RSS измеряется для текущего процесса, а не для всей системы. Периодическое измерение может пропустить короткий пик. Время подготовки признаков и прогнозирования входит в оценку; строки таблицы не следует суммировать.']
    if manifest.get('environment'):
        env = manifest['environment']
        lines += ['', f'Окружение: Python {env.get("python", "?")}; {env.get("platform", "?")}; CPU {env.get("processor", "?")}; логических CPU: {env.get("logical_cpus", "?")}; потоков CatBoost: {env.get("catboost_threads", "?")}.']
    return '\n'.join(lines)+'\n'

"""Единая точка входа командного пайплайна Shanghai Telecom Hackathon (части 1–5).

Запуск:
    python -m src.pipeline --config configs/default.yaml
    python -m src.pipeline --config configs/load_smoke.yaml --sessions data/sample_sessions.parquet --out-dir results_smoke
    python -m src.pipeline --config configs/default.yaml --tasks duration,next_tower
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from src.downtime import run_downtime
from src.duration import run_duration, upsert_metrics_csv
from src.load import run_load
from src.prepare_data import load_config, run_prepare_data

ALL_TASKS = ("duration", "next_tower", "load", "clustering", "anomalies", "downtime")


def _parse_tasks(tasks: str | list[str] | tuple[str, ...] | None) -> list[str]:
    if tasks is None or tasks == "all":
        return list(ALL_TASKS)
    if isinstance(tasks, str):
        items = [t.strip() for t in tasks.split(",") if t.strip()]
    else:
        items = [str(t).strip() for t in tasks if str(t).strip()]
    unknown = [t for t in items if t not in ALL_TASKS]
    if unknown:
        raise ValueError(f"Unknown tasks: {unknown}. Allowed: {list(ALL_TASKS)}")
    return items


def _run_isolated_module(
    module_name: str,
    cfg: dict[str, Any],
    root: Path,
    sessions: Path,
    target_dir: Path,
) -> Path:
    """Run a team module in a subprocess with an isolated metrics_csv path so
    downstream updates never mutate results_duration/metrics.csv."""
    target_dir.mkdir(exist_ok=True, parents=True)
    csv_path = target_dir / "metrics.csv"
    local_cfg = {**cfg, "paths": {**cfg["paths"], "metrics_csv": str(csv_path)}}
    effective_cfg = target_dir / "effective.yaml"
    effective_cfg.write_text(yaml.safe_dump(local_cfg, allow_unicode=True), encoding="utf-8")
    subprocess.run(
        [
            sys.executable,
            "-m",
            f"src.{module_name}",
            "--config",
            str(effective_cfg),
            "--sessions",
            str(sessions),
            "--out-dir",
            str(target_dir),
        ],
        cwd=root,
        check=True,
    )
    return csv_path


def run_pipeline(
    config_path: str | Path,
    prepare_if_missing: bool = True,
    force_prepare: bool = False,
    sessions_override: Path | None = None,
    out_dir_override: Path | None = None,
    tasks: str | list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    config_path = Path(config_path).resolve()
    root = config_path.parents[1]
    cfg = load_config(config_path)
    selected_tasks = _parse_tasks(tasks)

    sample = sessions_override is not None
    smoke = config_path == (root / "configs/load_smoke.yaml").resolve()
    separate = sample or smoke or out_dir_override is not None
    work = Path(
        out_dir_override or root / ("results_smoke" if sample or smoke else "results_team")
    ).resolve()
    if separate:
        work.mkdir(exist_ok=True, parents=True)

    data_dir = root / cfg["paths"]["data_dir"]
    sessions = Path(sessions_override or data_dir / "sessions.parquet").resolve()
    prepare = force_prepare or (
        prepare_if_missing and not sample and not sessions.exists()
    )
    if prepare:
        print("[pipeline] Этап 0: подготовка общих таблиц (src.prepare_data)...", flush=True)
        run_prepare_data(config_path, base_dir=root)
    else:
        print(f"[pipeline] Используем готовые данные: {sessions}", flush=True)

    result: dict[str, Any] = {
        "prepare_data": prepare,
        "tasks_executed": [],
        "pending_modules": [],
    }
    metric_sources: list[tuple[Path, str | None]] = []

    # Часть 1: прогноз длительности сессии
    if "duration" in selected_tasks:
        print("[pipeline] Часть 1: прогноз длительности сессии (src.duration)...", flush=True)
        dur = run_duration(
            config_path,
            base_dir=root,
            sessions_override=sessions if sample else None,
            out_dir_override=work / "duration" if separate else None,
        )
        result["duration_selected_model"] = dur["selected_model"]
        result["tasks_executed"].append("duration")
        dur_csv = (
            work / "duration" / "metrics.csv"
            if separate
            else root / cfg["paths"]["metrics_csv"]
        )
        metric_sources.append((dur_csv, "session_duration"))

    # Часть 2: прогноз следующей базовой станции
    if "next_tower" in selected_tasks:
        print("[pipeline] Часть 2: прогноз следующей точки подключения (src.next_tower)...", flush=True)
        nt_dir = (
            work / "next_tower"
            if separate
            else root / cfg["paths"].get("next_tower_out_dir", "results_next_tower")
        )
        nt_csv = _run_isolated_module("next_tower", cfg, root, sessions, nt_dir)
        from src.next_tower import verify_next_tower_artifacts

        issues_nt = verify_next_tower_artifacts(str(nt_dir))
        if issues_nt:
            print(f"[pipeline] next_tower: предупреждения автосверки: {issues_nt}", flush=True)
        result["next_tower_issues"] = issues_nt
        result["tasks_executed"].append("next_tower")
        metric_sources.append((nt_csv, "next_tower"))

    # Часть 3: оценка и прогнозирование нагрузки базовых станций
    load_dir = (
        work / "load"
        if separate
        else root / cfg["paths"].get("load_out_dir", "results_load")
    )
    if "load" in selected_tasks:
        print("[pipeline] Часть 3: нагрузка базовых станций (src.load)...", flush=True)
        load_res = run_load(
            config_path, sessions if sample else None, load_dir if separate else None
        )
        result["load_selected"] = load_res["selected"]
        result["tasks_executed"].append("load")
        metric_sources.append((load_dir / "metrics.csv", "load"))

    # Часть 4a: кластеризация профилей пользователей
    if "clustering" in selected_tasks:
        print("[pipeline] Часть 4a: кластеризация пользователей (src.clustering)...", flush=True)
        cl_dir = (
            work / "clustering"
            if separate
            else root / cfg["paths"].get("clustering_out_dir", "results_clustering")
        )
        cl_csv = _run_isolated_module("clustering", cfg, root, sessions, cl_dir)
        from src.clustering import verify_clustering_artifacts

        issues_cl = verify_clustering_artifacts(str(cl_dir), cfg_path=str(config_path))
        if issues_cl:
            print(f"[pipeline] clustering: предупреждения автосверки: {issues_cl}", flush=True)
        result["clustering_issues"] = issues_cl
        result["tasks_executed"].append("clustering")
        metric_sources.append((cl_csv, "clustering"))

    # Часть 4b: обнаружение аномалий в перемещениях
    if "anomalies" in selected_tasks:
        print("[pipeline] Часть 4b: обнаружение аномальных перемещений (src.anomalies)...", flush=True)
        an_dir = (
            work / "anomalies"
            if separate
            else root / cfg["paths"].get("anomalies_out_dir", "results_anomalies")
        )
        an_csv = _run_isolated_module("anomalies", cfg, root, sessions, an_dir)
        result["tasks_executed"].append("anomalies")
        metric_sources.append((an_csv, "anomalies"))

    # Часть 5: анализ и прогнозирование простоев базовых станций
    if "downtime" in selected_tasks:
        print("[pipeline] Часть 5: простои и предупреждения (src.downtime)...", flush=True)
        if not (load_dir / "tower_load.parquet").exists():
            raise FileNotFoundError(
                f"Для src.downtime требуется {load_dir / 'tower_load.parquet'}. "
                "Сначала выполните этап load."
            )
        down_dir = (
            work / "downtime"
            if separate
            else root / cfg["paths"].get("downtime_out_dir", "results_downtime")
        )
        down_res = run_downtime(
            config_path, load_dir if separate else None, down_dir if separate else None
        )
        result["downtime"] = down_res["selection"]
        result["tasks_executed"].append("downtime")
        metric_sources.append((down_dir / "metrics.csv", "downtime"))

    # Сводный metrics.csv без перезаписи results_duration/metrics.csv
    master = work / "metrics.csv" if separate else root / "metrics.csv"
    for path, expected_task in metric_sources:
        if not path.exists():
            continue
        df = pl.read_csv(path, infer_schema_length=None)
        for task in df["task"].unique().to_list():
            if expected_task is not None and task != expected_task:
                continue
            upsert_metrics_csv(df.filter(pl.col("task") == task), master, task)

    result["master_metrics_csv"] = str(master)
    if not separate and config_path == (root / "configs/default.yaml").resolve():
        from src.sync_reports import sync_reports

        if any(result.get(f"{t}_issues") for t in selected_tasks):
            raise ValueError("Автосверка не пройдена. Публикация отчётов отменена.")
        result["reports_synced"] = sync_reports(root, result["tasks_executed"])
    print(f"[pipeline] Завершено: {result['tasks_executed']}. Сводные метрики: {master}", flush=True)
    return result


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description="Единый пайплайн Shanghai Telecom Hackathon (части 1–5)"
    )
    p.add_argument("--config", default="configs/default.yaml", help="Путь к YAML-конфигу")
    p.add_argument("--prepare", action="store_true", help="Принудительно пересчитать prepare_data")
    p.add_argument("--sessions", type=Path, default=None, help="Альтернативный sessions.parquet (smoke-тест)")
    p.add_argument("--out-dir", type=Path, default=None, help="Изолированный каталог результатов")
    p.add_argument(
        "--tasks",
        default="all",
        help=f"Список этапов через запятую или 'all' ({','.join(ALL_TASKS)})",
    )
    args = p.parse_args(argv)
    run_pipeline(
        args.config,
        force_prepare=args.prepare,
        sessions_override=args.sessions,
        out_dir_override=args.out_dir,
        tasks=args.tasks,
    )


if __name__ == "__main__":
    main()

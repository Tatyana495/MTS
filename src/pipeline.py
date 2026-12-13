"""Командный запуск. Запускать из корня MTS."""

import argparse
import subprocess
import sys
from pathlib import Path

import polars as pl
import yaml

from src.downtime import run_downtime
from src.duration import run_duration, upsert_metrics_csv
from src.load import run_load
from src.prepare_data import load_config, run_prepare_data


def run_pipeline(
    config_path,
    prepare_if_missing=True,
    force_prepare=False,
    sessions_override=None,
    out_dir_override=None,
):
    config_path = Path(config_path).resolve()
    root = config_path.parents[1]
    cfg = load_config(config_path)
    sample = sessions_override is not None
    separate = sample or out_dir_override is not None
    work = Path(
        out_dir_override or root / ("results_smoke" if sample else "results_team")
    ).resolve()
    work.mkdir(exist_ok=True, parents=True)
    data = root / cfg["paths"]["data_dir"]
    sessions = Path(sessions_override or data / "sessions.parquet").resolve()
    prepare = force_prepare or (
        prepare_if_missing and not sample and not sessions.exists()
    )
    if prepare:
        run_prepare_data(config_path, base_dir=root)
    dur = run_duration(
        config_path,
        base_dir=root,
        sessions_override=sessions if sample else None,
        out_dir_override=work / "duration" if separate else None,
    )
    load_dir = work / "load" if separate else root / "results_load"
    load = run_load(
        config_path, sessions if sample else None, load_dir if separate else None
    )
    down_dir = work / "downtime" if separate else root / "results_downtime"
    down = run_downtime(
        config_path, load_dir if separate else None, down_dir if separate else None
    )
    # Isolate each module's CSV so downstream updates never invalidate duration hashes.
    master = work / "metrics.csv" if separate else root / "metrics.csv"
    paths = [
        work / "duration" / "metrics.csv"
        if separate
        else root / cfg["paths"]["metrics_csv"],
        load_dir / "metrics.csv",
        down_dir / "metrics.csv",
    ]
    missing = []
    for name in ("next_tower", "clustering", "anomalies"):
        if not (root / "src" / f"{name}.py").exists():
            missing.append(name)
            continue
        target = work / name
        target.mkdir(exist_ok=True)
        csv = target / "metrics.csv"
        local = {**cfg, "paths": {**cfg["paths"], "metrics_csv": str(csv)}}
        source = target / "effective.yaml"
        source.write_text(yaml.safe_dump(local, allow_unicode=True), encoding="utf8")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "src." + name,
                "--config",
                str(source),
                "--sessions",
                str(sessions),
                "--out-dir",
                str(target),
            ],
            cwd=root,
            check=True,
        )
        paths.append(csv)
    for path in paths:
        df = pl.read_csv(path, infer_schema_length=None)
        for task in df["task"].unique():
            if path == paths[0] and task != "session_duration":
                continue
            upsert_metrics_csv(df.filter(pl.col("task") == task), master, task)
    print("Общие метрики", master, "Отсутствуют модули", missing, flush=True)
    return {
        "prepare_data": prepare,
        "duration_selected_model": dur["selected_model"],
        "load_selected": load["selected"],
        "downtime": down["selection"],
        "pending_modules": missing,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--sessions", type=Path)
    p.add_argument("--out-dir", type=Path)
    args = p.parse_args()
    run_pipeline(
        args.config,
        force_prepare=args.prepare,
        sessions_override=args.sessions,
        out_dir_override=args.out_dir,
    )

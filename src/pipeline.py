"""Общая точка входа пайплайна Shanghai Telecom Hackathon (ТЗ, раздел 7).

Запуск:
    python -m src.pipeline --config configs/default.yaml
    python -m src.pipeline --config configs/default.yaml --sessions data/sample_sessions.parquet --out-dir results_smoke
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from src.duration import run_duration
from src.prepare_data import load_config, run_prepare_data


PENDING_TEAM_MODULES = [
    ("next_tower", "Участник 2 · Прогноз следующей точки подключения"),
    ("load", "Участник 3 · Нагрузка на точку по 15-минутным окнам"),
    ("anomalies", "Участник 4 · Обнаружение аномальных перемещений"),
    ("downtime", "Участник 5 · Длительная неактивность и предупреждения"),
]


def run_pipeline(
    config_path: str | Path,
    prepare_if_missing: bool = True,
    force_prepare: bool = False,
    sessions_override: Path | None = None,
    out_dir_override: Path | None = None,
) -> dict[str, Any]:
    cfg_path = Path(config_path)
    cfg = load_config(cfg_path)
    root = cfg_path.resolve().parent.parent
    sessions_path = (
        sessions_override
        if sessions_override is not None
        else (root / cfg["paths"]["data_dir"] / "sessions.parquet")
    )

    prep_res: dict[str, Any] | None = None
    if force_prepare or (prepare_if_missing and sessions_override is None and not sessions_path.exists()):
        print("[pipeline] Этап 1/2: подготовка данных (src.prepare_data)...", flush=True)
        prep_res = run_prepare_data(cfg_path, base_dir=root)
    else:
        print(f"[pipeline] Этап 1/2: используем готовый файл {sessions_path}", flush=True)

    print("[pipeline] Этап 2/2: прогноз длительности сессии (src.duration)...", flush=True)
    dur_res = run_duration(
        cfg_path,
        base_dir=root,
        sessions_override=sessions_override,
        out_dir_override=out_dir_override,
    )

    # --- Участник 2: следующая точка подключения ---
    try:
        from .next_tower import run as run_next_tower, verify_next_tower_artifacts
        nt_out_dir = (str(out_dir_override / "next_tower")
                      if out_dir_override is not None
                      else str(cfg.get("paths", {}).get("out_dir", "results_next_tower")))
        man_nt = run_next_tower(config_path=str(cfg_path),
                                sessions_path=str(sessions_path),
                                out_dir=nt_out_dir)
        issues_nt = verify_next_tower_artifacts(nt_out_dir)
        print("[pipeline] next_tower: OK, выбрана модель:", man_nt["chosen_model"])
        if issues_nt:
            print("[pipeline] next_tower: предупреждения автосверки:", issues_nt)
    except Exception as e:
        print("[pipeline] next_tower: SKIPPED/FAILED:", e)


    # --- Участник 4: Кластеризация ---
    try:
        from .clustering import run_clustering, verify_clustering_artifacts
        cl_out_dir = (
            str(out_dir_override / "clustering")
            if out_dir_override is not None
            else str(cfg.get("paths", {}).get("clustering_out_dir", "results_clustering"))
        )
        man_cl = run_clustering(
            config_path=str(cfg_path),
            sessions_path=str(sessions_path),
            out_dir=cl_out_dir,
        )
        issues_cl = verify_clustering_artifacts(cl_out_dir, cfg_path=str(cfg_path))
        print(f"[pipeline] clustering: OK, BEST_K={man_cl['best_k']}, "
              f"кластеризовано={man_cl['n_clustered']}, "
              f"исключено={man_cl['n_excluded']}")
        if issues_cl:
            print("[pipeline] clustering: предупреждения:", issues_cl)
    except Exception as e:
        print("[pipeline] clustering: SKIPPED/FAILED:", e)


    # --- Участник 4: Аномалии ---
    try:
        from .anomalies import run as run_anomalies
        an_out_dir = (
            str(out_dir_override / "anomalies")
            if out_dir_override is not None
            else str(cfg.get("paths", {}).get("anomalies_out_dir", "results_anomalies"))
        )
        man_an = run_anomalies(
            config_path=str(cfg_path),
            sessions_path=str(sessions_path),
            out_dir=an_out_dir,
        )
        print(f"[pipeline] anomalies: OK, "
              f"baseline alert rate={man_an['alert_rate_rule_test']:.4f}, "
              f"IF alert rate={man_an['alert_rate_if_test']:.4f}, "
              f"пересечение={man_an['n_both_test']:,}")
    except Exception as e:
        print("[pipeline] anomalies: SKIPPED/FAILED:", e)

    print("[pipeline] Статус модулей других участников (вне границ части 1 ТЗ):", flush=True)
    # ... (остаток функции без изменений)

    print("[pipeline] Статус модулей других участников (вне границ части 1 ТЗ):", flush=True)
    for mod_name, desc in PENDING_TEAM_MODULES:
        mod_file = root / "src" / f"{mod_name}.py"
        status = "найден (не подключён в части 1)" if mod_file.exists() else "ожидается от команды"
        print(f"  - src/{mod_name}.py ({desc}): {status}", flush=True)

    return {
        "prepare_data": prep_res is not None,
        "duration_selected_model": dur_res["selected_model"],
        "pending_modules": [m for m, _ in PENDING_TEAM_MODULES],
    }



def main() -> None:
    parser = argparse.ArgumentParser(description="Общий запуск пайплайна Shanghai Telecom Hackathon (часть 1)")
    parser.add_argument("--config", default="configs/default.yaml", help="Путь к YAML-конфигу")
    parser.add_argument("--prepare", action="store_true", help="Принудительно пересчитать prepare_data")
    parser.add_argument("--sessions", default=None, help="Путь к альтернативному sessions.parquet (smoke-test)")
    parser.add_argument("--out-dir", default=None, help="Отдельный каталог результатов")
    args = parser.parse_args()
    run_pipeline(
        args.config,
        force_prepare=args.prepare,
        sessions_override=Path(args.sessions) if args.sessions else None,
        out_dir_override=Path(args.out_dir) if args.out_dir else None,
    )


if __name__ == "__main__":
    main()

"""Publish a validated snapshot of the standard experiment, never the raw data."""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from src.prepare_data import load_config

# Only outputs produced by the modules themselves. Diagnostics go to staging.
OUTPUTS = {
    "load": ("metrics.csv", "run_manifest.json", "heatmap.png", "forecast.png"),
    "clustering": ("metrics.csv", "run_manifest.json", "cluster_profiles.csv"),
    "anomalies": ("metrics.csv", "run_manifest.json"),
    "downtime": ("metrics.csv", "run_manifest.json", "performance.png", "risk_map.html"),
}
DIAGNOSTICS = {
    "load": ("regime_analysis.csv", "regime_comparison.png", "segment_analysis.csv", "resource_usage.md"),
    "downtime": ("budget_analysis.csv", "regression_error_buckets.csv", "lead_distribution.csv", "regression_comparison.csv", "budget_precision_recall.png"),
}
BEGIN = "<!-- metrics:begin -->"
END = "<!-- metrics:end -->"


def summary(readme: str, report: str) -> str:
    """Replace only the marked summary table, preserving hand-written sections."""
    if readme.count(BEGIN) != 1 or readme.count(END) != 1:
        raise ValueError("README.md: отсутствуют или дублируются границы таблицы метрик")
    before, rest = readme.split(BEGIN)
    _, after = rest.split(END)
    table = report[report.index("| Часть |"):].split("\n\n", 1)[0]
    return before + BEGIN + "\n" + table + "\n" + END + after


def _stage_summary(source: Path, target: Path, text: str) -> None:
    """Keep the checkout's line endings, including on a no-op rebuild."""
    original = source.read_bytes() if source.is_file() else b""
    normalized = original.replace(b"\r\n", b"\n")
    content = text.encode("utf-8")
    if normalized == content:
        target.write_bytes(original)
        return
    if b"\r\n" in original and b"\n" not in original.replace(b"\r\n", b""):
        content = content.replace(b"\n", b"\r\n")
    target.write_bytes(content)


def _publish(root: Path, stage: Path, files: list[Path]) -> None:
    # Stage on the same filesystem. Keep backups until the last replace succeeds.
    backups = stage / "backup"
    updated = []
    try:
        for rel in files:
            dest, new = root / rel, stage / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                if dest.read_bytes() == new.read_bytes():
                    continue
                backup = backups / rel
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dest, backup)
            os.replace(new, dest)
            updated.append(rel)
    except Exception:
        for rel in reversed(updated):
            backup = backups / rel
            if backup.exists():
                os.replace(backup, root / rel)
            else:
                (root / rel).unlink()
        raise


def sync_reports(root: Path, tasks=None) -> list[str]:
    """Use completed pipeline tasks, or discover existing result folders for a manual rebuild."""
    from src.build_final_metrics import REQUIRED, render_markdown, validate_and_collect

    root = root.resolve()
    config = root / "configs/default.yaml"
    paths = load_config(config)["paths"]
    sources = {t: root / paths[f"{t}_out_dir"] for t in OUTPUTS}
    selected = [t for t, p in sources.items() if (p.exists() if tasks is None else t in tasks)]
    with TemporaryDirectory(dir=root, prefix=".sync-") as tmp:
        stage = Path(tmp)
        publish = []
        for task in selected:
            dest = stage / "reports" / task
            dest.mkdir(parents=True)
            for name in OUTPUTS[task]:
                source = sources[task] / name
                if not source.is_file() or not source.stat().st_size:
                    raise FileNotFoundError(f"Неполный результат {task}: {source}")
                shutil.copyfile(source, dest / name)
            if task == "load":
                from src.load_diagnostics import run_load_diagnostics
                run_load_diagnostics(config, sources["load"], dest)
            if task == "downtime":
                from src.downtime_diagnostics import run_downtime_diagnostics
                run_downtime_diagnostics(config, sources["load"], sources["downtime"], dest)
            for name in (*OUTPUTS[task], *DIAGNOSTICS.get(task, ())):
                file = dest / name
                if not file.is_file() or not file.stat().st_size:
                    raise FileNotFoundError(f"Не сформирован отчёт: {task}/{name}")
                publish.append(file.relative_to(stage))

        # Only untouched tasks may use their previously published snapshot.
        for name in REQUIRED:
            rel = Path(name)
            if rel.parts[0] == "reports" and rel.parts[1] in selected:
                continue
            (stage / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / rel, stage / rel)

        report = render_markdown(validate_and_collect(stage))
        md = Path("reports/FINAL_METRICS.md")
        readme = Path("README.md")
        _stage_summary(root / md, stage / md, report)
        original = (root / readme).read_text(encoding="utf-8")
        _stage_summary(root / readme, stage / readme, summary(original, report))
        _publish(root, stage, publish + [md, readme])
    print("[reports] Обновлены FINAL_METRICS.md и README.md. Источники из results_*:",
          ", ".join(selected) or "только части 1 и 2")
    return selected


def after_module(task: str, args) -> None:
    """Only standard standalone CLI runs publish. Pipeline subprocesses use --out-dir."""
    config = Path(args.config).resolve()
    if config != (Path.cwd() / "configs/default.yaml").resolve():
        return
    if any(getattr(args, key, None) is not None for key in ("sessions", "out_dir", "load_dir")):
        return
    sync_reports(config.parents[1], [task])

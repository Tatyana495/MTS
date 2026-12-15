"""Автоматические проверки целостности репозитория для CI и локального контроля.

Проверяет:
1. Валидность формата всех *.ipynb (nbformat) и отсутствие сохранённых ошибок в outputs.
2. Доступность всех локальных относительных ссылок в Markdown-файлах репозитория.
3. Валидность YAML-конфигураций в configs/*.yaml.
4. Отсутствие нежелательных временных/крупных/бинарных файлов среди отслеживаемых в Git.
5. Согласованность опубликованных метрик и актуальность reports/FINAL_METRICS.md.

Запуск:
    python -m src.ci_checks
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

import nbformat

from src.build_final_metrics import main as check_final_metrics_main
from src.prepare_data import load_config

MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
FORBIDDEN_TRACKED_SUFFIXES = (
    ".parquet",
    ".cbm",
    ".pkl",
    ".zip",
    ".tar.gz",
    ".tmp",
    ".log",
    ".pid",
    ".pem",
    ".key",
)
FORBIDDEN_TRACKED_NAMES = (".env", "Participant1_Report.html", "FINAL_AUDIT_REPORT.html", "STRICT_AUDIT_REPORT.html")


def check_notebooks(root: Path) -> list[str]:
    errors: list[str] = []
    nbs = sorted(root.glob("*.ipynb"))
    if not nbs:
        return ["Не найдено ни одного .ipynb в корне репозитория"]
    for nb_path in nbs:
        try:
            raw = json.loads(nb_path.read_text(encoding="utf-8"))
            nb = nbformat.from_dict(raw)
            nbformat.validate(nb)
        except Exception as exc:
            errors.append(f"{nb_path.name}: ошибка формата nbformat ({exc})")
            continue
        for idx, cell in enumerate(nb.cells):
            src = cell.get("source", "")
            for bad_prefix in ("C:\\Users\\", "C:/Users/", "/Users/", "/home/"):
                if bad_prefix in src:
                    errors.append(f"{nb_path.name} cell[{idx}]: обнаружен персональный абсолютный путь ({bad_prefix})")
            if cell.get("cell_type") == "code":
                for out in cell.get("outputs", []):
                    if out.get("output_type") == "error":
                        errors.append(
                            f"{nb_path.name} cell[{idx}]: сохранённая ошибка в output "
                            f"({out.get('ename')}: {out.get('evalue')})"
                        )
    return errors


def check_markdown_links(root: Path) -> list[str]:
    errors: list[str] = []
    md_files = sorted(root.glob("*.md")) + sorted((root / "reports").rglob("*.md"))
    for md_path in md_files:
        text = md_path.read_text(encoding="utf-8")
        # Пропускаем блоки кода ```...```
        cleaned = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
        for match in MD_LINK_RE.finditer(cleaned):
            target = match.group(1).strip()
            if not target or target.startswith(("#", "http://", "https://", "mailto:")):
                continue
            # Убираем title в кавычках и якорь #section
            target = target.split()[0].split("#")[0]
            target = unquote(target)
            if not target:
                continue
            resolved = (md_path.parent / target).resolve()
            if not resolved.exists():
                rel_md = md_path.relative_to(root).as_posix()
                errors.append(f"{rel_md}: битая локальная ссылка -> {target}")
    return errors


def check_yaml_configs(root: Path) -> list[str]:
    errors: list[str] = []
    configs = sorted((root / "configs").glob("*.yaml"))
    if not configs:
        return ["В configs/ не найдено ни одного YAML-файла"]
    required_sections = (
        "seed",
        "timezone",
        "paths",
        "splits",
        "data_preparation",
        "duration",
        "next_tower",
        "load",
        "clustering",
        "anomalies",
        "downtime",
    )
    for cfg_path in configs:
        try:
            cfg = load_config(cfg_path)
        except Exception as exc:
            errors.append(f"{cfg_path.name}: ошибка загрузки YAML ({exc})")
            continue
        for sec in required_sections:
            if sec not in cfg:
                errors.append(f"{cfg_path.name}: отсутствует секция '{sec}'")
    return errors


def check_tracked_files(root: Path) -> list[str]:
    errors: list[str] = []
    if not (root / ".git").exists():
        return errors
    proc = subprocess.run(
        ["git", "ls-files"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    tracked = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    for rel in tracked:
        low = rel.lower()
        name = Path(rel).name
        if any(low.endswith(suf) for suf in FORBIDDEN_TRACKED_SUFFIXES):
            errors.append(f"Нежелательный отслеживаемый файл (расширение): {rel}")
        if name in FORBIDDEN_TRACKED_NAMES or name.startswith(".env."):
            errors.append(f"Нежелательный отслеживаемый файл (имя): {rel}")
        full = root / rel
        if full.exists() and full.stat().st_size > 10 * 1024 * 1024:
            errors.append(
                f"Слишком крупный отслеживаемый файл (>10 МБ): {rel} ({full.stat().st_size} байт)"
            )
    return errors


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="CI-проверки репозитория Shanghai Telecom")
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--skip-final-metrics", action="store_true")
    args = p.parse_args(argv)
    root = args.root.resolve()

    all_errors: list[str] = []
    for label, fn in (
        ("notebooks", check_notebooks),
        ("markdown_links", check_markdown_links),
        ("yaml_configs", check_yaml_configs),
        ("tracked_files", check_tracked_files),
    ):
        errs = fn(root)
        if errs:
            print(f"[FAIL] {label}:")
            for e in errs:
                print(f"  - {e}")
            all_errors.extend(errs)
        else:
            print(f"[OK] {label}")

    if not args.skip_final_metrics:
        rc = check_final_metrics_main(["--root", str(root), "--check"])
        if rc != 0:
            all_errors.append("FINAL_METRICS.md не синхронизирован с CSV/JSON метриками")

    return 1 if all_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())

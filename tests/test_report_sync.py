"""Exercise publishing without training or modifying the checkout."""
import json
import shutil
from pathlib import Path

import pytest

from src import build_final_metrics as builder, pipeline, sync_reports as sync

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def project(tmp_path):
    for name in (*builder.REQUIRED, "configs/default.yaml", "README.md", "reports/FINAL_METRICS.md"):
        dest = tmp_path / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    return tmp_path


def local(root, task):
    dest = root / f"results_{task}"
    dest.mkdir()
    for name in sync.OUTPUTS[task]:
        shutil.copyfile(ROOT / "reports" / task / name, dest / name)
    return dest


def change_ap(root):
    src = local(root, "anomalies")
    p = src / "run_manifest.json"
    m = json.loads(p.read_text(encoding="utf-8"))
    m["stability_mean_std"]["test"]["isolation_forest"]["AP"]["mean"] = 0.15789
    p.write_text(json.dumps(m), encoding="utf-8")
    (src / "private.parquet").write_bytes(b"private")
    return p


def snapshot(root):
    return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_sync_updates_both_tables_and_only_whitelisted_files(project):
    p = change_ap(project)
    args = ["--root", str(project)]
    assert builder.main(args) == 0
    for name in ("README.md", "reports/FINAL_METRICS.md"):
        assert "0,1579" in (project / name).read_text(encoding="utf-8")
    assert (project / "reports/anomalies/run_manifest.json").read_bytes() == p.read_bytes()
    assert not (project / "reports/anomalies/private.parquet").exists()
    before = snapshot(project)
    assert builder.main(args) == builder.main(args + ["--check"]) == 0
    assert snapshot(project) == before


def test_missing_local_file_does_not_fall_back(project):
    change_ap(project)
    (local(project, "clustering") / "metrics.csv").unlink()
    before = snapshot(project)
    with pytest.raises(FileNotFoundError, match="metrics.csv"):
        sync.sync_reports(project)
    assert snapshot(project) == before


def test_invalid_local_manifest_does_not_publish(project):
    change_ap(project).write_text("{", encoding="utf-8")
    before = snapshot(project)
    with pytest.raises(ValueError):
        sync.sync_reports(project)
    assert snapshot(project) == before


def test_replace_failure_rolls_back(project, monkeypatch):
    change_ap(project)
    before = snapshot(project)
    replace = sync.os.replace

    def fail(src, dest):
        if dest.name == "FINAL_METRICS.md":
            raise PermissionError("locked")
        replace(src, dest)

    monkeypatch.setattr(sync.os, "replace", fail)
    with pytest.raises(PermissionError):
        sync.sync_reports(project)
    assert snapshot(project) == before


def test_full_refresh_runs_diagnostics_in_staging(project, monkeypatch):
    from src import downtime_diagnostics, load_diagnostics

    for task in sync.OUTPUTS:
        local(project, task)
    calls = []

    def load(cfg, source, dest):
        assert source == project / "results_load"
        assert dest != project / "reports/load"
        calls.append("load")
        for f in sync.DIAGNOSTICS["load"]:
            shutil.copyfile(ROOT / "reports/load" / f, dest / f)

    def downtime(cfg, source, down, dest):
        assert down == project / "results_downtime"
        calls.append("downtime")
        for f in sync.DIAGNOSTICS["downtime"]:
            shutil.copyfile(ROOT / "reports/downtime" / f, dest / f)

    monkeypatch.setattr(load_diagnostics, "run_load_diagnostics", load)
    monkeypatch.setattr(downtime_diagnostics, "run_downtime_diagnostics", downtime)
    sync.sync_reports(project, pipeline.ALL_TASKS)
    assert calls == ["load", "downtime"]
    assert (project / "reports/load/regime_comparison.png").exists()
    assert (project / "reports/downtime/risk_map.html").exists()


@pytest.mark.parametrize("isolated", [False, True])
def test_pipeline_publishes_only_selected_standard_task(project, monkeypatch, isolated):
    change_ap(project)
    (project / "results_load").mkdir()  # unrelated, incomplete run
    monkeypatch.setattr(pipeline, "_run_isolated_module",
                        lambda *args: project / "results_anomalies/metrics.csv")
    result = pipeline.run_pipeline(project / "configs/default.yaml", tasks="anomalies",
                                   prepare_if_missing=False,
                                   out_dir_override=project / "sample" if isolated else None)
    assert result.get("reports_synced", []) == ([] if isolated else ["anomalies"])
    assert ("0,1579" in (project / "README.md").read_text(encoding="utf-8")) == (not isolated)


def test_check_is_read_only_and_catches_stale_readme(project):
    p = project / "README.md"
    p.write_text(p.read_text(encoding="utf-8").replace("бенчмарк v3", "бенчмарк v2"), encoding="utf-8")
    before = snapshot(project)
    assert builder.main(["--root", str(project), "--check"]) == 1
    assert snapshot(project) == before


def test_standalone_cli_publishes_only_standard_runs(project, monkeypatch):
    from argparse import Namespace

    monkeypatch.chdir(project)
    change_ap(project)
    args = Namespace(config="configs/default.yaml", sessions="sample.parquet", out_dir=None)
    before = snapshot(project)
    sync.after_module("anomalies", args)
    args.sessions = None
    args.config = "configs/load_smoke.yaml"
    sync.after_module("anomalies", args)
    assert snapshot(project) == before
    args.config = "configs/default.yaml"
    sync.after_module("anomalies", args)
    assert "0,1579" in (project / "README.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("delta, expected", [
    (0.0, "не изменила границы (delta = 0,0 с)"),
    (0.0125, "расширила интервал (delta = 0,0125 с)"),
])
def test_cqr_note_tracks_calibration(project, delta, expected):
    path = project / "results_duration/cqr_diagnostics.json"
    diag = json.loads(path.read_text(encoding="utf-8"))
    diag["conservative_cqr_delta_sec"] = delta
    path.write_text(json.dumps(diag), encoding="utf-8")
    assert builder.main(["--root", str(project)]) == 0
    for doc in ("README.md", "reports/FINAL_METRICS.md"):
        assert expected in (project / doc).read_text(encoding="utf-8")


def test_reject_cluster_snapshot_without_known_tower_policy(project):
    path = local(project, "clustering") / "run_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest.pop("tower_count_policy")
    path.write_text(json.dumps(manifest), encoding="utf-8")
    before = snapshot(project)
    with pytest.raises(ValueError, match="tower_count_policy"):
        sync.sync_reports(project)
    assert snapshot(project) == before


@pytest.mark.parametrize("name, column, index, bad", [
    ("load/segment_analysis.csv", "MAE", 5, 999.0),
    ("load/segment_analysis.csv", "n", 0, 1),
    ("load/segment_analysis.csv", "MAE", 3, 0.1234),
    ("downtime/lead_distribution.csv", "n", 1, 1),
    ("downtime/lead_distribution.csv", "share_all", 0, 0.0),
    ("downtime/regression_comparison.csv", "MAE", 14, 123.0),
    ("downtime/regression_comparison.csv", "share_absolute_error", 0, 0.5),
    ("downtime/budget_analysis.csv", "recall", 4, 0.9),
])
def test_bad_diagnostics_block_check_and_publish(project, name, column, index, bad):
    import pandas as pd

    path = project / "reports" / name
    df = pd.read_csv(path)
    df.loc[index, column] = bad
    df.to_csv(path, index=False)
    before = snapshot(project)
    for flags in (["--check"], []):
        with pytest.raises(ValueError, match=Path(name).stem):
            builder.main(["--root", str(project), *flags])
        assert snapshot(project) == before


def test_published_only_ignores_stale_local_runs(project):
    change_ap(project)
    (project / "results_load").mkdir()
    before = snapshot(project)
    assert builder.main(["--root", str(project), "--published-only"]) == 0
    assert snapshot(project) == before


@pytest.mark.parametrize("name", ["load/resource_usage.md", "downtime/budget_precision_recall.png"])
def test_invalid_diagnostic_file(project, name):
    (project / "reports" / name).write_bytes(b"stale")
    with pytest.raises(ValueError, match=Path(name).stem):
        builder.main(["--root", str(project), "--check"])


def test_missing_required_diagnostic(project):
    (project / "reports/downtime/lead_distribution.csv").unlink()
    with pytest.raises(FileNotFoundError, match="lead_distribution"):
        sync.sync_reports(project)


@pytest.mark.parametrize("endings", [(b"\r\n", b"\n"), (b"\n", b"\r\n")])
def test_rebuild_preserves_each_summary_line_ending(project, endings):
    docs = [project / "README.md", project / "reports/FINAL_METRICS.md"]
    for path, newline in zip(docs, endings):
        path.write_bytes(path.read_text(encoding="utf-8").encode().replace(b"\n", newline))

    before = snapshot(project)
    assert builder.main(["--root", str(project), "--published-only"]) == 0
    assert snapshot(project) == before

    change_ap(project)
    sync.sync_reports(project)
    for path, newline in zip(docs, endings):
        content = path.read_bytes()
        assert b"0,1579" in content
        assert content == content.replace(b"\r\n", b"\n").replace(b"\n", newline)
    after = snapshot(project)
    sync.sync_reports(project)
    assert snapshot(project) == after


def test_old_anomaly_run_cannot_replace_v3(project):
    p = change_ap(project)
    m = json.loads(p.read_text(encoding="utf-8"))
    m["benchmark_version"] = "v2_domain_valid_non_circular"
    p.write_text(json.dumps(m), encoding="utf-8")
    before = snapshot(project)
    with pytest.raises(ValueError, match="Устаревший"):
        sync.sync_reports(project)
    assert snapshot(project) == before

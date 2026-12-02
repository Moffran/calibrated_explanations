"""Tests for the resumable release-check engine behind ``make release-preflight``.

Why a new test file?
--------------------
``test_local_checks_release_workflow.py`` covers the release-handoff contract
(readiness, release-file preparation, finalize, postcommit). This module
covers the orthogonal check-reuse engine: fingerprinting, selective
invalidation and resumption. Mixing both would make either harder to read.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import scripts.local_checks as local_checks


def make_check(name: str, *, include: tuple[str, ...], **kwargs) -> local_checks.ReleaseCheck:
    """Build a release check over ``include`` paths without environment sensitivity."""
    scope = kwargs.pop(
        "scope",
        local_checks.InputScope(include=include, environment="none"),
    )
    return local_checks.ReleaseCheck(
        id=local_checks.__dict__["_check_id"](name),
        phase=kwargs.pop("phase", "1-static"),
        step=local_checks.Step(name, ["python", "-c", "pass"]),
        scope=scope,
        **kwargs,
    )


class StepRecorder:
    """Fake ``_run_step`` that records check names and can fail selected checks."""

    def __init__(self, failing: set[str] | None = None) -> None:
        self.calls: list[str] = []
        self.failing = failing or set()
        self.side_effects: dict[str, object] = {}

    def __call__(self, step: local_checks.Step) -> int:
        self.calls.append(step.name)
        effect = self.side_effects.get(step.name)
        if callable(effect):
            effect()
        return 1 if step.name in self.failing else 0


def run_checks(checks, records, recorder, monkeypatch) -> int:
    monkeypatch.setattr(local_checks, "_run_step", recorder)
    rc, _ = local_checks.__dict__["_run_release_checks"](
        checks, records=records, release_version="9.9.9"
    )
    return rc


@pytest.fixture
def workspace(monkeypatch, tmp_path: Path) -> Path:
    """Provide a non-git workspace with source, docs and output directories."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src/module.py").write_text("VALUE = 1\n", encoding="utf-8")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/index.md").write_text("# Docs\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_should_reuse_every_check_when_nothing_changed(monkeypatch, workspace: Path) -> None:
    checks = [
        make_check("Static", include=("src/",)),
        make_check("Docs", include=("docs/",)),
    ]
    records: dict[str, dict[str, object]] = {}
    first = StepRecorder()
    assert run_checks(checks, records, first, monkeypatch) == 0

    second = StepRecorder()
    rc = run_checks(checks, records, second, monkeypatch)

    assert rc == 0
    assert first.calls == ["Static", "Docs"]
    assert second.calls == []


def test_should_rerun_only_checks_whose_inputs_changed(monkeypatch, workspace: Path) -> None:
    checks = [
        make_check("Tests", include=("src/",)),
        make_check("Linkcheck", include=("docs/",)),
    ]
    records: dict[str, dict[str, object]] = {}
    run_checks(checks, records, StepRecorder(), monkeypatch)
    (workspace / "docs/index.md").write_text("# Docs with a fixed link\n", encoding="utf-8")

    recorder = StepRecorder()
    rc = run_checks(checks, records, recorder, monkeypatch)

    assert rc == 0
    assert recorder.calls == ["Linkcheck"]


def test_should_resume_after_a_failed_check_without_rerunning_passed_checks(
    monkeypatch, workspace: Path
) -> None:
    checks = [
        make_check("Static", include=("src/",)),
        make_check("Expensive tests", include=("src/",)),
        make_check("Linkcheck", include=("docs/",)),
        make_check("Final", include=("docs/",)),
    ]
    records: dict[str, dict[str, object]] = {}
    failing_run = StepRecorder(failing={"Linkcheck"})
    assert run_checks(checks, records, failing_run, monkeypatch) == 1

    resumed = StepRecorder()
    rc = run_checks(checks, records, resumed, monkeypatch)

    assert failing_run.calls == ["Static", "Expensive tests", "Linkcheck"]
    assert rc == 0
    assert resumed.calls == ["Linkcheck", "Final"]


def test_should_rerun_dependents_when_a_dependency_reruns(monkeypatch, workspace: Path) -> None:
    (workspace / "dist").mkdir()

    def build() -> None:
        (workspace / "dist/pkg.whl").write_text(
            (workspace / "src/module.py").read_text(encoding="utf-8"), encoding="utf-8"
        )

    checks = [
        make_check("Build", include=("src/",), outputs=("dist/*.whl",)),
        make_check("Wheel smoke", include=(), depends_on=("build",)),
        make_check("Docs", include=("docs/",)),
    ]
    records: dict[str, dict[str, object]] = {}
    first = StepRecorder()
    first.side_effects["Build"] = build
    run_checks(checks, records, first, monkeypatch)
    (workspace / "src/module.py").write_text("VALUE = 2\n", encoding="utf-8")

    second = StepRecorder()
    second.side_effects["Build"] = build
    rc = run_checks(checks, records, second, monkeypatch)

    assert rc == 0
    assert second.calls == ["Build", "Wheel smoke"]


def test_should_rerun_producer_when_its_output_artifact_is_missing(
    monkeypatch, workspace: Path
) -> None:
    (workspace / "dist").mkdir()

    def build() -> None:
        (workspace / "dist/pkg.whl").write_text("wheel", encoding="utf-8")

    checks = [make_check("Build", include=("src/",), outputs=("dist/*.whl",))]
    records: dict[str, dict[str, object]] = {}
    first = StepRecorder()
    first.side_effects["Build"] = build
    run_checks(checks, records, first, monkeypatch)
    (workspace / "dist/pkg.whl").unlink()

    second = StepRecorder()
    second.side_effects["Build"] = build
    rc = run_checks(checks, records, second, monkeypatch)

    assert rc == 0
    assert second.calls == ["Build"]


def test_should_ignore_notebook_output_changes_for_source_scoped_checks(
    monkeypatch, workspace: Path
) -> None:
    notebook = workspace / "notebooks/demo.ipynb"
    notebook.parent.mkdir()

    def write_notebook(outputs: list[str]) -> None:
        notebook.write_text(
            json.dumps(
                {
                    "cells": [
                        {"cell_type": "code", "source": ["print(1)"], "outputs": outputs},
                    ],
                    "metadata": {},
                }
            ),
            encoding="utf-8",
        )

    write_notebook([])
    source_scope = local_checks.InputScope(include=("notebooks/",), environment="none")
    output_scope = local_checks.InputScope(
        include=("notebooks/",), environment="none", notebook_outputs=True
    )
    checks = [
        make_check("Linkcheck", include=(), scope=source_scope),
        make_check("Strict docs build", include=(), scope=output_scope),
    ]
    records: dict[str, dict[str, object]] = {}
    run_checks(checks, records, StepRecorder(), monkeypatch)
    write_notebook(["executed output"])

    recorder = StepRecorder()
    rc = run_checks(checks, records, recorder, monkeypatch)

    assert rc == 0
    assert recorder.calls == ["Strict docs build"]


def test_should_rerun_network_checks_after_their_result_expires(
    monkeypatch, workspace: Path
) -> None:
    checks = [make_check("Dependency audit", include=("src/",), max_age_seconds=60)]
    records: dict[str, dict[str, object]] = {}
    run_checks(checks, records, StepRecorder(), monkeypatch)
    records["dependency-audit"]["completed_epoch"] = 0

    recorder = StepRecorder()
    rc = run_checks(checks, records, recorder, monkeypatch)

    assert rc == 0
    assert recorder.calls == ["Dependency audit"]


def test_should_rerun_checks_invalidated_by_a_later_check_in_the_same_run(
    monkeypatch, workspace: Path
) -> None:
    checks = [
        make_check("Docs", include=("docs/",)),
        make_check("Generator", include=("src/",)),
    ]
    recorder = StepRecorder()
    recorder.side_effects["Generator"] = lambda: (workspace / "docs/generated.md").write_text(
        "generated\n", encoding="utf-8"
    )

    rc = run_checks(checks, {}, recorder, monkeypatch)

    assert rc == 0
    assert recorder.calls == ["Docs", "Generator", "Docs"]


def test_should_fail_when_checks_never_reach_a_stable_state(monkeypatch, workspace: Path) -> None:
    counter = {"value": 0}

    def churn() -> None:
        counter["value"] += 1
        (workspace / "docs/churn.md").write_text(str(counter["value"]), encoding="utf-8")

    checks = [make_check("Docs", include=("docs/",))]
    recorder = StepRecorder()
    recorder.side_effects["Docs"] = churn

    rc = run_checks(checks, {}, recorder, monkeypatch)

    assert rc == 1
    assert len(recorder.calls) == local_checks.PREFLIGHT_MAX_PASSES


def test_should_rerun_everything_when_preflight_is_forced(monkeypatch, tmp_path: Path) -> None:
    from tests.scripts.test_local_checks_release_workflow import (  # noqa: PLC0415
        FAKE_CHECK_NAMES,
        fake_release_checks,
        write_release_plan,
    )

    plan_path = tmp_path / "plan.md"
    write_release_plan(plan_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(local_checks, "_current_git_branch", lambda: "main")
    monkeypatch.setattr(local_checks, "_current_git_status_porcelain", lambda: "")
    monkeypatch.setattr(local_checks, "_pyproject_release_version", lambda: "0.11.6")
    monkeypatch.setattr(local_checks, "_prepare_release_files", lambda *args, **kwargs: [])
    monkeypatch.setattr(local_checks, "_release_checks", fake_release_checks)
    first, resumed, forced = StepRecorder(), StepRecorder(), StepRecorder()

    monkeypatch.setattr(local_checks, "_run_step", first)
    assert local_checks.run_release_preflight(plan_path=plan_path) == 0
    monkeypatch.setattr(local_checks, "_run_step", resumed)
    assert local_checks.run_release_preflight(plan_path=plan_path) == 0
    monkeypatch.setattr(local_checks, "_run_step", forced)
    assert local_checks.run_release_preflight(plan_path=plan_path, force=True) == 0

    assert first.calls == list(FAKE_CHECK_NAMES)
    assert resumed.calls == []
    assert forced.calls == list(FAKE_CHECK_NAMES)
    report = json.loads(local_checks.RELEASE_PREFLIGHT_REPORT.read_text(encoding="utf-8"))
    assert report["preflight_passed"] is True
    assert report["forced"] is True


def test_should_keep_release_catalog_fail_fast_and_free_of_duplicate_runs() -> None:
    """Structural invariants of the real release catalog (not its step names)."""
    checks = local_checks.__dict__["_release_checks"]("1.2.3", pre_commit_available=True)
    commands = [" ".join(check.step.command) for check in checks]
    phases = [check.phase for check in checks]
    first_test_run = next(i for i, cmd in enumerate(commands) if " -m pytest" in cmd)
    last_static = max(i for i, phase in enumerate(phases) if phase <= "1-static")
    notebooks = [check for check in checks if "run_notebooks.py" in " ".join(check.step.command)]
    notebook_paths = [
        check.step.command[check.step.command.index("--notebook") + 1] for check in notebooks
    ]
    sphinx_html = [cmd for cmd in commands if "sphinx" in cmd and "html" in cmd]

    assert len({check.id for check in checks}) == len(checks)
    assert phases == sorted(phases)
    assert sum(" -m pytest" in cmd for cmd in commands) == 1
    assert last_static < first_test_run
    assert len(notebook_paths) == len(set(notebook_paths)) > 0
    assert all("--inplace" in check.step.command for check in notebooks)
    assert all("--bind-current-python" in check.step.command for check in notebooks)
    assert len(sphinx_html) == 1
    assert "nbsphinx_execute=never" in sphinx_html[0]
    assert not any("--deprecation-closure" in cmd or "over_testing" in cmd for cmd in commands)
    assert all(
        "expected = '1.2.3'" in check.step.command[-1]
        for check in checks
        if check.step.command[-1].startswith("import sys, importlib.metadata")
    )

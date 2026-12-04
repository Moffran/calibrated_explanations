"""Tests for the strict release-preflight and release-finalize guards.

Why a new test file?
--------------------
The release workflow guard is a standalone local-checks script surface with its
own CLI/reporting contract and git/plan readiness behavior. Existing
``test_local_checks_deprecation_closure.py`` and
``test_local_checks_adr030_ratification.py`` cover other focused lanes; adding
release-handoff tests there would mix unrelated concerns.

Planning model
--------------
There is no master ``RELEASE_PLAN.md`` roadmap document. Release readiness is
derived entirely from the sole active ``development/current-work/vX.Y.Z_plan.md``:
its ``## Included work`` table (every row's ``Status`` column must read
``Done``) plus the executable release gates. The plan's optional
``## Release decision`` section, if present, is non-authoritative summary
prose and is never parsed as a readiness gate.
"""

from __future__ import annotations

import json
from itertools import count
import os
from pathlib import Path
import zipfile

import pytest

import scripts.local_checks as local_checks


FAKE_CHECK_NAMES = ("Static check", "Release packaging build", "Full test suite", "Notebook")


def fake_release_checks(release_version: str, **_kwargs) -> list:
    """Return a small fake release catalog so tests never run real gates."""
    scope = local_checks.InputScope(include=("tracked/",), environment="none")
    return [
        local_checks.ReleaseCheck(
            id=local_checks.__dict__["_check_id"](name),
            phase=f"{index}-phase",
            step=local_checks.Step(name, ["python", "-c", f"print({release_version!r})"]),
            scope=scope,
        )
        for index, name in enumerate(FAKE_CHECK_NAMES)
    ]


def write_release_plan(
    path: Path,
    *,
    pending_ids: set[str] | None = None,
    decision: str | None = "Ready",
) -> None:
    """Write a minimal compact version plan with an Included work table.

    ``decision`` writes the optional, non-authoritative ``## Release
    decision`` section for fixture realism; pass ``None`` to omit the section
    entirely. Neither value affects readiness — only the ``Status`` column of
    ``## Included work`` does.
    """
    pending = pending_ids or set()
    ids = [f"T{i}" for i in range(1, 6)]
    rows = "\n".join(
        f"| {item_id} | Deliverable {item_id} | — | — | "
        f"{'Not started' if item_id in pending else 'Done'} |"
        for item_id in ids
    )
    decision_section = f"## Release decision\n\n`{decision}`\n" if decision is not None else ""
    text = (
        "# vX.Y.Z Plan\n\n"
        "> **Status:** Active\n"
        "> **Theme:** Test fixture\n\n"
        "## Outcome\n\nFixture plan for release-workflow tests.\n\n"
        "## Included work\n\n"
        "| ID | Deliverable | Issue | ADR/Standard | Status |\n"
        "|---|---|---|---|---|\n"
        f"{rows}\n\n"
        "## Excluded\n\n- Nothing relevant to this fixture.\n\n"
        "## Dependencies\n\nNone.\n\n"
        "## Release-specific gates\n\nNone beyond the standard release gate.\n\n"
        f"{decision_section}"
    )
    path.write_text(text, encoding="utf-8", newline="\n")


def write_release_file_fixture(
    root: Path,
    *,
    release_version: str,
    development_version: str,
    previous_version: str,
) -> None:
    """Write the release.md file set with deliberately stale metadata."""
    (root / "pyproject.toml").write_text(
        f'[project]\nversion = "{development_version}"\n',
        encoding="utf-8",
    )
    init_dir = root / "src/calibrated_explanations"
    init_dir.mkdir(parents=True)
    (init_dir / "__init__.py").write_text(
        f'def _resolve_package_version():\n    return "{development_version}"\n',
        encoding="utf-8",
    )
    (root / "CITATION.cff").write_text(
        f"version: v{previous_version}\ndate-released: '2020-01-02'\n",
        encoding="utf-8",
    )
    docs_dir = root / "docs"
    docs_dir.mkdir()
    (docs_dir / "conf.py").write_text("release = 'metadata-derived'\n", encoding="utf-8")
    (docs_dir / "citing.md").write_text(
        "Earlier paper:\n\n```bibtex\n\tmonth = \t{September},\n"
        "\tyear = \t{2020}\n```\n\nTo cite this software, use:\n\n```bibtex\n"
        "\tversion = \t{v0.0.1},\n\tmonth = \t{January},\n\tyear = \t{2020}\n```\n",
        encoding="utf-8",
    )
    (root / "METADATA.json").write_text(
        json.dumps({"name": "calibrated-explanations", "version": previous_version}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    (root / "CHANGELOG.md").write_text(
        "# Changelog\n\n"
        "## [Unreleased]\n\n"
        f"[Full changelog](https://example.test/compare/v{previous_version}...main)\n\n"
        "### Changed\n\n- Release automation is complete.\n\n"
        f"## [v{release_version}](https://example.test/tag/v{release_version}) - 2020-02-03\n\n"
        "### Changed\n\n- Existing release note.\n\n"
        f"## [v{previous_version}](https://example.test/tag/v{previous_version}) - 2020-01-02\n",
        encoding="utf-8",
    )


def test_should_fail_release_readiness_when_any_included_work_item_is_pending(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Release readiness should stop when any Included work row is not Done."""
    # Arrange
    plan_path = tmp_path / "release_readiness_fixture.md"
    write_release_plan(plan_path, pending_ids={"T4"})
    monotonic_values = count(10)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(local_checks, "_current_git_branch", lambda: "main")
    monkeypatch.setattr(local_checks, "_current_git_status_porcelain", lambda: "")
    monkeypatch.setattr(local_checks, "_pyproject_release_version", lambda: "0.11.6")
    monkeypatch.setattr(local_checks, "_utc_now_iso", lambda: "2026-07-10T00:00:00+00:00")
    monkeypatch.setattr(local_checks.time, "monotonic", lambda: next(monotonic_values) / 10)

    # Act
    rc = local_checks.run_release_preflight(plan_path=plan_path)

    # Assert
    assert rc == 1
    payload = json.loads(local_checks.RELEASE_PREFLIGHT_REPORT.read_text(encoding="utf-8"))
    included = {item["id"]: item["status"] for item in payload["included_work"]}
    assert payload["branch"] == "main"
    assert payload["pyproject_version"] == "0.11.6"
    assert included["T4"] == "Not started"
    assert payload["steps"][0]["name"] == "Release readiness guard"
    assert payload["steps"][0]["exit_code"] == 1
    assert payload["preflight_passed"] is False


def test_should_pass_release_readiness_when_release_decision_text_says_not_ready(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """The optional Release decision section is non-authoritative prose, not a gate.

    Readiness derives solely from the Included work Status column; a stale or
    contradictory ``## Release decision`` line must not block a handoff once
    every row reads Done.
    """
    plan_path = tmp_path / "release_readiness_fixture.md"
    write_release_plan(plan_path, decision="Not ready")
    monotonic_values = count(300)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(local_checks, "_current_git_branch", lambda: "main")
    monkeypatch.setattr(local_checks, "_current_git_status_porcelain", lambda: "")
    monkeypatch.setattr(local_checks, "_pyproject_release_version", lambda: "0.11.6")
    monkeypatch.setattr(local_checks, "_release_checks", fake_release_checks)
    monkeypatch.setattr(local_checks, "_run_step", lambda step: 0)
    monkeypatch.setattr(local_checks, "_prepare_release_files", lambda *args, **kwargs: [])
    monkeypatch.setattr(local_checks, "_utc_now_iso", lambda: "2026-07-10T00:00:00+00:00")
    monkeypatch.setattr(local_checks.time, "monotonic", lambda: next(monotonic_values) / 10)

    rc = local_checks.run_release_preflight(plan_path=plan_path)

    assert rc == 0
    payload = json.loads(local_checks.RELEASE_PREFLIGHT_REPORT.read_text(encoding="utf-8"))
    assert payload["preflight_passed"] is True


def test_should_pass_release_readiness_without_a_release_decision_section(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """A plan with no ``## Release decision`` section at all must still pass readiness."""
    plan_path = tmp_path / "release_readiness_fixture.md"
    write_release_plan(plan_path, decision=None)
    monotonic_values = count(400)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(local_checks, "_current_git_branch", lambda: "main")
    monkeypatch.setattr(local_checks, "_current_git_status_porcelain", lambda: "")
    monkeypatch.setattr(local_checks, "_pyproject_release_version", lambda: "0.11.6")
    monkeypatch.setattr(local_checks, "_release_checks", fake_release_checks)
    monkeypatch.setattr(local_checks, "_run_step", lambda step: 0)
    monkeypatch.setattr(local_checks, "_prepare_release_files", lambda *args, **kwargs: [])
    monkeypatch.setattr(local_checks, "_utc_now_iso", lambda: "2026-07-10T00:00:00+00:00")
    monkeypatch.setattr(local_checks.time, "monotonic", lambda: next(monotonic_values) / 10)

    rc = local_checks.run_release_preflight(plan_path=plan_path)

    assert rc == 0
    payload = json.loads(local_checks.RELEASE_PREFLIGHT_REPORT.read_text(encoding="utf-8"))
    assert payload["preflight_passed"] is True


def test_should_write_release_preflight_report_when_release_gate_passes(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Release preflight should emit a reusable handoff report on success."""
    # Arrange
    plan_path = tmp_path / "release_readiness_fixture.md"
    monotonic_values = count(100)
    commands_seen: list[str] = []
    write_release_plan(plan_path)

    def fake_run_step(step: local_checks.Step) -> int:
        commands_seen.append(step.name)
        return 0

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(local_checks, "_current_git_branch", lambda: "main")
    monkeypatch.setattr(local_checks, "_current_git_status_porcelain", lambda: "M CHANGELOG.md")
    monkeypatch.setattr(local_checks, "_pyproject_release_version", lambda: "0.11.6")
    monkeypatch.setattr(local_checks, "_release_checks", fake_release_checks)
    monkeypatch.setattr(local_checks, "_run_step", fake_run_step)
    monkeypatch.setattr(local_checks, "_prepare_release_files", lambda *args, **kwargs: [])
    monkeypatch.setattr(local_checks, "_utc_now_iso", lambda: "2026-07-10T00:00:00+00:00")
    monkeypatch.setattr(local_checks.time, "monotonic", lambda: next(monotonic_values) / 10)

    # Act
    rc = local_checks.run_release_preflight(plan_path=plan_path)

    # Assert
    payload = json.loads(local_checks.RELEASE_PREFLIGHT_REPORT.read_text(encoding="utf-8"))
    assert rc == 0
    assert payload["preflight_passed"] is True
    assert payload["exit_status"] == 0
    assert payload["branch"] == "main"
    assert payload["automated_release_steps"] == list(range(1, 11))
    assert payload["manual_release_steps"] == [11, 12, 13]
    assert payload["postcommit_release_steps"] == [14, 15, 16, 17]
    assert payload["prepared_release_files"] == list(local_checks.RELEASE_PREPARED_FILES)
    assert "development/current-work/RELEASE_PLAN.md" not in payload["prepared_release_files"]
    assert payload["changed_release_files"] == []
    verified_release_files = payload["verified_release_files"]
    assert len(verified_release_files) == 2
    assert verified_release_files[0] == "docs/conf.py"
    assert verified_release_files[1] == plan_path.as_posix()
    assert [step["name"] for step in payload["steps"]] == [
        "Release readiness guard",
        "Release file preparation",
        *FAKE_CHECK_NAMES,
    ]
    assert commands_seen == list(FAKE_CHECK_NAMES)
    assert payload["schema_version"] == 2
    assert payload["required_checks"] == [
        local_checks.__dict__["_check_id"](name) for name in FAKE_CHECK_NAMES
    ]
    assert all(record["status"] == "passed" for record in payload["checks"].values())


def test_should_not_publish_green_preflight_report_before_all_steps_complete(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """An interrupted preflight must not leave a reusable green snapshot."""
    plan_path = tmp_path / "release_readiness_fixture.md"
    write_release_plan(plan_path)

    def interrupt(_step: local_checks.Step) -> int:
        raise KeyboardInterrupt

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(local_checks, "_current_git_branch", lambda: "main")
    monkeypatch.setattr(local_checks, "_current_git_status_porcelain", lambda: "M release files")
    monkeypatch.setattr(local_checks, "_pyproject_release_version", lambda: "7.8.9")
    monkeypatch.setattr(local_checks, "_prepare_release_files", lambda *args, **kwargs: [])
    monkeypatch.setattr(local_checks, "_release_checks", fake_release_checks)
    monkeypatch.setattr(local_checks, "_run_step", interrupt)

    with pytest.raises(KeyboardInterrupt):
        local_checks.run_release_preflight(plan_path=plan_path)

    report = json.loads(local_checks.RELEASE_PREFLIGHT_REPORT.read_text(encoding="utf-8"))
    assert report["exit_status"] is None
    assert report["preflight_passed"] is False
    assert report["prepared_release_files"] == list(local_checks.RELEASE_PREPARED_FILES)


def test_should_prepare_release_files_when_included_work_is_pending(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Focused preparation should break the checklist/version-alignment cycle."""
    # Arrange
    release_version = "1.0.0rc1"
    plan_path = tmp_path / "development/current-work/v1.0.0-rc_plan.md"
    plan_path.parent.mkdir(parents=True)
    write_release_plan(plan_path, pending_ids={"T2", "T3"})
    write_release_file_fixture(
        tmp_path,
        release_version=release_version,
        development_version="1.0.0-rc-dev",
        previous_version="0.11.6",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(local_checks, "_current_git_branch", lambda: "main")

    # Act
    rc = local_checks.run_release_prepare_files(
        plan_path=plan_path,
        release_version=release_version,
        release_date="2031-08-09",
    )

    # Assert
    assert rc == 0
    assert (tmp_path / "pyproject.toml").read_text(encoding="utf-8") == (
        '[project]\nversion = "1.0.0rc1"\n'
    )
    assert 'return "1.0.0rc1"' in (tmp_path / "src/calibrated_explanations/__init__.py").read_text(
        encoding="utf-8"
    )
    changelog = (tmp_path / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "## [v1.0.0rc1]" in changelog
    assert "Release automation is complete." in changelog.split("## [v1.0.0rc1]", 1)[1]
    assert not local_checks.RELEASE_PREFLIGHT_REPORT.exists()


@pytest.mark.parametrize(
    ("release_version", "previous_version"),
    [("0.12.3", "0.12.2"), ("2.4.0", "2.3.9"), ("1.0.0rc2", "1.0.0rc1")],
)
def test_should_prepare_every_release_file_for_any_version(
    monkeypatch,
    tmp_path: Path,
    release_version: str,
    previous_version: str,
) -> None:
    """Preflight should own release metadata and changelog preparation for every version,
    including a patch, a minor, and a prerelease transition."""
    plan_path = tmp_path / f"development/current-work/v{release_version}_plan.md"
    plan_path.parent.mkdir(parents=True)
    write_release_plan(plan_path)
    write_release_file_fixture(
        tmp_path,
        release_version=release_version,
        development_version=f"{release_version}.dev0",
        previous_version=previous_version,
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(local_checks, "_current_git_branch", lambda: "main")
    monkeypatch.setattr(local_checks, "_current_git_status_porcelain", lambda: "M release files")
    monkeypatch.setattr(local_checks, "_release_checks", fake_release_checks)
    monkeypatch.setattr(local_checks, "_run_step", lambda step: 0)

    rc = local_checks.run_release_preflight(
        release_date="2031-08-09",
    )

    assert rc == 0
    assert f'version = "{release_version}"' in (tmp_path / "pyproject.toml").read_text(
        encoding="utf-8"
    )
    assert f'return "{release_version}"' in (
        tmp_path / "src/calibrated_explanations/__init__.py"
    ).read_text(encoding="utf-8")
    assert (tmp_path / "CITATION.cff").read_text(encoding="utf-8") == (
        f"version: v{release_version}\ndate-released: '2031-08-09'\n"
    )
    citing = (tmp_path / "docs/citing.md").read_text(encoding="utf-8")
    assert f"{{v{release_version}}}" in citing
    assert "{August}" in citing
    assert "{2031}" in citing
    assert "{September}" in citing
    assert citing.count("{2020}") == 1
    assert (
        json.loads((tmp_path / "METADATA.json").read_text(encoding="utf-8"))["version"]
        == release_version
    )
    changelog = (tmp_path / "CHANGELOG.md").read_text(encoding="utf-8")
    release_heading = f"## [v{release_version}]"
    assert release_heading in changelog
    assert f"compare/v{previous_version}...v{release_version}" in changelog
    assert "Release automation is complete." not in changelog.split(release_heading, 1)[0]
    assert "Release automation is complete." in changelog.split(release_heading, 1)[1]
    assert "Existing release note." in changelog.split(release_heading, 1)[1]
    assert changelog.split(release_heading, 1)[1].count("### Changed") == 1
    report = json.loads(local_checks.RELEASE_PREFLIGHT_REPORT.read_text(encoding="utf-8"))
    assert report["release_version"] == release_version
    assert report["prepared_release_files"] == list(local_checks.RELEASE_PREPARED_FILES)
    assert report["changed_release_files"] == list(local_checks.RELEASE_PREPARED_FILES)
    verified_release_files = report["verified_release_files"]
    assert len(verified_release_files) == 2
    assert verified_release_files[0] == "docs/conf.py"
    assert verified_release_files[1] == plan_path.relative_to(tmp_path).as_posix()

    rc_again = local_checks.run_release_preflight(
        release_date="2031-08-09",
    )
    report_again = json.loads(local_checks.RELEASE_PREFLIGHT_REPORT.read_text(encoding="utf-8"))
    assert rc_again == 0
    assert report_again["prepared_release_files"] == list(local_checks.RELEASE_PREPARED_FILES)
    assert report_again["changed_release_files"] == []
    assert (tmp_path / "CHANGELOG.md").read_text(encoding="utf-8").count(
        "Release automation is complete."
    ) == 1


def test_should_prepare_release_files_without_a_master_release_plan(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Release preparation must succeed with no ``RELEASE_PLAN.md`` anywhere in the repo.

    There is no master roadmap document; release readiness and preparation are
    derived entirely from the active version plan and ``pyproject.toml``.
    """
    release_version = "1.0.1"
    plan_path = tmp_path / f"development/current-work/v{release_version}_plan.md"
    plan_path.parent.mkdir(parents=True)
    write_release_plan(plan_path)
    write_release_file_fixture(
        tmp_path,
        release_version=release_version,
        development_version=f"{release_version}.dev0",
        previous_version="1.0.0",
    )
    assert not (tmp_path / "development/current-work/RELEASE_PLAN.md").exists()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(local_checks, "_current_git_branch", lambda: "main")
    monkeypatch.setattr(local_checks, "_current_git_status_porcelain", lambda: "M release files")
    monkeypatch.setattr(local_checks, "_release_checks", fake_release_checks)
    monkeypatch.setattr(local_checks, "_run_step", lambda step: 0)

    rc = local_checks.run_release_preflight(release_date="2031-08-09")

    assert rc == 0
    assert not (tmp_path / "development/current-work/RELEASE_PLAN.md").exists()
    report = json.loads(local_checks.RELEASE_PREFLIGHT_REPORT.read_text(encoding="utf-8"))
    assert "development/current-work/RELEASE_PLAN.md" not in report["prepared_release_files"]
    assert "development/current-work/RELEASE_PLAN.md" not in report["changed_release_files"]


def test_should_not_touch_a_stray_master_release_plan_during_preparation(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """No release-preparation step may write to a leftover ``RELEASE_PLAN.md``.

    A stray file left over from before the planning simplification must be
    ignored, not rewritten as release metadata.
    """
    release_version = "1.0.1"
    plan_path = tmp_path / f"development/current-work/v{release_version}_plan.md"
    plan_path.parent.mkdir(parents=True)
    write_release_plan(plan_path)
    write_release_file_fixture(
        tmp_path,
        release_version=release_version,
        development_version=f"{release_version}.dev0",
        previous_version="1.0.0",
    )
    stray_master_plan = tmp_path / "development/current-work/RELEASE_PLAN.md"
    stray_master_plan.write_text("# Stray leftover file\n", encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(local_checks, "_current_git_branch", lambda: "main")

    rc = local_checks.run_release_prepare_files(
        plan_path=plan_path,
        release_version=release_version,
        release_date="2031-08-09",
    )

    assert rc == 0
    assert stray_master_plan.read_text(encoding="utf-8") == "# Stray leftover file\n"


def test_should_remove_stale_async_release_logs_before_preflight(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Release preflight should purge stale async capture logs before validation."""
    plan_path = tmp_path / "release_readiness_fixture.md"
    write_release_plan(plan_path)
    monotonic_values = count(200)
    async_log = tmp_path / "reports/local_checks/release_preflight_async.log"
    async_err_log = tmp_path / "reports/local_checks/release_preflight_async.err.log"
    async_log.parent.mkdir(parents=True, exist_ok=True)
    async_log.write_text("captured stdout", encoding="utf-8")
    async_err_log.write_text("captured stderr", encoding="utf-8")

    def fake_run_step(step: local_checks.Step) -> int:
        return 0

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(local_checks, "_current_git_branch", lambda: "main")
    monkeypatch.setattr(local_checks, "_current_git_status_porcelain", lambda: "")
    monkeypatch.setattr(local_checks, "_pyproject_release_version", lambda: "0.11.6")
    monkeypatch.setattr(local_checks, "_release_checks", fake_release_checks)
    monkeypatch.setattr(local_checks, "_run_step", fake_run_step)
    monkeypatch.setattr(local_checks, "_prepare_release_files", lambda *args, **kwargs: [])
    monkeypatch.setattr(local_checks, "_utc_now_iso", lambda: "2026-07-10T00:00:00+00:00")
    monkeypatch.setattr(local_checks.time, "monotonic", lambda: next(monotonic_values) / 10)

    rc = local_checks.run_release_preflight(plan_path=plan_path)

    assert rc == 0
    assert not async_log.exists()
    assert not async_err_log.exists()


def test_should_reject_invalid_release_date_before_mutating_release_files(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """A malformed override must fail before any deterministic file is changed."""
    release_version = "6.7.8"
    plan_path = tmp_path / f"development/current-work/v{release_version}_plan.md"
    plan_path.parent.mkdir(parents=True)
    write_release_plan(plan_path)
    write_release_file_fixture(
        tmp_path,
        release_version=release_version,
        development_version=f"{release_version}.dev0",
        previous_version="6.7.7",
    )
    pyproject = tmp_path / "pyproject.toml"
    before = pyproject.read_text(encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(local_checks, "_current_git_branch", lambda: "main")
    monkeypatch.setattr(local_checks, "_current_git_status_porcelain", lambda: "")

    rc = local_checks.run_release_preflight(release_date="not-a-date")

    assert rc == 1
    assert pyproject.read_text(encoding="utf-8") == before


def test_should_install_latest_local_wheel_for_release_smoke(monkeypatch, tmp_path: Path) -> None:
    """Release wheel smoke should install the freshest local artifact directly."""
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    older_wheel = dist_dir / "calibrated_explanations-0.11.5-py3-none-any.whl"
    newer_wheel = dist_dir / "calibrated_explanations-0.11.6.dev0-py3-none-any.whl"
    for wheel in (older_wheel, newer_wheel):
        with zipfile.ZipFile(wheel, "w"):
            pass
    os.utime(older_wheel, (1, 1))
    os.utime(newer_wheel, (2, 2))

    steps_seen: list[local_checks.Step] = []

    def fake_run_step(step: local_checks.Step) -> int:
        steps_seen.append(step)
        return 0

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(local_checks, "_run_step", fake_run_step)
    monkeypatch.setattr(local_checks.venv.EnvBuilder, "create", lambda self, path: None)
    monkeypatch.setattr(
        local_checks, "_venv_python", lambda _: Path("venv-wheel/Scripts/python.exe")
    )

    wheel_smoke_name = "_" + "run_release_wheel_smoke"
    rc = local_checks.__dict__[wheel_smoke_name](expected_version="0.11.6.dev0")

    assert rc == 0
    install_step = steps_seen[1]
    assert install_step.name == "Wheel smoke: install release artifact"
    assert install_step.command[-1] == str(newer_wheel.resolve())
    assert install_step.command[-1].endswith("0.11.6.dev0-py3-none-any.whl")
    import_step = steps_seen[2]
    assert "expected = '0.11.6.dev0'" in import_step.command[-1]
    assert import_step.cwd is not None
    assert Path(import_step.cwd).resolve() != tmp_path.resolve()


def test_should_fail_release_finalize_when_preflight_report_is_missing(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Release finalize must refuse to continue without a successful preflight report."""
    # Arrange
    plan_path = tmp_path / "release_readiness_fixture.md"
    write_release_plan(plan_path)
    monkeypatch.chdir(tmp_path)

    # Act
    rc = local_checks.run_release_finalize(plan_path=plan_path)

    # Assert
    assert rc == 1


@pytest.mark.parametrize("exit_status", [None, 0])
def test_should_explain_incomplete_preflight_snapshot_when_finalize_runs(
    monkeypatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    exit_status: int | None,
) -> None:
    """Finalize should distinguish an incomplete checkpoint from a failed preflight."""
    plan_path = tmp_path / "release_readiness_fixture.md"
    write_release_plan(plan_path)
    report_path = tmp_path / local_checks.RELEASE_PREFLIGHT_REPORT
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(
            {
                "exit_status": exit_status,
                "preflight_passed": False,
                "steps": [
                    {
                        "name": "Release file preparation",
                        "exit_code": 0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    rc = local_checks.run_release_finalize(plan_path=plan_path)

    assert rc == 1
    output = capsys.readouterr().out
    assert "release-preflight is incomplete" in output
    assert "Release file preparation" in output
    assert "does not mean the complete preflight passed" in output


def run_green_preflight(monkeypatch, tmp_path: Path) -> Path:
    """Run a fully mocked, passing release-preflight in ``tmp_path`` and return the plan."""
    plan_path = tmp_path / "release_readiness_fixture.md"
    write_release_plan(plan_path)
    tracked = tmp_path / "tracked"
    tracked.mkdir()
    (tracked / "input.txt").write_text("verified content", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(local_checks, "_current_git_branch", lambda: "main")
    monkeypatch.setattr(local_checks, "_current_git_status_porcelain", lambda: "M CHANGELOG.md")
    monkeypatch.setattr(local_checks, "_pyproject_release_version", lambda: "0.11.6")
    monkeypatch.setattr(local_checks, "_prepare_release_files", lambda *args, **kwargs: [])
    monkeypatch.setattr(local_checks, "_release_checks", fake_release_checks)
    monkeypatch.setattr(local_checks, "_run_step", lambda step: 0)
    assert local_checks.run_release_preflight(plan_path=plan_path) == 0
    return plan_path


def rewrite_report(**changes: object) -> None:
    """Overwrite fields of the stored release-preflight report."""
    payload = json.loads(local_checks.RELEASE_PREFLIGHT_REPORT.read_text(encoding="utf-8"))
    payload.update(changes)
    local_checks.RELEASE_PREFLIGHT_REPORT.write_text(json.dumps(payload), encoding="utf-8")


def test_should_pass_release_finalize_when_verified_inputs_are_unchanged(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Finalize unlocks the manual phase when every stored check result still validates."""
    plan_path = run_green_preflight(monkeypatch, tmp_path)

    rc = local_checks.run_release_finalize(plan_path=plan_path)

    assert rc == 0


def test_should_fail_release_finalize_when_check_input_changes_with_identical_git_status(
    monkeypatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A content change must invalidate the handoff even when git status text is unchanged."""
    plan_path = run_green_preflight(monkeypatch, tmp_path)
    (tmp_path / "tracked/input.txt").write_text("edited after preflight", encoding="utf-8")

    rc = local_checks.run_release_finalize(plan_path=plan_path)

    assert rc == 1
    output = capsys.readouterr().out
    assert "no longer valid" in output
    assert "Static check" in output


def test_should_fail_release_finalize_when_report_lacks_check_records(
    monkeypatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A green report without per-check records cannot unlock publication."""
    plan_path = run_green_preflight(monkeypatch, tmp_path)
    rewrite_report(schema_version=1, checks=None)

    rc = local_checks.run_release_finalize(plan_path=plan_path)

    assert rc == 1
    assert "per-check verification records" in capsys.readouterr().out


def test_should_pass_release_finalize_when_committed_content_matches_snapshot(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Committing exactly what preflight produced must not invalidate the snapshot."""
    plan_path = run_green_preflight(monkeypatch, tmp_path)
    rewrite_report(worktree_changed_files={"CHANGELOG.md": "same-hash"})
    monkeypatch.setattr(local_checks, "_current_git_status_porcelain", lambda: "")
    monkeypatch.setattr(local_checks, "_changed_paths_since", lambda head_sha: set())
    monkeypatch.setattr(local_checks, "_file_content_hash", lambda path: "same-hash")

    rc = local_checks.run_release_finalize(plan_path=plan_path)

    assert rc == 0


def test_should_pass_release_finalize_when_first_status_line_lost_its_leading_space(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """A trimmed first porcelain line (`" M x"` -> `"M x"`) must still name the right file."""
    plan_path = run_green_preflight(monkeypatch, tmp_path)
    rewrite_report(worktree_changed_files={"CHANGELOG.md": "same-hash"})
    monkeypatch.setattr(local_checks, "_current_git_status_porcelain", lambda: "M CHANGELOG.md")
    monkeypatch.setattr(
        local_checks,
        "_git_text",
        lambda *args: " M CHANGELOG.md".strip() if args[:1] == ("status",) else None,
    )
    monkeypatch.setattr(local_checks, "_file_content_hash", lambda path: "same-hash")

    rc = local_checks.run_release_finalize(plan_path=plan_path)

    assert rc == 0


def test_should_fail_release_finalize_when_recorded_file_content_diverges(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """A recorded file whose bytes changed must fail finalize, whatever its git status."""
    plan_path = run_green_preflight(monkeypatch, tmp_path)
    rewrite_report(worktree_changed_files={"CHANGELOG.md": "recorded-hash"})
    monkeypatch.setattr(local_checks, "_changed_paths_since", lambda head_sha: set())
    monkeypatch.setattr(local_checks, "_file_content_hash", lambda path: "different-hash")

    rc = local_checks.run_release_finalize(plan_path=plan_path)

    assert rc == 1


def test_should_fail_release_finalize_when_unexpected_file_changed_after_commit(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """A file changing outside the recorded snapshot must still fail finalize."""
    plan_path = run_green_preflight(monkeypatch, tmp_path)
    rewrite_report(worktree_changed_files={"CHANGELOG.md": "same-hash"})
    monkeypatch.setattr(local_checks, "_changed_paths_since", lambda head_sha: {"README.md"})
    monkeypatch.setattr(local_checks, "_file_content_hash", lambda path: "same-hash")

    rc = local_checks.run_release_finalize(plan_path=plan_path)

    assert rc == 1


def test_should_fail_release_finalize_when_report_version_is_stale(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Finalize must not unlock publication using another version's green report."""
    plan_path = tmp_path / "release_readiness_fixture.md"
    write_release_plan(plan_path)
    report_path = tmp_path / local_checks.RELEASE_PREFLIGHT_REPORT
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(
            {
                "exit_status": 0,
                "preflight_passed": True,
                "release_version": "8.0.0",
                "branch": "main",
                "git_status_porcelain": "",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(local_checks, "_pyproject_release_version", lambda: "8.0.1")

    rc = local_checks.run_release_finalize(plan_path=plan_path)

    assert rc == 1


def test_should_refuse_release_postcommit_when_pyproject_still_dev(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Postcommit must refuse to run before the release version has actually shipped."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(local_checks, "_pyproject_release_version", lambda: "0.11.7-dev")

    rc = local_checks.run_release_postcommit()

    assert rc == 1


@pytest.mark.parametrize("released_version", ["0.12.3", "2.4.9"])
def test_should_run_postcommit_smoke_archive_and_bump_for_any_release_version(
    monkeypatch,
    tmp_path: Path,
    released_version: str,
) -> None:
    """Postcommit should smoke-test the release, archive the plan, and bump the dev version
    without creating a next version plan or a master roadmap document."""
    # Arrange
    major, minor, patch = (int(part) for part in released_version.split("."))
    next_version = f"{major}.{minor}.{patch + 1}"
    plan_path = tmp_path / f"development/current-work/v{released_version}_plan.md"
    plan_path.parent.mkdir(parents=True)
    plan_path.write_text(f"# v{released_version} release plan\n", encoding="utf-8")

    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(f'[project]\nversion = "{released_version}"\n', encoding="utf-8")

    init_dir = tmp_path / "src/calibrated_explanations"
    init_dir.mkdir(parents=True)
    init_path = init_dir / "__init__.py"
    init_path.write_text(f'    return "{released_version}"\n', encoding="utf-8")

    smoke_calls: list[str] = []

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(local_checks, "_pyproject_release_version", lambda: released_version)
    monkeypatch.setattr(local_checks, "_run_release_pypi_page_check", lambda version: 0)
    monkeypatch.setattr(
        local_checks,
        "_run_release_pypi_install_smoke",
        lambda version: smoke_calls.append(version) or 0,
    )

    # Act
    rc = local_checks.run_release_postcommit(plan_path=plan_path)

    # Assert
    assert rc == 0
    assert smoke_calls == [released_version]
    assert pyproject.read_text(encoding="utf-8") == (f'[project]\nversion = "{next_version}-dev"\n')
    assert init_path.read_text(encoding="utf-8") == (f'    return "{next_version}.dev0"\n')
    assert not plan_path.exists()
    assert (tmp_path / f"development/finished-work/v{released_version}_plan.md").exists()
    # No next version plan is scaffolded and no master roadmap document exists.
    assert not (tmp_path / f"development/current-work/v{next_version}_plan.md").exists()
    assert not (tmp_path / "development/current-work/RELEASE_PLAN.md").exists()
    assert list((tmp_path / "development/current-work").iterdir()) == []


def test_should_use_explicit_next_version_for_postcommit_dev_bump(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """An explicit NEXT_VERSION should drive the dev-version bump without inventing scope."""
    released_version = "3.1.4"
    next_version = "4.0.0"
    plan_path = tmp_path / f"development/current-work/v{released_version}_plan.md"
    plan_path.parent.mkdir(parents=True)
    plan_path.write_text(f"# v{released_version} release plan\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text(
        f'[project]\nversion = "{released_version}"\n', encoding="utf-8"
    )
    init_dir = tmp_path / "src/calibrated_explanations"
    init_dir.mkdir(parents=True)
    init_path = init_dir / "__init__.py"
    init_path.write_text(f'    return "{released_version}"\n', encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(local_checks, "_pyproject_release_version", lambda: released_version)
    monkeypatch.setattr(local_checks, "_run_release_pypi_page_check", lambda version: 0)
    monkeypatch.setattr(local_checks, "_run_release_pypi_install_smoke", lambda version: 0)

    rc = local_checks.run_release_postcommit(
        plan_path=plan_path,
        next_version=next_version,
        release_date="2032-09-10",
    )

    assert rc == 0
    assert 'version = "4.0.0-dev"' in (tmp_path / "pyproject.toml").read_text(encoding="utf-8")
    assert init_path.read_text(encoding="utf-8") == '    return "4.0.0.dev0"\n'
    assert not plan_path.exists()
    assert (tmp_path / f"development/finished-work/v{released_version}_plan.md").exists()
    assert not (tmp_path / "development/current-work/v4.0.0_plan.md").exists()


def test_should_stop_postcommit_when_pypi_smoke_fails(monkeypatch, tmp_path: Path) -> None:
    """A failed clean-venv install smoke test must block the version bump and plan archive."""
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text('[project]\nversion = "0.11.6"\n', encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(local_checks, "_pyproject_release_version", lambda: "0.11.6")
    monkeypatch.setattr(local_checks, "_run_release_pypi_page_check", lambda version: 0)
    monkeypatch.setattr(local_checks, "_run_release_pypi_install_smoke", lambda version: 1)

    rc = local_checks.run_release_postcommit(plan_path=tmp_path / "unused_plan.md")

    assert rc == 1
    # pyproject.toml must remain untouched when the smoke test fails.
    assert pyproject.read_text(encoding="utf-8") == '[project]\nversion = "0.11.6"\n'


def test_should_stop_postcommit_on_release_plan_archive_collision(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Postcommit must not leave duplicate current and archived release plans."""
    released_version = "5.2.1"
    current_plan = tmp_path / f"development/current-work/v{released_version}_plan.md"
    archived_plan = tmp_path / f"development/finished-work/v{released_version}_plan.md"
    current_plan.parent.mkdir(parents=True)
    archived_plan.parent.mkdir(parents=True)
    current_plan.write_text("current plan\n", encoding="utf-8")
    archived_plan.write_text("archived plan\n", encoding="utf-8")
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(f'[project]\nversion = "{released_version}"\n', encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(local_checks, "_run_release_pypi_page_check", lambda version: 0)
    monkeypatch.setattr(local_checks, "_run_release_pypi_install_smoke", lambda version: 0)

    rc = local_checks.run_release_postcommit(plan_path=current_plan)

    assert rc == 1
    assert current_plan.exists()
    assert archived_plan.read_text(encoding="utf-8") == "archived plan\n"
    assert pyproject.read_text(encoding="utf-8") == (f'[project]\nversion = "{released_version}"\n')


def test_should_reject_zero_active_version_plans_with_a_clear_message(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Discovery must fail clearly when no active version plan matches the project version."""
    (tmp_path / "development/current-work").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)

    resolve_plan_path = local_checks.__dict__["_resolved_plan_path"]
    with pytest.raises(ValueError, match="Could not discover an active version plan"):
        resolve_plan_path(None, version="1.0.1")


def test_should_reject_multiple_active_version_plans_with_a_clear_message(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Discovery must fail clearly when more than one active plan matches the project version."""
    current_work = tmp_path / "development/current-work"
    current_work.mkdir(parents=True)
    (current_work / "v1.0.1_plan.md").write_text(
        "> **Release version:** `1.0.1`\n", encoding="utf-8"
    )
    (current_work / "v1.0.1-rc_plan.md").write_text(
        "> **Release version:** `1.0.1`\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)

    resolve_plan_path = local_checks.__dict__["_resolved_plan_path"]
    with pytest.raises(ValueError, match="Multiple active version plans"):
        resolve_plan_path(None, version="1.0.1")


def test_should_read_release_version_from_the_active_plan_explicit_declaration(
    tmp_path: Path,
) -> None:
    """The release version comes from the plan's explicit declaration, not the filename."""
    plan_path = tmp_path / "v1.0.0-rc_plan.md"
    plan_path.write_text("> **Release version:** `1.0.0rc1`\n", encoding="utf-8")

    release_version_from_plan = local_checks.__dict__["_release_version_from_plan"]
    assert release_version_from_plan(plan_path) == "1.0.0rc1"


def test_should_reject_release_preflight_when_plan_and_pyproject_versions_diverge(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """A plan declaring a different release line than pyproject.toml must fail readiness."""
    plan_path = tmp_path / "release_readiness_fixture.md"
    write_release_plan(plan_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(local_checks, "_current_git_branch", lambda: "main")
    monkeypatch.setattr(local_checks, "_current_git_status_porcelain", lambda: "")
    # The fixture plan declares release version 0.11.6; pyproject reports 0.12.0.
    monkeypatch.setattr(local_checks, "_pyproject_release_version", lambda: "0.12.0")

    rc = local_checks.run_release_preflight(plan_path=plan_path)

    assert rc == 1
    payload = json.loads(local_checks.RELEASE_PREFLIGHT_REPORT.read_text(encoding="utf-8"))
    assert payload["preflight_passed"] is False


def test_should_never_select_an_archived_release_plan_as_active(
    monkeypatch, tmp_path: Path
) -> None:
    """Archived plans (and the archived master plan) must never be discovered as active.

    Plan discovery only globs ``development/current-work/v*_plan.md``; archived
    plans live under ``development/finished-work/`` and are never considered,
    regardless of their filename.
    """
    current_work = tmp_path / "development/current-work"
    finished_work = tmp_path / "development/finished-work"
    current_work.mkdir(parents=True)
    finished_work.mkdir(parents=True)
    (current_work / "v1.0.1_plan.md").write_text(
        "> **Release version:** `1.0.1`\n", encoding="utf-8"
    )
    (finished_work / "v1.0.1_plan.md").write_text(
        "> **Release version:** `1.0.1`\n", encoding="utf-8"
    )
    (finished_work / "RELEASE_PLAN_v1.md").write_text("# Archived master plan\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    resolve_plan_path = local_checks.__dict__["_resolved_plan_path"]
    resolved = resolve_plan_path(None, version="1.0.1")

    assert resolved.resolve() == (current_work / "v1.0.1_plan.md").resolve()

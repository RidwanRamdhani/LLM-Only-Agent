from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import cli
from llm import llm_app as app


CONFIG = app.Config(api_key="test-key")


TASKS = (
    app.Task("A", "High", 1, 120),
    app.Task("B", "Medium", 3, 60),
)


def test_load_json_list_uses_default_remaining(tmp_path: Path) -> None:
    path = tmp_path / "tasks.json"
    path.write_text(
        json.dumps(
            [
                {
                    "id": "A",
                    "priority": "High",
                    "due_in_days": 1,
                    "duration_min": 30,
                }
            ]
        ),
        encoding="utf-8",
    )

    remaining, tasks = cli.load_input(path)

    assert remaining == 180
    assert len(tasks) == 1
    assert tasks[0].name == "A"


def test_load_json_object_with_remaining_and_status(tmp_path: Path) -> None:
    path = tmp_path / "tasks.json"
    path.write_text(
        json.dumps(
            {
                "remaining_min": 60,
                "tasks": [
                    {
                        "id": "A",
                        "name": "Laporan mingguan",
                        "priority": "High",
                        "due_in_days": 1,
                        "duration_min": 120,
                        "status": "Scheduled",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    remaining, tasks = cli.load_input(path)

    assert remaining == 60
    assert tasks[0].name == "Laporan mingguan"
    assert tasks[0].status == "Scheduled"


def test_load_json_missing_field(tmp_path: Path) -> None:
    path = tmp_path / "tasks.json"
    path.write_text(
        json.dumps([{"id": "A", "priority": "High", "due_in_days": 1}]),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duration_min"):
        cli.load_input(path)


def test_load_json_bad_priority(tmp_path: Path) -> None:
    path = tmp_path / "tasks.json"
    path.write_text(
        json.dumps(
            [
                {
                    "id": "A",
                    "priority": "Urgent",
                    "due_in_days": 1,
                    "duration_min": 30,
                }
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="priority"):
        cli.load_input(path)


def test_cli_main_loads_json_and_calls_one_shot_runner(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "tasks.json"
    path.write_text(
        json.dumps(
            {
                "remaining_min": 90,
                "tasks": [
                    {
                        "id": "A",
                        "priority": "High",
                        "due_in_days": 1,
                        "duration_min": 60,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(cli, "_load_env_files", lambda: None)
    monkeypatch.setattr(
        cli.Config,
        "from_env",
        classmethod(lambda cls: CONFIG),
    )
    monkeypatch.setattr(cli, "_build_client", lambda config: "fake-client")

    captured: dict[str, Any] = {}

    def fake_run_manual_once(
        config: app.Config,
        tasks: tuple[app.Task, ...],
        remaining_min: int,
        **kwargs: Any,
    ) -> int:
        captured["config"] = config
        captured["tasks"] = tasks
        captured["remaining_min"] = remaining_min
        captured["kwargs"] = kwargs
        return 0

    monkeypatch.setattr(cli, "run_manual_once", fake_run_manual_once)

    assert cli.main([str(path)]) == 0
    assert captured["config"] is CONFIG
    assert [task.id for task in captured["tasks"]] == ["A"]
    assert captured["remaining_min"] == 90
    assert captured["kwargs"]["variant"] == "structured"
    assert captured["kwargs"]["client"] == "fake-client"
    assert captured["kwargs"]["scenario"] == "manual-json"


def test_cli_main_interactive_uses_flag_remaining_and_variant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "_load_env_files", lambda: None)
    monkeypatch.setattr(
        cli.Config,
        "from_env",
        classmethod(lambda cls: CONFIG),
    )
    monkeypatch.setattr(cli, "_build_client", lambda config: "fake-client")
    monkeypatch.setattr(cli, "read_interactive", lambda *args, **kwargs: TASKS)

    captured: dict[str, Any] = {}

    def fake_run_manual_once(
        config: app.Config,
        tasks: tuple[app.Task, ...],
        remaining_min: int,
        **kwargs: Any,
    ) -> int:
        captured["tasks"] = tasks
        captured["remaining_min"] = remaining_min
        captured["kwargs"] = kwargs
        return 0

    monkeypatch.setattr(cli, "run_manual_once", fake_run_manual_once)

    assert (
        cli.main(["--remaining", "60", "--variant", "basic"])
        == 0
    )
    assert [task.id for task in captured["tasks"]] == ["A", "B"]
    assert captured["remaining_min"] == 60
    assert captured["kwargs"]["variant"] == "basic"
    assert captured["kwargs"]["scenario"] == "interactive"


def test_cli_main_bad_json_returns_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "tasks.json"
    path.write_text("{not valid json", encoding="utf-8")

    monkeypatch.setattr(cli, "_load_env_files", lambda: None)
    monkeypatch.setattr(
        cli.Config,
        "from_env",
        classmethod(lambda cls: CONFIG),
    )
    monkeypatch.setattr(cli, "_build_client", lambda config: "fake-client")

    assert cli.main([str(path)]) == 2
    assert "Gagal membaca input" in capsys.readouterr().out


def test_cli_main_without_tasks_returns_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "_load_env_files", lambda: None)
    monkeypatch.setattr(
        cli.Config,
        "from_env",
        classmethod(lambda cls: CONFIG),
    )
    monkeypatch.setattr(cli, "_build_client", lambda config: "fake-client")
    monkeypatch.setattr(cli, "read_interactive", lambda *args, **kwargs: ())

    assert cli.main([]) == 2
    assert "Tidak ada task" in capsys.readouterr().out

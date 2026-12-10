from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from llm import llm_app as app


CONFIG = app.Config(api_key="test-key")

TASKS_71 = (
    app.Task("A", "High", 1, 120),
    app.Task("B", "Medium", 3, 60),
    app.Task("C", "Low", 7, 30),
)

TASKS_72 = (
    app.Task("A", "High", 1, 120, status="Scheduled"),
    app.Task("B", "Medium", 3, 60),
    app.Task("C", "Low", 7, 30),
    app.Task("D", "High", 1, 60),
)


class FakeUsage:
    def __init__(self, prompt_tokens: int = 11, completion_tokens: int = 22) -> None:
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens


class FakeMessage:
    def __init__(self, content: str) -> None:
        self.content = content


class FakeChoice:
    def __init__(self, content: str, finish_reason: str | None = "stop") -> None:
        self.message = FakeMessage(content)
        self.finish_reason = finish_reason


class FakeResponse:
    def __init__(
        self,
        content: str = "ok",
        finish_reason: str | None = "stop",
        model: str = "fake-model",
    ) -> None:
        self.model = model
        self.choices = [FakeChoice(content, finish_reason)]
        self.usage = FakeUsage()

    def model_dump(self) -> dict[str, Any]:
        return {"id": "fake", "model": self.model}


class FakeClient:
    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []
        self.chat = self
        self.completions = self

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class FakeStatusError(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"status {status_code}")
        self.status_code = status_code


def test_basic_prompt_contains_canonical_tasks_and_available_time() -> None:
    prompt = app.build_prompt("basic", TASKS_71, 180)

    assert "I have 180 minutes available." in prompt
    assert "- A: priority=High, due_in_days=1, duration_min=120" in prompt
    assert "- B: priority=Medium, due_in_days=3, duration_min=60" in prompt
    assert "- C: priority=Low, due_in_days=7, duration_min=30" in prompt
    assert "Rules:" not in prompt
    assert "status=" not in prompt


def test_structured_prompt_contains_rules() -> None:
    prompt = app.build_prompt("structured", TASKS_71, 180)

    assert "Order tasks by priority (High > Medium > Low)" in prompt
    assert "Do not split a task" in prompt
    assert "must not exceed 180 minutes" in prompt
    assert "Postpone any task that does not fit" in prompt
    assert "Scheduled/Postponed" in prompt


def test_update_prompt_includes_state_for_both_variants() -> None:
    for variant in ("basic", "structured"):
        prompt = app.build_prompt(variant, TASKS_72, 60)

        assert "The original available time was 180 minutes." in prompt
        assert "A is already scheduled for 120 minutes, so 60 minutes remain." in prompt
        assert "Do not schedule A again." in prompt
        assert "- A: priority=High, due_in_days=1, duration_min=120, status=Scheduled" in prompt
        assert "- D: priority=High, due_in_days=1, duration_min=60, status=Pending" in prompt

    structured = app.build_prompt("structured", TASKS_72, 60)
    assert "Keep A scheduled; do not schedule it again." in structured
    assert "must not exceed 180 minutes" in structured
    assert "Only 60 minutes remain" in structured
    assert "Show the full schedule including A" in structured


def test_basic_update_prompt_has_no_rule_block() -> None:
    prompt = app.build_prompt("basic", TASKS_72, 60)

    assert "Create an updated task schedule." in prompt
    assert "Rules:" not in prompt
    assert "Keep A scheduled" not in prompt


def test_build_prompt_rejects_unknown_variant() -> None:
    with pytest.raises(ValueError, match="unknown prompt variant"):
        app.build_prompt("freeform", TASKS_71, 180)  # type: ignore[arg-type]


def test_build_prompt_rejects_duplicate_task_ids() -> None:
    tasks = (
        app.Task("A", "High", 1, 120),
        app.Task("A", "Low", 7, 30),
    )
    with pytest.raises(ValueError, match="duplicate task id"):
        app.build_prompt("basic", tasks, 180)


def test_call_llm_sends_one_user_message_without_tools() -> None:
    client = FakeClient([FakeResponse()])

    response = app.call_llm("hello", CONFIG, client=client, sleep_fn=lambda _: None)

    assert response.attempts == 1
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["messages"] == [{"role": "user", "content": "hello"}]
    assert "tools" not in call
    assert "tool_choice" not in call
    assert "system" not in [message["role"] for message in call["messages"]]
    assert call["temperature"] == 0.2
    assert call["top_p"] == 0.95
    assert call["max_tokens"] == 800
    assert call["timeout"] == 60.0


def test_call_llm_returns_metadata() -> None:
    client = FakeClient([FakeResponse(content="schedule", finish_reason="stop")])

    response = app.call_llm("hello", CONFIG, client=client, sleep_fn=lambda _: None)

    assert response.text == "schedule"
    assert response.model == "fake-model"
    assert response.finish_reason == "stop"
    assert response.prompt_tokens == 11
    assert response.completion_tokens == 22
    assert response.latency_ms >= 0
    assert response.raw == {"id": "fake", "model": "fake-model"}


def test_call_llm_retries_429_then_succeeds() -> None:
    sleeps: list[float] = []
    client = FakeClient([FakeStatusError(429), FakeResponse(content="done")])

    response = app.call_llm("hello", CONFIG, client=client, sleep_fn=sleeps.append)

    assert response.text == "done"
    assert response.attempts == 2
    assert len(client.calls) == 2
    assert len(sleeps) == 1
    assert sleeps[0] >= 2.0


def test_call_llm_stops_after_three_attempts() -> None:
    sleeps: list[float] = []
    client = FakeClient(
        [FakeStatusError(429), FakeStatusError(500), FakeStatusError(503)]
    )

    with pytest.raises(app.LLMError) as excinfo:
        app.call_llm("hello", CONFIG, client=client, sleep_fn=sleeps.append)

    assert "after 3 attempts" in str(excinfo.value)
    assert excinfo.value.attempts == 3
    assert len(client.calls) == 3
    assert len(sleeps) == 2


def test_call_llm_does_not_retry_401() -> None:
    sleeps: list[float] = []
    client = FakeClient([FakeStatusError(401), FakeResponse(content="never")])

    with pytest.raises(app.LLMError, match="status 401"):
        app.call_llm("hello", CONFIG, client=client, sleep_fn=sleeps.append)

    assert len(client.calls) == 1
    assert sleeps == []


def test_call_llm_retries_empty_response_once() -> None:
    sleeps: list[float] = []
    client = FakeClient([FakeResponse(content="   "), FakeResponse(content="done")])

    response = app.call_llm("hello", CONFIG, client=client, sleep_fn=sleeps.append)

    assert response.text == "done"
    assert response.attempts == 2
    assert len(client.calls) == 2
    assert len(sleeps) == 1


def test_call_llm_fails_after_two_empty_responses() -> None:
    sleeps: list[float] = []
    client = FakeClient(
        [
            FakeResponse(content="", finish_reason="length"),
            FakeResponse(content="", finish_reason="length"),
        ]
    )

    with pytest.raises(app.LLMError, match="empty response") as excinfo:
        app.call_llm("hello", CONFIG, client=client, sleep_fn=sleeps.append)

    assert len(client.calls) == 2
    assert len(sleeps) == 1
    assert excinfo.value.finish_reason == "length"
    assert excinfo.value.raw == {"id": "fake", "model": "fake-model"}


def _fake_success() -> app.LLMResponse:
    return app.LLMResponse(
        text="ok",
        model="fake-model",
        finish_reason="stop",
        prompt_tokens=1,
        completion_tokens=2,
        latency_ms=5,
        attempts=1,
        raw={},
    )


def test_run_experiment_logs_failure_and_continues(tmp_path: Path) -> None:
    calls = {"count": 0}

    def fake_call(prompt: str, config: app.Config, **kwargs: Any) -> app.LLMResponse:
        calls["count"] += 1
        if calls["count"] == 1:
            raise app.LLMError("boom", attempts=3)
        return _fake_success()

    exit_code = app.run_experiment(
        CONFIG,
        log_dir=tmp_path,
        call_fn=fake_call,
        sleep_fn=lambda _: None,
    )

    assert exit_code == 0
    assert calls["count"] == 12

    log_files = list(tmp_path.glob("*.jsonl"))
    assert len(log_files) == 1
    log_text = log_files[0].read_text(encoding="utf-8")
    records = [json.loads(line) for line in log_text.splitlines()]
    assert len(records) == 12
    assert sum(1 for record in records if record["error"]) == 1
    assert records[0]["error"]
    assert records[1]["error"] is None
    assert records[0]["run_id"]
    assert records[0]["variant"] == "basic"
    assert records[1]["variant"] == "structured"
    assert len(records[0]["prompt_sha256"]) == 64
    assert records[0]["prompt_sha256"] != records[1]["prompt_sha256"]
    assert records[1]["prompt"] == app.build_prompt(
        "structured", app.SCENARIO_71.tasks, app.SCENARIO_71.available_min
    )
    assert records[1]["temperature"] == 0.2
    assert records[1]["top_p"] == 0.95
    assert records[1]["max_tokens"] == 800
    assert "test-key" not in log_text


def test_run_experiment_uses_call_llm_with_injected_client(tmp_path: Path) -> None:
    client = FakeClient([FakeResponse(content="schedule") for _ in range(12)])

    exit_code = app.run_experiment(
        CONFIG,
        log_dir=tmp_path,
        client=client,
        sleep_fn=lambda _: None,
    )

    assert exit_code == 0
    assert len(client.calls) == 12
    log_files = list(tmp_path.glob("*.jsonl"))
    records = [
        json.loads(line)
        for line in log_files[0].read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == 12
    assert all(record["response"] == "schedule" for record in records)
    assert all(record["attempts"] == 1 for record in records)


def test_run_experiment_delays_between_runs(tmp_path: Path) -> None:
    sleeps: list[float] = []
    client = FakeClient([FakeResponse(content="ok") for _ in range(6)])

    exit_code = app.run_experiment(
        CONFIG,
        scenarios=(app.SCENARIO_71,),
        log_dir=tmp_path,
        client=client,
        sleep_fn=sleeps.append,
        delay_s=2.5,
    )

    assert exit_code == 0
    assert sleeps == [2.5] * 5


def test_run_experiment_all_failed_returns_nonzero(tmp_path: Path) -> None:
    def always_fail(prompt: str, config: app.Config, **kwargs: Any) -> app.LLMResponse:
        raise app.LLMError("boom", attempts=3)

    exit_code = app.run_experiment(
        CONFIG,
        scenarios=(app.SCENARIO_71,),
        log_dir=tmp_path,
        call_fn=always_fail,
        sleep_fn=lambda _: None,
    )

    assert exit_code == 1
    log_files = list(tmp_path.glob("*.jsonl"))
    assert len(log_files) == 1
    records = [
        json.loads(line)
        for line in log_files[0].read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == 6
    assert all(record["error"] for record in records)


def test_run_experiment_records_truncated_response_as_failure(
    tmp_path: Path,
) -> None:
    def truncated(prompt: str, config: app.Config, **kwargs: Any) -> app.LLMResponse:
        return app.LLMResponse(
            text="partial",
            model="fake-model",
            finish_reason="length",
            prompt_tokens=1,
            completion_tokens=800,
            latency_ms=5,
            attempts=1,
            raw={},
        )

    exit_code = app.run_experiment(
        CONFIG,
        scenarios=(app.SCENARIO_71,),
        log_dir=tmp_path,
        call_fn=truncated,
        sleep_fn=lambda _: None,
    )

    assert exit_code == 1
    log_files = list(tmp_path.glob("*.jsonl"))
    records = [
        json.loads(line)
        for line in log_files[0].read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == 6
    assert all(
        record["error"] == "truncated response (finish_reason=length)"
        for record in records
    )
    assert all(record["response"] == "partial" for record in records)


def test_config_from_env_uses_defaults() -> None:
    config = app.Config.from_env({"LLM_API_KEY": "secret"})

    assert config.base_url == "https://openrouter.ai/api/v1"
    assert config.model == "google/gemma-4-26b-a4b-it:free"
    assert config.api_key == "secret"
    assert config.temperature == 0.2
    assert config.top_p == 0.95
    assert config.max_tokens == 800
    assert config.timeout_s == 60.0


def test_config_from_env_reads_generation_overrides() -> None:
    config = app.Config.from_env(
        {
            "LLM_API_KEY": "secret",
            "LLM_TEMPERATURE": "0.0",
            "LLM_TOP_P": "0.9",
            "LLM_MAX_TOKENS": "2000",
            "LLM_TIMEOUT_S": "30",
        }
    )

    assert config.temperature == 0.0
    assert config.top_p == 0.9
    assert config.max_tokens == 2000
    assert config.timeout_s == 30.0


def test_config_from_env_rejects_invalid_max_tokens() -> None:
    with pytest.raises(app.ConfigError, match="LLM_MAX_TOKENS"):
        app.Config.from_env(
            {"LLM_API_KEY": "secret", "LLM_MAX_TOKENS": "many"}
        )


def test_config_from_env_requires_api_key() -> None:
    with pytest.raises(app.ConfigError, match="LLM_API_KEY"):
        app.Config.from_env({})


def test_config_repr_does_not_leak_api_key() -> None:
    config = app.Config(api_key="super-secret")

    assert "super-secret" not in repr(config)


def test_main_returns_config_error_when_config_invalid(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app, "_load_env_files", lambda: None)

    def raise_config_error(cls: type[app.Config]) -> app.Config:
        raise app.ConfigError("missing key")

    monkeypatch.setattr(app.Config, "from_env", classmethod(raise_config_error))

    assert app.main([]) == 2


def test_main_builds_client_and_runs_experiment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app, "_load_env_files", lambda: None)
    monkeypatch.setattr(
        app.Config,
        "from_env",
        classmethod(lambda cls: CONFIG),
    )
    fake_client = object()
    monkeypatch.setattr(app, "_build_client", lambda config: fake_client)

    captured: dict[str, Any] = {}

    def fake_run_experiment(
        config: app.Config,
        *,
        client: Any = None,
        **kwargs: Any,
    ) -> int:
        captured["config"] = config
        captured["client"] = client
        return 0

    monkeypatch.setattr(app, "run_experiment", fake_run_experiment)

    assert app.main([]) == 0
    assert captured["config"] is CONFIG
    assert captured["client"] is fake_client


def test_main_dispatches_interactive_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app, "_load_env_files", lambda: None)
    monkeypatch.setattr(
        app.Config,
        "from_env",
        classmethod(lambda cls: CONFIG),
    )
    fake_client = object()
    monkeypatch.setattr(app, "_build_client", lambda config: fake_client)

    captured: dict[str, Any] = {}

    def fake_run_interactive(
        config: app.Config,
        *,
        client: Any = None,
        variant: str | None = None,
        remaining_min: int | None = None,
        **kwargs: Any,
    ) -> int:
        captured["config"] = config
        captured["client"] = client
        captured["variant"] = variant
        captured["remaining_min"] = remaining_min
        return 0

    monkeypatch.setattr(app, "run_interactive", fake_run_interactive)

    assert (
        app.main(["--interactive", "--variant", "basic", "--remaining", "60"])
        == 0
    )
    assert captured["config"] is CONFIG
    assert captured["client"] is fake_client
    assert captured["variant"] == "basic"
    assert captured["remaining_min"] == 60


def test_main_rejects_variant_without_interactive() -> None:
    assert app.main(["--variant", "basic"]) == 2


def test_main_rejects_remaining_without_interactive() -> None:
    assert app.main(["--remaining", "60"]) == 2


def _input_from(responses: list[str]):
    iterator = iter(responses)

    def fake_input(prompt: str = "") -> str:
        try:
            return next(iterator)
        except StopIteration as exc:
            raise EOFError from exc

    return fake_input


def test_read_tasks_interactive_ends_on_empty_id() -> None:
    input_fn = _input_from(
        [
            "A",
            "",  # name falls back to id
            "High",
            "1",
            "120",
            "",  # status defaults to Pending
            "",  # empty id ends input
        ]
    )
    output: list[str] = []

    tasks = app.read_tasks_interactive(input_fn=input_fn, print_fn=output.append)

    assert len(tasks) == 1
    assert tasks[0].id == "A"
    assert tasks[0].name == "A"
    assert tasks[0].priority == "High"
    assert tasks[0].due_in_days == 1
    assert tasks[0].duration_min == 120
    assert tasks[0].status == "Pending"
    assert any("task A ditambahkan" in line for line in output)


def test_interactive_builds_one_shot_prompt_and_logs(tmp_path: Path) -> None:
    client = FakeClient([FakeResponse(content="A: 120, Scheduled")])
    output: list[str] = []
    input_fn = _input_from(
        [
            "A",
            "Laporan mingguan",
            "High",
            "1",
            "120",
            "",
            "",  # empty id ends input
        ]
    )

    exit_code = app.run_interactive(
        CONFIG,
        client=client,
        input_fn=input_fn,
        print_fn=output.append,
        log_dir=tmp_path,
        sleep_fn=lambda _: None,
        variant="structured",
        remaining_min=180,
    )

    assert exit_code == 0
    assert len(client.calls) == 1
    prompt = client.calls[0]["messages"][0]["content"]
    assert "I have 180 minutes available." in prompt
    assert "- A: priority=High, due_in_days=1, duration_min=120" in prompt
    assert "status=" not in prompt
    assert "Laporan mingguan" not in prompt  # name is display-only, not canonical

    log_files = list(tmp_path.glob("interactive-*.jsonl"))
    assert len(log_files) == 1
    record = json.loads(log_files[0].read_text(encoding="utf-8").splitlines()[0])
    assert record["scenario"] == "interactive"
    assert record["variant"] == "structured"
    assert record["response"] == "A: 120, Scheduled"
    assert record["error"] is None


def test_interactive_can_enter_already_scheduled_task(tmp_path: Path) -> None:
    client = FakeClient([FakeResponse(content="A and D scheduled")])
    input_fn = _input_from(
        [
            "A",
            "",
            "High",
            "1",
            "120",
            "Scheduled",
            "B",
            "",
            "Medium",
            "3",
            "60",
            "",
            "",  # empty id ends input
        ]
    )

    exit_code = app.run_interactive(
        CONFIG,
        client=client,
        input_fn=input_fn,
        print_fn=lambda *args, **kwargs: None,
        log_dir=tmp_path,
        sleep_fn=lambda _: None,
        variant="structured",
        remaining_min=60,
    )

    assert exit_code == 0
    prompt = client.calls[0]["messages"][0]["content"]
    assert "The original available time was 180 minutes." in prompt
    assert "A is already scheduled for 120 minutes, so 60 minutes remain." in prompt
    assert "- A: priority=High, due_in_days=1, duration_min=120, status=Scheduled" in prompt
    assert "- B: priority=Medium, due_in_days=3, duration_min=60, status=Pending" in prompt


def test_interactive_without_tasks_returns_input_error(tmp_path: Path) -> None:
    client = FakeClient([])
    output: list[str] = []

    exit_code = app.run_interactive(
        CONFIG,
        client=client,
        input_fn=_input_from([""]),
        print_fn=output.append,
        log_dir=tmp_path,
        sleep_fn=lambda _: None,
        remaining_min=180,
    )

    assert exit_code == 2
    assert len(client.calls) == 0
    assert any("Tidak ada task" in line for line in output)

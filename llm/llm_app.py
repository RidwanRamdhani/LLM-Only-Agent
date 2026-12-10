"""Version B - LLM-only task scheduling baseline.

Pipeline:
    user input -> build_prompt -> one LLM request -> text -> print/log -> done

There is no agent loop, no tool call, no conversation memory, and no mutable
environment. The program only has a fixed loop for the experiment variants and
a retry loop for temporary API errors. The goal lives entirely in the prompt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

# openai is imported lazily-friendly so prompt/retry tests can run offline.
try:
    from openai import OpenAI
except Exception:  # pragma: no cover - only when the dependency is missing
    OpenAI = None  # type: ignore[assignment]

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover - dotenv is optional

    def load_dotenv(*args: Any, **kwargs: Any) -> bool:
        return False


Variant = Literal["basic", "structured"]
Priority = Literal["High", "Medium", "Low"]
TaskStatus = Literal["Pending", "Scheduled", "Postponed"]

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "google/gemma-4-26b-a4b-it:free"
DEFAULT_TEMPERATURE = 0.2
DEFAULT_TOP_P = 0.95
DEFAULT_MAX_TOKENS = 800
DEFAULT_TIMEOUT_S = 60.0

MAX_ATTEMPTS = 3
MAX_EMPTY_RETRIES = 1
RETRYABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504})
NON_RETRYABLE_STATUS = frozenset({400, 401, 403, 404, 422})

VARIANTS: tuple[Variant, ...] = ("basic", "structured")
RUNS_PER_PROMPT = 3
PRIORITIES = ("High", "Medium", "Low")
STATUSES = ("Pending", "Scheduled", "Postponed")

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class LLMError(RuntimeError):
    """Technical failure from the LLM call (not a schedule-quality judgment)."""

    def __init__(
        self,
        message: str,
        *,
        attempts: int | None = None,
        text: str | None = None,
        finish_reason: str | None = None,
        raw: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.text = text
        self.finish_reason = finish_reason
        self.raw = raw


class ConfigError(LLMError):
    """Invalid or missing configuration."""


def _env_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = (env.get(name) or "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc


def _env_float(env: Mapping[str, str], name: str, default: float) -> float:
    raw = (env.get(name) or "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc


@dataclass(frozen=True)
class Config:
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    api_key: str = field(default="", repr=False)
    temperature: float = DEFAULT_TEMPERATURE
    top_p: float = DEFAULT_TOP_P
    max_tokens: int = DEFAULT_MAX_TOKENS
    timeout_s: float = DEFAULT_TIMEOUT_S
    seed: int | None = None

    def __post_init__(self) -> None:
        if not self.base_url.strip():
            raise ConfigError("LLM_BASE_URL must not be empty")
        if not self.model.strip():
            raise ConfigError("LLM_MODEL must not be empty")
        if not 0.0 <= self.temperature <= 2.0:
            raise ConfigError("temperature must be between 0.0 and 2.0")
        if not 0.0 < self.top_p <= 1.0:
            raise ConfigError("top_p must be between 0.0 and 1.0")
        if self.max_tokens <= 0:
            raise ConfigError("max_tokens must be positive")
        if self.timeout_s <= 0:
            raise ConfigError("timeout_s must be positive")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Config":
        env = os.environ if env is None else env

        api_key = (env.get("LLM_API_KEY") or "").strip()
        if not api_key:
            raise ConfigError(
                "LLM_API_KEY is not set. Copy llm/.env.example to llm/.env "
                "or export LLM_API_KEY."
            )

        seed_raw = (env.get("LLM_SEED") or "").strip()
        try:
            seed = int(seed_raw) if seed_raw else None
        except ValueError as exc:
            raise ConfigError(f"LLM_SEED must be an integer, got {seed_raw!r}") from exc

        return cls(
            base_url=(env.get("LLM_BASE_URL") or DEFAULT_BASE_URL).strip(),
            model=(env.get("LLM_MODEL") or DEFAULT_MODEL).strip(),
            api_key=api_key,
            temperature=_env_float(env, "LLM_TEMPERATURE", DEFAULT_TEMPERATURE),
            top_p=_env_float(env, "LLM_TOP_P", DEFAULT_TOP_P),
            max_tokens=_env_int(env, "LLM_MAX_TOKENS", DEFAULT_MAX_TOKENS),
            timeout_s=_env_float(env, "LLM_TIMEOUT_S", DEFAULT_TIMEOUT_S),
            seed=seed,
        )


@dataclass(frozen=True)
class Task:
    id: str
    priority: Priority
    due_in_days: int
    duration_min: int
    status: TaskStatus = "Pending"
    # Human-readable name is accepted for input/display parity with Version A.
    # It is intentionally not sent in the canonical prompt.
    name: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("task id must be a non-empty string")
        if self.priority not in PRIORITIES:
            raise ValueError(
                f"task {self.id!r}: priority must be one of {PRIORITIES}"
            )
        if isinstance(self.due_in_days, bool) or not isinstance(self.due_in_days, int):
            raise ValueError(f"task {self.id!r}: due_in_days must be an integer")
        if self.due_in_days < 0:
            raise ValueError(f"task {self.id!r}: due_in_days must be >= 0")
        if isinstance(self.duration_min, bool) or not isinstance(self.duration_min, int):
            raise ValueError(f"task {self.id!r}: duration_min must be an integer")
        if self.duration_min <= 0:
            raise ValueError(f"task {self.id!r}: duration_min must be positive")
        if self.status not in STATUSES:
            raise ValueError(f"task {self.id!r}: status must be one of {STATUSES}")
        if self.name is None:
            object.__setattr__(self, "name", self.id)
        elif not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"task {self.id!r}: name must be a non-empty string")


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    finish_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    latency_ms: int
    attempts: int
    raw: dict[str, Any]


@dataclass(frozen=True)
class Scenario:
    name: str
    tasks: tuple[Task, ...]
    available_min: int


SCENARIO_71 = Scenario(
    name="7.1",
    tasks=(
        Task("A", "High", 1, 120),
        Task("B", "Medium", 3, 60),
        Task("C", "Low", 7, 30),
    ),
    available_min=180,
)

# 7.2 is one explicit prompt rewrite: A is already scheduled and only 60
# minutes remain. Version B has no state, so this information must be included
# in the prompt rather than injected by the program.
SCENARIO_72 = Scenario(
    name="7.2",
    tasks=(
        Task("A", "High", 1, 120, status="Scheduled"),
        Task("B", "Medium", 3, 60),
        Task("C", "Low", 7, 30),
        Task("D", "High", 1, 60),
    ),
    available_min=60,
)

SCENARIOS: tuple[Scenario, ...] = (SCENARIO_71, SCENARIO_72)


def _validate_tasks(tasks: Sequence[Task]) -> None:
    seen: set[str] = set()
    for task in tasks:
        if task.id in seen:
            raise ValueError(f"duplicate task id: {task.id!r}")
        seen.add(task.id)


def _join_ids(ids: Sequence[str]) -> str:
    if len(ids) == 1:
        return ids[0]
    if len(ids) == 2:
        return f"{ids[0]} and {ids[1]}"
    return ", ".join(ids[:-1]) + ", and " + ids[-1]


def _render_tasks(tasks: Sequence[Task], include_status: bool) -> str:
    lines = []
    for task in tasks:
        line = (
            f"- {task.id}: priority={task.priority}, "
            f"due_in_days={task.due_in_days}, duration_min={task.duration_min}"
        )
        if include_status:
            line += f", status={task.status}"
        lines.append(line)
    return "\n".join(lines)


def build_prompt(variant: Variant, tasks: Sequence[Task], available_min: int) -> str:
    """Build one of the two canonical prompts.

    Deadline is expressed as due_in_days and durations are expressed in
    minutes. Both variants use exactly the same task renderer; only the rule
    block differs.
    """
    if variant not in VARIANTS:
        raise ValueError(
            f"unknown prompt variant {variant!r}; expected one of {VARIANTS}"
        )
    if (
        isinstance(available_min, bool)
        or not isinstance(available_min, int)
        or available_min <= 0
    ):
        raise ValueError("available_min must be a positive integer")
    if not tasks:
        raise ValueError("at least one task is required")
    _validate_tasks(tasks)

    scheduled = [task for task in tasks if task.status == "Scheduled"]
    include_status = any(task.status != "Pending" for task in tasks)
    task_block = _render_tasks(tasks, include_status)
    is_update = bool(scheduled)

    lines: list[str] = []
    scheduled_ids: list[str] = []
    scheduled_min = 0
    original_min = available_min

    if is_update:
        scheduled_min = sum(task.duration_min for task in scheduled)
        original_min = available_min + scheduled_min
        scheduled_ids = [task.id for task in scheduled]
        ids_text = _join_ids(scheduled_ids)
        verb = "is" if len(scheduled_ids) == 1 else "are"

        lines.append(f"The original available time was {original_min} minutes.")
        lines.append(
            f"{ids_text} {verb} already scheduled for {scheduled_min} minutes, "
            f"so {available_min} minutes remain."
        )
        lines.append(f"Do not schedule {ids_text} again.")
        lines.append("")
    else:
        lines.append(f"I have {available_min} minutes available.")
        lines.append("")

    lines.append("Tasks:")
    lines.append(task_block)
    lines.append("")

    if variant == "basic":
        if is_update:
            lines.append("Create an updated task schedule.")
        else:
            lines.append("Create a task schedule.")
        return "\n".join(lines)

    lines.append("Rules:")
    if is_update:
        ids_text = _join_ids(scheduled_ids)
        pronoun = "it" if len(scheduled_ids) == 1 else "them"
        lines.extend(
            [
                f"1. Keep {ids_text} scheduled; do not schedule {pronoun} again.",
                "2. Order remaining tasks by priority, then by earliest deadline.",
                "3. Do not split a task.",
                f"4. Total scheduled duration including {ids_text} must not exceed "
                f"{original_min} minutes.",
                f"5. Only {available_min} minutes remain; postpone tasks that "
                "cannot fit.",
                "6. Do not invent tasks.",
                "",
                f"Show the full schedule including {ids_text}, and mark each task "
                "Scheduled/Postponed.",
            ]
        )
    else:
        lines.extend(
            [
                "1. Order tasks by priority (High > Medium > Low), then by "
                "earliest deadline.",
                "2. Do not split a task; each task must appear exactly once as "
                "one continuous block.",
                "3. The total scheduled duration must not exceed "
                f"{available_min} minutes.",
                "4. Postpone any task that does not fit into the available time.",
                "5. Do not invent tasks.",
                "",
                "Show the task order, duration, and status "
                "(Scheduled/Postponed) in a table.",
            ]
        )
    return "\n".join(lines)


def _build_client(config: Config) -> Any:
    if OpenAI is None:  # pragma: no cover - depends on local environment
        raise LLMError(
            "The openai package is not installed. Run: "
            "pip install -r requirements.txt"
        )
    return OpenAI(
        api_key=config.api_key,
        base_url=config.base_url,
        max_retries=0,
    )


def _request_params(config: Config, prompt: str) -> dict[str, Any]:
    params: dict[str, Any] = {
        "model": config.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": config.temperature,
        "top_p": config.top_p,
        "max_tokens": config.max_tokens,
        "timeout": config.timeout_s,
    }
    if config.seed is not None:
        params["seed"] = config.seed
    return params


def _message_text(message: Any) -> str:
    content = getattr(message, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text", "")))
            else:
                parts.append(str(getattr(item, "text", "")))
        return "".join(parts)
    if content is None:
        return ""
    return str(content)


def _extract_text(response: Any) -> str:
    choices = getattr(response, "choices", None) or []
    if not choices:
        return ""
    return _message_text(getattr(choices[0], "message", None))


def _finish_reason(response: Any) -> str | None:
    choices = getattr(response, "choices", None) or []
    if not choices:
        return None
    reason = getattr(choices[0], "finish_reason", None)
    return str(reason) if reason is not None else None


def _usage_tokens(response: Any, name: str) -> int | None:
    usage = getattr(response, "usage", None)
    value = getattr(usage, name, None) if usage is not None else None
    return int(value) if isinstance(value, int) else None


def _response_model(response: Any, fallback: str) -> str:
    model = getattr(response, "model", None)
    return str(model) if model else fallback


def _to_raw(response: Any) -> dict[str, Any]:
    dump = getattr(response, "model_dump", None)
    if callable(dump):
        try:
            data = dump()
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    if isinstance(response, dict):
        return response
    return {}


def _status_code(exc: BaseException) -> int | None:
    code = getattr(exc, "status_code", None)
    if isinstance(code, int):
        return code
    response = getattr(exc, "response", None)
    code = getattr(response, "status_code", None)
    if isinstance(code, int):
        return code
    return None


def _is_retryable(exc: BaseException) -> bool:
    code = _status_code(exc)
    if code in RETRYABLE_STATUS:
        return True
    if code in NON_RETRYABLE_STATUS:
        return False

    # SDK timeout/connection exceptions do not always expose a status code.
    name = type(exc).__name__.lower()
    if "timeout" in name or "connection" in name:
        return True
    if "ratelimit" in name or "internalserver" in name:
        return True
    return False


def _retry_after(exc: BaseException) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None

    value = None
    for key in ("retry-after", "Retry-After"):
        try:
            value = headers.get(key)
        except Exception:
            value = None
        if value is not None:
            break

    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return None


def _retry_delay(attempt: int, exc: BaseException) -> float:
    retry_after = _retry_after(exc)
    if retry_after is not None:
        return retry_after
    # First retry waits ~2 seconds, second ~4 seconds, plus small jitter.
    return (2**attempt) + random.uniform(0.0, 0.5)


def call_llm(
    prompt: str,
    config: Config,
    *,
    client: Any | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> LLMResponse:
    """Perform one logical LLM call with at most MAX_ATTEMPTS attempts.

    Retryable conditions: HTTP 408/429/500/502/503/504, timeout, and
    connection errors. Configuration/request errors fail immediately. Empty
    content is retried at most once. A response with finish_reason="length" is
    returned as-is; the caller records it as a technical failure without
    retrying mid-run.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")

    if client is None:
        client = _build_client(config)

    started = time.perf_counter()
    attempt = 0
    empty_retries = 0

    while attempt < MAX_ATTEMPTS:
        attempt += 1
        try:
            response = client.chat.completions.create(**_request_params(config, prompt))
            text = _extract_text(response)
            finish_reason = _finish_reason(response)

            if not text.strip():
                if empty_retries < MAX_EMPTY_RETRIES and attempt < MAX_ATTEMPTS:
                    empty_retries += 1
                    sleep_fn(2.0 + random.uniform(0.0, 0.5))
                    continue
                reason_text = (
                    f" (finish_reason={finish_reason})"
                    if finish_reason is not None
                    else ""
                )
                raise LLMError(
                    f"LLM returned an empty response{reason_text}.",
                    attempts=attempt,
                    finish_reason=finish_reason,
                    raw=_to_raw(response),
                )

            return LLMResponse(
                text=text,
                model=_response_model(response, config.model),
                finish_reason=finish_reason,
                prompt_tokens=_usage_tokens(response, "prompt_tokens"),
                completion_tokens=_usage_tokens(response, "completion_tokens"),
                latency_ms=int((time.perf_counter() - started) * 1000),
                attempts=attempt,
                raw=_to_raw(response),
            )
        except LLMError:
            raise
        except Exception as exc:
            code = _status_code(exc)
            status_text = f" (status {code})" if code is not None else ""

            if not _is_retryable(exc):
                raise LLMError(
                    f"{type(exc).__name__}{status_text}: {exc}",
                    attempts=attempt,
                ) from exc

            if attempt >= MAX_ATTEMPTS:
                raise LLMError(
                    f"LLM request failed after {attempt} attempts: "
                    f"{type(exc).__name__}{status_text}: {exc}",
                    attempts=attempt,
                ) from exc

            sleep_fn(_retry_delay(attempt, exc))

    raise LLMError("LLM request failed without a response.", attempts=attempt)


def _iso_z(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def _new_log_path(
    log_dir: Path | str | None,
    *,
    prefix: str | None = None,
) -> Path:
    base = (
        Path(log_dir)
        if log_dir is not None
        else Path(__file__).resolve().parent / "runs"
    )
    base.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    name = f"{prefix}-{stamp}.jsonl" if prefix else f"{stamp}.jsonl"
    return base / name


def _new_record(
    *,
    run_id: str,
    started_at: datetime,
    scenario: str,
    variant: str,
    run_index: int,
    prompt: str,
    prompt_sha256: str,
    config: Config,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "timestamp": _iso_z(started_at),
        "scenario": scenario,
        "variant": variant,
        "run_index": run_index,
        "prompt": prompt,
        "prompt_sha256": prompt_sha256,
        "response": None,
        "returned_model": None,
        "temperature": config.temperature,
        "top_p": config.top_p,
        "max_tokens": config.max_tokens,
        "seed": config.seed,
        "latency_ms": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "finish_reason": None,
        "attempts": None,
        "error": None,
    }


def _normalize_priority(raw: str) -> Priority:
    value = raw.strip().capitalize()
    if value not in PRIORITIES:
        raise ValueError(f"priority harus salah satu dari {PRIORITIES}")
    return value  # type: ignore[return-value]


def _normalize_status(raw: str) -> TaskStatus:
    value = raw.strip().capitalize()
    if value not in STATUSES:
        raise ValueError(f"status harus salah satu dari {STATUSES}")
    return value  # type: ignore[return-value]


def read_tasks_interactive(
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[..., None] = print,
) -> tuple[Task, ...]:
    """Prompt for tasks until the user enters an empty id.

    This follows Version A's CLI interaction style. The status prompt is an
    extension needed by Version B when the user wants to describe a task that
    is already scheduled.
    """
    print_fn("Masukkan task satu per satu. ID kosong = selesai.\n")
    tasks: list[Task] = []

    while True:
        try:
            task_id = input_fn("ID task (kosong=selesai): ").strip()
        except EOFError:
            break
        if not task_id:
            break
        if any(task.id == task_id for task in tasks):
            print_fn(f"  ! id {task_id!r} sudah dipakai\n")
            continue

        try:
            name = input_fn("Nama task: ").strip() or task_id
            priority_raw = (
                input_fn("Priority [High/Medium/Low] (Medium): ").strip()
                or "Medium"
            )
            priority = _normalize_priority(priority_raw)
            due_raw = input_fn("Due in days (0): ").strip() or "0"
            duration_raw = input_fn("Duration (minutes): ").strip()
            if not duration_raw:
                raise ValueError("duration wajib diisi")
            status_raw = (
                input_fn(
                    "Status [Pending/Scheduled/Postponed] (Pending): "
                ).strip()
                or "Pending"
            )
            status = _normalize_status(status_raw)
            task = Task(
                id=task_id,
                name=name,
                priority=priority,
                due_in_days=int(due_raw),
                duration_min=int(duration_raw),
                status=status,
            )
        except EOFError:
            break
        except (ValueError, TypeError) as exc:
            print_fn(f"  ! input tidak valid: {exc}\n")
            continue

        tasks.append(task)
        print_fn(f"  + task {task.id} ditambahkan\n")

    return tuple(tasks)


def run_manual_once(
    config: Config,
    tasks: Sequence[Task],
    remaining_min: int,
    *,
    variant: Variant = "structured",
    client: Any | None = None,
    log_dir: Path | str | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    print_fn: Callable[..., None] = print,
    scenario: str = "manual",
) -> int:
    """Build one prompt from manually supplied tasks and call the LLM once."""
    if variant not in VARIANTS:
        raise ValueError(
            f"unknown prompt variant {variant!r}; expected one of {VARIANTS}"
        )
    if not tasks:
        print_fn("Tidak ada task. Masukkan minimal satu task.")
        return 2
    if isinstance(remaining_min, bool) or not isinstance(remaining_min, int):
        print_fn("Sisa waktu harus berupa integer.")
        return 2
    if remaining_min <= 0:
        print_fn("Sisa waktu harus lebih dari 0 menit.")
        return 2

    try:
        prompt = build_prompt(variant, tasks, remaining_min)
    except ValueError as exc:
        print_fn(f"Input tidak valid: {exc}")
        return 2

    print_fn(f"\nSisa waktu tersedia: {remaining_min} menit")
    print_fn(f"Prompt variant: {variant}")
    print_fn("\n=== Prompt ===")
    print_fn(prompt)
    print_fn("=== End prompt ===\n")

    log_path = _new_log_path(log_dir, prefix=scenario)
    started = time.perf_counter()
    started_at = datetime.now(timezone.utc)
    run_id = (
        f"{started_at.strftime('%Y%m%dT%H%M%SZ')}-"
        f"{scenario}-{variant}-1"
    )
    record = _new_record(
        run_id=run_id,
        started_at=started_at,
        scenario=scenario,
        variant=variant,
        run_index=1,
        prompt=prompt,
        prompt_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        config=config,
    )

    try:
        response = call_llm(
            prompt,
            config,
            client=client,
            sleep_fn=sleep_fn,
        )
    except Exception as exc:
        record["latency_ms"] = int((time.perf_counter() - started) * 1000)
        record["attempts"] = getattr(exc, "attempts", None)
        record["finish_reason"] = getattr(exc, "finish_reason", None)
        record["error"] = f"{type(exc).__name__}: {exc}"
        if getattr(exc, "text", None):
            record["response"] = exc.text
        error_raw = getattr(exc, "raw", None)
        if error_raw:
            record["raw"] = error_raw
        _append_jsonl(log_path, record)
        print_fn(f"\nFAILED: {record['error']}")
        print_fn(f"Log file: {log_path}")
        return 1

    record.update(
        {
            "response": response.text,
            "returned_model": response.model,
            "latency_ms": response.latency_ms,
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
            "finish_reason": response.finish_reason,
            "attempts": response.attempts,
            "raw": response.raw,
        }
    )

    print_fn("\n=== Jawaban LLM ===")
    print_fn(response.text)
    print_fn("=== End jawaban ===")

    if response.finish_reason == "length":
        record["error"] = "truncated response (finish_reason=length)"
        _append_jsonl(log_path, record)
        print_fn("WARNING: response terpotong (finish_reason=length).")
        print_fn(f"Log file: {log_path}")
        return 1

    _append_jsonl(log_path, record)
    print_fn(
        f"model={response.model} finish={response.finish_reason} "
        f"attempts={response.attempts} latency={response.latency_ms}ms"
    )
    print_fn(f"Log file: {log_path}")
    return 0


def run_interactive(
    config: Config,
    *,
    client: Any | None = None,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[..., None] = print,
    log_dir: Path | str | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    variant: Variant = "structured",
    remaining_min: int = 180,
) -> int:
    """Read tasks interactively, then make one one-shot LLM request."""
    print_fn("Interactive LLM-only mode")
    print_fn(
        f"Model: {config.model} | temperature={config.temperature} | "
        f"top_p={config.top_p} | max_tokens={config.max_tokens}"
    )
    print_fn("Setiap input adalah satu request one-shot; tidak ada memori percakapan.")

    try:
        tasks = read_tasks_interactive(input_fn, print_fn)
    except (KeyboardInterrupt, EOFError):
        print_fn("\nStopped.")
        return 0

    return run_manual_once(
        config,
        tasks,
        remaining_min,
        variant=variant,
        client=client,
        log_dir=log_dir,
        sleep_fn=sleep_fn,
        print_fn=print_fn,
        scenario="interactive",
    )


def run_experiment(
    config: Config,
    scenarios: Sequence[Scenario] = SCENARIOS,
    *,
    client: Any | None = None,
    log_dir: Path | str | None = None,
    call_fn: Callable[..., LLMResponse] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    delay_s: float = 0.0,
) -> int:
    """Run 2 variants x 3 runs per scenario, interleaved by variant.

    A failure in one run is logged and the next run continues. The exit code is
    non-zero only when every run failed. ``delay_s`` adds a pause between runs
    so free-tier rate limits are less likely to be hit.
    """
    if delay_s < 0:
        raise ValueError("delay_s must be >= 0")
    if call_fn is None:
        call_fn = call_llm

    log_path = _new_log_path(log_dir)

    total_runs = len(scenarios) * len(VARIANTS) * RUNS_PER_PROMPT
    failures = 0
    completed = 0

    print(f"Log file: {log_path}")
    print(
        f"Model: {config.model} | temperature={config.temperature} | "
        f"top_p={config.top_p} | max_tokens={config.max_tokens}"
    )
    print(f"Planned runs: {total_runs} (2 variants x {RUNS_PER_PROMPT} runs per scenario)")

    for scenario in scenarios:
        for run_index in range(1, RUNS_PER_PROMPT + 1):
            # Interleave P1/P2 so time and rate-limit effects are not biased.
            for variant in VARIANTS:
                if completed > 0 and delay_s > 0:
                    sleep_fn(delay_s)
                completed += 1
                prompt = build_prompt(variant, scenario.tasks, scenario.available_min)
                prompt_sha256 = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
                started = time.perf_counter()
                started_at = datetime.now(timezone.utc)
                run_id = (
                    f"{started_at.strftime('%Y%m%dT%H%M%SZ')}-"
                    f"{scenario.name}-{variant}-{run_index}"
                )

                record = _new_record(
                    run_id=run_id,
                    started_at=started_at,
                    scenario=scenario.name,
                    variant=variant,
                    run_index=run_index,
                    prompt=prompt,
                    prompt_sha256=prompt_sha256,
                    config=config,
                )

                try:
                    response = call_fn(
                        prompt,
                        config,
                        client=client,
                        sleep_fn=sleep_fn,
                    )
                except Exception as exc:  # one failed run must not stop the rest
                    failures += 1
                    record["latency_ms"] = int(
                        (time.perf_counter() - started) * 1000
                    )
                    record["attempts"] = getattr(exc, "attempts", None)
                    record["finish_reason"] = getattr(exc, "finish_reason", None)
                    record["error"] = f"{type(exc).__name__}: {exc}"
                    if getattr(exc, "text", None):
                        record["response"] = exc.text
                    error_raw = getattr(exc, "raw", None)
                    if error_raw:
                        record["raw"] = error_raw
                    _append_jsonl(log_path, record)
                    print(
                        f"[{run_id}] FAILED scenario={scenario.name} "
                        f"variant={variant} run={run_index} "
                        f"attempts={record['attempts']} error={record['error']}"
                    )
                    continue

                record.update(
                    {
                        "response": response.text,
                        "returned_model": response.model,
                        "latency_ms": response.latency_ms,
                        "prompt_tokens": response.prompt_tokens,
                        "completion_tokens": response.completion_tokens,
                        "finish_reason": response.finish_reason,
                        "attempts": response.attempts,
                        "raw": response.raw,
                    }
                )

                if response.finish_reason == "length":
                    failures += 1
                    record["error"] = "truncated response (finish_reason=length)"
                    _append_jsonl(log_path, record)
                    print(
                        f"[{run_id}] TRUNCATED scenario={scenario.name} "
                        f"variant={variant} run={run_index} "
                        f"attempts={response.attempts}"
                    )
                    continue

                _append_jsonl(log_path, record)
                print(
                    f"[{run_id}] OK scenario={scenario.name} variant={variant} "
                    f"run={run_index} model={response.model} "
                    f"finish={response.finish_reason} "
                    f"attempts={response.attempts} "
                    f"latency={response.latency_ms}ms"
                )

    ok_runs = completed - failures
    print(f"Completed {completed}/{total_runs} runs: {ok_runs} ok, {failures} failed")
    if completed > 0 and failures == completed:
        print("All runs failed.", file=sys.stderr)
        return 1
    return 0


def _load_env_files() -> None:
    # Support both llm/.env and project-root/.env. Existing env vars win, and
    # llm/.env is loaded first because that is where .env.example lives.
    load_dotenv(Path(__file__).resolve().parent / ".env")
    load_dotenv(PROJECT_ROOT / ".env")


def _parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m llm.llm_app",
        description=(
            "Version B LLM-only baseline. By default this runs the fixed "
            "7.1 and 7.2 experiment; use --interactive to enter tasks manually."
        ),
    )
    parser.add_argument(
        "--interactive",
        "-i",
        action="store_true",
        help="enter task data manually; makes one one-shot LLM request",
    )
    parser.add_argument(
        "--variant",
        choices=VARIANTS,
        default=None,
        help="prompt variant for interactive mode (default: structured)",
    )
    parser.add_argument(
        "--remaining",
        type=int,
        default=None,
        help=(
            "minutes available for pending tasks in interactive mode "
            "(default: 180)"
        ),
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=3.0,
        help=(
            "seconds to wait between experiment runs to avoid free-tier "
            "rate limits (default: 3.0)"
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)

    if args.delay < 0:
        print("--delay must be >= 0.", file=sys.stderr)
        return 2

    if not args.interactive:
        if args.variant is not None:
            print(
                "--variant is only used with --interactive; the fixed "
                "experiment runs both variants.",
                file=sys.stderr,
            )
            return 2
        if args.remaining is not None:
            print(
                "--remaining is only used with --interactive.",
                file=sys.stderr,
            )
            return 2

    _load_env_files()
    try:
        config = Config.from_env()
        client = _build_client(config)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    except LLMError as exc:
        print(f"Setup error: {exc}", file=sys.stderr)
        return 2

    if args.interactive:
        return run_interactive(
            config,
            client=client,
            variant=args.variant or "structured",
            remaining_min=args.remaining if args.remaining is not None else 180,
        )

    return run_experiment(config, client=client, delay_s=args.delay)


if __name__ == "__main__":
    raise SystemExit(main())

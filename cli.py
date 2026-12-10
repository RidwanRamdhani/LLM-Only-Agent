"""Command-line runner for the LLM-only scheduler (Version B).

Usage:
    python cli.py                    # input task interaktif
    python cli.py contoh_tasks.json  # input task dari file JSON
    python cli.py tasks.json --remaining 240
    python cli.py --variant basic    # mode interaktif, prompt basic

This mirrors Version A's CLI style while keeping Version B one-shot: the
program builds one prompt, makes one LLM request, prints the answer, and exits.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Sequence

from llm.llm_app import (
    Config,
    ConfigError,
    LLMError,
    PRIORITIES,
    STATUSES,
    VARIANTS,
    Task,
    _build_client,
    _load_env_files,
    read_tasks_interactive,
    run_manual_once,
)

INITIAL_REMAINING_MIN = 180


def _parse_priority(value: Any) -> str:
    text = str(value).strip().capitalize()
    if text not in PRIORITIES:
        raise ValueError(f"priority harus salah satu dari {PRIORITIES}")
    return text


def _parse_status(value: Any) -> str:
    text = str(value).strip().capitalize()
    if text not in STATUSES:
        raise ValueError(f"status harus salah satu dari {STATUSES}")
    return text


def task_from_mapping(data: dict[str, Any]) -> Task:
    """Build a validated Task from one JSON object."""
    if not isinstance(data, dict):
        raise ValueError(f"setiap task harus berupa object, bukan {type(data).__name__}")
    try:
        task_id = str(data["id"])
        return Task(
            id=task_id,
            name=str(data.get("name") or task_id),
            priority=_parse_priority(data.get("priority", "Medium")),  # type: ignore[arg-type]
            due_in_days=int(data["due_in_days"]),
            duration_min=int(data["duration_min"]),
            status=_parse_status(data.get("status", "Pending")),  # type: ignore[arg-type]
        )
    except KeyError as exc:
        raise ValueError(f"field wajib tidak ada: {exc.args[0]}") from exc
    except (TypeError, ValueError) as exc:
        raise ValueError(str(exc)) from exc


def load_input(path: str | Path) -> tuple[int, tuple[Task, ...]]:
    """Load ``(remaining_min, tasks)`` from a JSON file.

    Accepted shapes::

        [{"id": "A", ...}, ...]

        {"remaining_min": 180, "tasks": [{"id": "A", ...}, ...]}

    ``remaining_min`` means minutes still available for pending tasks. If a
    task is already ``Scheduled``, the prompt builder adds its duration back to
    show the original total time.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))

    if isinstance(raw, list):
        return INITIAL_REMAINING_MIN, tuple(
            task_from_mapping(item) for item in raw
        )
    if not isinstance(raw, dict):
        raise ValueError(
            "JSON harus berupa list task atau object "
            '{"remaining_min": ..., "tasks": [...]}'
        )

    remaining = int(raw.get("remaining_min", INITIAL_REMAINING_MIN))
    items = raw.get("tasks")
    if not isinstance(items, list):
        raise ValueError("field 'tasks' harus berupa list")
    return remaining, tuple(task_from_mapping(item) for item in items)


def read_interactive(
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[..., None] = print,
) -> tuple[Task, ...]:
    """Prompt for tasks until the user enters an empty id."""
    return read_tasks_interactive(input_fn, print_fn)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Jalankan LLM-only scheduler Version B (one-shot, tanpa tools).",
    )
    parser.add_argument(
        "json_file",
        nargs="?",
        help="file JSON berisi task; jika kosong, mode interaktif",
    )
    parser.add_argument(
        "--remaining",
        type=int,
        default=None,
        help=f"sisa waktu untuk task Pending dalam menit (default: {INITIAL_REMAINING_MIN})",
    )
    parser.add_argument(
        "--variant",
        choices=VARIANTS,
        default="structured",
        help="varian prompt (default: structured)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        _load_env_files()
        config = Config.from_env()
        client = _build_client(config)
    except ConfigError as exc:
        print(f"Configuration error: {exc}")
        return 2
    except LLMError as exc:
        print(f"Setup error: {exc}")
        return 2

    try:
        if args.json_file:
            remaining, tasks = load_input(args.json_file)
            if args.remaining is not None:
                remaining = args.remaining
            scenario = "manual-json"
        else:
            remaining = (
                args.remaining
                if args.remaining is not None
                else INITIAL_REMAINING_MIN
            )
            tasks = read_interactive()
            scenario = "interactive"
    except (OSError, ValueError, TypeError) as exc:
        print(f"Gagal membaca input: {exc}")
        return 2

    if not tasks:
        print("Tidak ada task. Masukkan minimal satu task.")
        return 2

    return run_manual_once(
        config,
        tasks,
        remaining,
        variant=args.variant,
        client=client,
        scenario=scenario,
    )


if __name__ == "__main__":
    raise SystemExit(main())

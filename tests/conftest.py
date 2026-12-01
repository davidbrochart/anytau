import io
import os
import sys
import webbrowser
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import anyio
import pytest

from tau_coding._tasks import await_task, task_scope


@pytest.fixture
async def task_group(anyio_backend):
    async with task_scope() as group:
        yield group


async def wait_for[T](awaitable: Awaitable[T], timeout: float) -> T:
    with anyio.fail_after(timeout):
        return (
            await await_task(awaitable)
            if isinstance(awaitable, anyio.TaskHandle)
            else await awaitable
        )


async def collect_results[T](*awaitables: Awaitable[T], return_exceptions: bool = False):
    async def collect(awaitable: Awaitable[T]):
        try:
            return (
                await await_task(awaitable)
                if isinstance(awaitable, anyio.TaskHandle)
                else await awaitable
            )
        except BaseException as error:
            if not return_exceptions:
                raise
            return error

    return await anyio.gather(*(collect(awaitable) for awaitable in awaitables))


@pytest.fixture(autouse=True)
def prevent_browser_open(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail tests that accidentally launch an external browser."""

    def fail_browser_open(url: str, *_args: object, **_kwargs: object) -> bool:
        pytest.fail(f"Test attempted to open a browser URL: {url}")

    monkeypatch.setattr(webbrowser, "open", fail_browser_open)


@pytest.fixture(autouse=True)
def skip_idle_garbage_collection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub out the TUI's idle-time GC; it acts on the whole pytest process."""
    monkeypatch.setattr("tau_coding.tui.app._collect_garbage_while_idle", lambda: None)


def isolate_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Point home-directory lookups at the pytest temp directory."""
    monkeypatch.delenv("TAU_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    # Path.home() resolves via USERPROFILE on Windows, so HOME alone does not
    # isolate tests from the developer's real ~/.tau settings.
    monkeypatch.setenv("USERPROFILE", str(tmp_path))


@pytest.fixture(autouse=True)
def prevent_user_home_writes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep every test away from the developer's real home configuration."""
    isolate_home(monkeypatch, tmp_path)


@dataclass(frozen=True)
class CliResult:
    exit_code: int
    stdout: str
    stderr: str
    output: str
    exception: SystemExit | None


def invoke_cli(
    command: Callable[[Sequence[str]], None],
    args: Sequence[str],
    *,
    input: str = "",
    env: dict[str, str] | None = None,
) -> CliResult:
    """Invoke the console entry point with isolated standard streams."""
    output = io.StringIO()

    class CapturedStream(io.StringIO):
        def write(self, text: str) -> int:
            output.write(text)
            return super().write(text)

    stdout = CapturedStream()
    stderr = CapturedStream()
    exception = None
    with pytest.MonkeyPatch.context() as patch:
        for name, value in (env or {}).items():
            patch.setitem(os.environ, name, value)
        patch.setattr(sys, "stdin", io.StringIO(input))
        patch.setattr(sys, "stdout", stdout)
        patch.setattr(sys, "stderr", stderr)
        try:
            command(args)
        except SystemExit as error:
            exception = error
    exit_code = int(exception.code or 0) if exception is not None else 0
    return CliResult(exit_code, stdout.getvalue(), stderr.getvalue(), output.getvalue(), exception)

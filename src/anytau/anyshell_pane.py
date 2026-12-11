"""Render Tau's Anytext app inside an AnyShell pane."""

import math
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path

import anyio
from anyshell import ShellError
from anyshell.filesystem import format_filesystem_error, replace_text, resolve_path
from anyshell.presentation import format_value
from anytext import events
from anytext.driver import Driver
from anytext.strip import Strip
from anytext.widget import Widget
from rich.segment import Segment
from rich.style import Style

_PLAIN = Style()


def _file_operations(session):
    from anytau import FileOperations, ReadOperations

    fs = session.filesystem

    def logical(path):
        return "/" + path.relative_to(fs.root).as_posix()

    def access(operation, path, *args):
        try:
            return operation(path, *args)
        except OSError as error:
            reason = (
                error.strerror if error.filename is not None else format_filesystem_error(error, fs)
            )
            raise ShellError(f"{path}: {reason or 'filesystem error'}") from None

    def resolve(path):
        native = Path(path)
        if native.is_absolute() and native.is_relative_to(fs.root):
            path = logical(native)
        return access(fs.native_path, resolve_path(session.cwd, path))

    def size(path):
        entry_size = access(fs.stat, logical(path))["size"]
        if entry_size is None:
            raise IsADirectoryError(logical(path))
        return entry_size

    def validate_file(path):
        size(path)

    def write(path, content):
        for parent in reversed(path.relative_to(fs.root).parents):
            if parent == Path("."):
                continue
            directory = "/" + parent.as_posix()
            if not access(fs.is_dir, directory):
                access(fs.mkdir, directory)
        access(fs.write_text, logical(path), content)

    return FileOperations(
        resolve_path=resolve,
        workspace_root=fs.root,
        read=ReadOperations(
            validate_path=validate_file,
            size_bytes=size,
            read_bytes=lambda path: access(fs.read_bytes, logical(path), 0, size(path)),
            read_prefix=lambda path, count: access(fs.read_bytes, logical(path), 0, count),
        ),
        write_text=write,
        replace_text=lambda path, replacements: access(
            lambda path, edits: replace_text(fs, path, edits), logical(path), replacements
        ),
    )


def _terminal_tool(execute, *, pane_targeting=False):
    from tau_agent.tools import AgentTool

    return AgentTool(
        name="anyshell",
        label="AnyShell",
        description=(
            "Run shell commands in the current workspace. Returns command output "
            "and exit status. The working directory and variables persist."
            + (" Use pane_id to run in a different pane." if pane_targeting else "")
        ),
        prompt_snippet="Run shell commands in the current workspace.",
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "AnyShell command"},
                **(
                    {"pane_id": {"type": "integer", "description": "Workspace pane ID"}}
                    if pane_targeting
                    else {}
                ),
                "timeout": {
                    "type": "number",
                    "description": "Optional timeout in seconds.",
                    "exclusiveMinimum": 0,
                },
            },
            "required": ["command"],
            "additionalProperties": False,
        },
        execute_fn=execute,
        execution_mode="sequential",
    )


async def _execute_shell_command(session, width, lock, arguments, signal):
    from tau_agent.messages import TextContent
    from tau_agent.tools import AgentToolResult
    from tau_coding.tools import truncate_tail

    command = arguments.get("command")
    if not isinstance(command, str) or not command.strip():
        raise ValueError("command must be a nonempty AnyShell command")
    timeout = arguments.get("timeout")
    if timeout is not None and (
        type(timeout) not in {int, float} or not math.isfinite(timeout) or timeout <= 0
    ):
        raise ValueError("timeout must be a positive number of seconds")
    output = []

    async def emit(event):
        if event.kind in {"output", "error"}:
            output.append(format_value(event.value))

    async def watch_cancel(scope):
        while not signal.is_cancelled():
            await anyio.sleep(0.05)
        scope.cancel()

    status = 130
    cancelled = True
    with anyio.move_on_after(timeout) as deadline:
        async with anyio.create_task_group() as group:
            if signal is not None:
                group.start_soon(watch_cancel, group.cancel_scope)
            try:
                async with lock:
                    if signal is None or not signal.is_cancelled():
                        result = await session.execute(
                            command,
                            emit,
                            output_width=width,
                            allow_external=False,
                        )
                        status = result.status
                        cancelled = result.cancelled
            finally:
                group.cancel_scope.cancel()
    if deadline.cancel_called:
        status = 124
    captured = truncate_tail("\n".join(output))
    text = captured.content or "(no output)"
    if captured.truncated:
        text += "\n[Output truncated]"
    if status:
        if deadline.cancel_called:
            outcome = "Command timed out"
        elif cancelled:
            outcome = "Command cancelled"
        else:
            outcome = f"Command exited with code {status}"
        text += f"\n\n{outcome}"
    return AgentToolResult(
        content=[TextContent(text=text)],
        details={"exit_code": status},
    )


class _PaneDriver(Driver):
    def __init__(self, app, *, pane, **kwargs):
        super().__init__(app, **kwargs)
        self.pane = pane
        self.active = False

    def start_application_mode(self):
        self.active = True
        self.pane.driver = self
        self.resize(self.pane.size)

    def disable_input(self):
        self.active = False

    def stop_application_mode(self):
        self.disable_input()
        if self.pane.driver is self:
            self.pane.driver = None

    def close(self):
        self.stop_application_mode()

    def resize(self, size):
        if size.width and size.height:
            self.send_message(events.Resize(size, size))

    def write(self, data):
        # Anytext writes ANSI for standalone apps. The pane uses its strips.
        pass

    def flush(self):
        if self.active and self._app.screen_stack:
            screen = self._app.screen
            frame = [
                Strip(
                    Segment(
                        text,
                        style.clear_meta_and_links() if style is not None else _PLAIN,
                        control,
                    )
                    for text, style, control in line
                )
                for line in screen._compositor.render_strips()
            ]
            with self.pane.host._context():
                self.pane.frame = frame
                self.pane.refresh()

    def exit(self):
        with self._app._context():
            self._app.exit()


class TauPane(Widget, can_focus=True):
    DEFAULT_CSS = "TauPane { width: 1fr; height: 1fr; }"

    def __init__(self, host, session):
        super().__init__()
        self.host = host
        self.session = session
        self.mounted = anyio.Event()
        self.closed = anyio.Event()
        self._command_lock = anyio.Lock()
        self.driver = None
        self.frame = []
        self.error = None

    async def execute_command(self, tool_call_id, arguments, signal=None, on_update=None):
        result = await _execute_shell_command(
            self.session, max(1, self.size.width), self._command_lock, arguments, signal
        )
        if self.session.exit_status is not None and self.driver is not None:
            self.driver.exit()
        return result

    def on_mount(self):
        self.focus(scroll_visible=False)
        self.mounted.set()

    def on_resize(self, event: events.Resize):
        if self.driver is not None:
            self.driver.resize(event.size)

    def render_line(self, y: int) -> Strip:
        width = self.size.width
        if y >= len(self.frame):
            return Strip.blank(width, _PLAIN)
        # Anytext already draws the cursor within the composited frame.
        return self.frame[y].adjust_cell_length(width, _PLAIN)

    def on_key(self, event: events.Key):
        event.stop()
        event.prevent_default()
        if self.driver is not None:
            self.driver.process_message(event.copy())

    def on_paste(self, event: events.Paste):
        event.stop()
        if self.driver is not None:
            self.driver.process_message(events.Paste(event.text))

    def _forward_mouse(self, event):
        event.stop()
        if self.driver is not None:
            x = event.screen_x - self.content_region.x
            y = event.screen_y - self.content_region.y
            self.driver.process_message(
                type(event)(
                    None,
                    x,
                    y,
                    event.delta_x,
                    event.delta_y,
                    event.button,
                    event.shift,
                    event.meta,
                    event.ctrl,
                )
            )

    on_mouse_down = _forward_mouse
    on_mouse_up = _forward_mouse
    on_mouse_move = _forward_mouse
    on_mouse_scroll_up = _forward_mouse
    on_mouse_scroll_down = _forward_mouse


def open_tau(session, *, model, provider_name):
    @asynccontextmanager
    async def view(host):
        pane = TauPane(host, session)

        async def run():
            try:
                await pane.mounted.wait()
                from anytau import run_tui_app

                await run_tui_app(
                    cwd=session.filesystem.native_path(session.cwd),
                    model=model,
                    provider_name=provider_name,
                    driver_class=partial(_PaneDriver, pane=pane),
                    capture_output=False,
                    terminal_tool=_terminal_tool(pane.execute_command),
                    file_operations=_file_operations(session),
                )
            except Exception as error:
                pane.error = error
            finally:
                pane.closed.set()

        async with anyio.create_task_group() as group:
            group.start_soon(run)
            try:
                yield pane
            finally:
                if pane.driver is not None:
                    pane.driver.exit()
                with anyio.move_on_after(1, shield=True):
                    await pane.closed.wait()
                group.cancel_scope.cancel()
        if pane.error is not None:
            raise ShellError(f"could not run Tau: {pane.error}") from pane.error

    return view

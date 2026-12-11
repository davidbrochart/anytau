import anyio
import pytest

anyshell = pytest.importorskip("anyshell")

pytestmark = pytest.mark.anyio


async def test_tau_reads_the_current_workspace_and_streams_output(monkeypatch):
    from tau_agent.messages import AssistantMessage, ToolCall
    from tau_agent.provider_events import AssistantDoneEvent, TextDeltaEvent
    from tau_ai import openai_compatible

    class Provider:
        closed = False

        def __init__(self, config):
            assert config.api_key == "test-key"

        async def aclose(self):
            self.closed = True

        async def stream_response(self, *, model, system, messages, tools, **kwargs):
            assert model == "test-model"
            assert "'/docs'" in system
            assert {tool.name for tool in tools} == {"list_directory", "read_file"}
            if messages[-1].role == "user":
                assert messages[-1].content == "Summarize the notes"
                call = ToolCall(id="read", name="read_file", arguments={"path": "notes.txt"})
                yield AssistantDoneEvent(
                    reason="toolUse",
                    message=AssistantMessage(content=[call], stop_reason="toolUse"),
                )
            else:
                assert messages[-1].role == "toolResult"
                assert messages[-1].content[0].text == "workspace notes"
                message = AssistantMessage(content="First line\nSecond line")
                for delta in ("First ", "line\nSecond ", "line"):
                    yield TextDeltaEvent(content_index=0, delta=delta, partial=message)
                yield AssistantDoneEvent(reason="stop", message=message)

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    provider = Provider(openai_compatible.OpenAICompatibleConfig(api_key="test-key"))
    monkeypatch.setattr(openai_compatible, "OpenAICompatibleProvider", lambda _: provider)
    session = anyshell.Session(anyshell.MemoryFileSystem({"/docs/notes.txt": "workspace notes"}))
    from anyshell.plugins import load_plugins

    load_plugins(session, ["tau"])
    events = []

    async def emit(event):
        events.append(event)

    result = await session.execute(
        'cd docs; tau --model test-model "Summarize the notes" | cat', emit
    )
    assert result.status == 0, events
    assert [event.value for event in events if event.kind == "output"] == [
        "First line",
        "Second line",
    ]
    assert provider.closed


async def test_tau_ui_stays_in_its_pane(tmp_path, monkeypatch):
    from anyshell.frontend import CommandInput, Shell, ShellApp
    from anyshell.panes import ShellWorkspace
    from anytext.app import App
    from anytext.events import MouseMove

    from anytau.anyshell_pane import TauPane, open_tau
    from tau_coding import session as tau_session
    from tau_coding.provider_config import (
        OpenAICompatibleProviderConfig,
        ProviderSettings,
        save_provider_settings,
    )

    workspace = tmp_path / "workspace"
    (workspace / "src").mkdir(parents=True)
    (workspace / "LICENSE").write_text("Example license", encoding="utf-8")
    monkeypatch.setenv("TAU_HOME", str(tmp_path / "tau-home"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    ovh = OpenAICompatibleProviderConfig(
        name="ovh", models=("test-model",), default_model="test-model"
    )
    save_provider_settings(
        ProviderSettings(default_provider="ovh", providers=(*ProviderSettings().providers, ovh))
    )
    session = anyshell.Session(anyshell.LocalFileSystem(workspace))
    from anyshell.plugins import load_plugins

    load_plugins(session, ["tau"])

    async def open_embedded_view(*, ctx: anyshell.Context):
        await ctx.open_view(
            open_tau(ctx.shell_session, model=None, provider_name="ovh"), after_command=True
        )

    session.register(anyshell.Command("tau-view", "Open the embedded view", open_embedded_view))
    app = ShellApp(session)
    original_driver = App.get_driver_class
    original_tools = tau_session.create_coding_tools

    async def wait_for(check):
        with anyio.fail_after(8):
            while not check():
                await anyio.sleep(0.01)

    async with app.run_test(size=(130, 36)) as pilot:
        original = app.query_one(Shell)
        await pilot.press("alt+v")
        await wait_for(lambda: len(app.query(Shell)) == 2)
        active = app.query_one(ShellWorkspace).active
        assert active is not original
        editor = active.query_one(CommandInput)
        editor.value = "tau-view"
        await pilot.press("enter")
        await wait_for(lambda: bool(active.query(TauPane)))
        pane = active.query_one(TauPane)
        await wait_for(
            lambda: (
                pane.driver is not None
                and pane.has_focus
                and any("Ask Tau" in line.text for line in pane.frame)
            )
        )
        assert pane.size.width < app.size.width
        assert original.query_one("#shell-terminal").display
        assert pane.session is active.session and not active.session.running
        assert App.get_driver_class is original_driver
        assert tau_session.create_coding_tools is original_tools
        assert pane.driver._app.session.provider_name == "ovh"
        assert pane.driver._app.session.model == "test-model"

        await pilot.press("!", "l")
        await wait_for(lambda: any("LICENSE" in line.text for line in pane.frame))
        assert all(list(pane.render_line(y)) == list(line) for y, line in enumerate(pane.frame))
        await pilot.press("escape")
        pane.driver._app.query_one("#prompt").load_text("")

        await pilot.press("alt+left")
        original_editor = original.query_one(CommandInput)
        await wait_for(lambda: original_editor.has_focus)
        original_editor.value = "echo sibling"
        await pilot.press("enter")
        await wait_for(
            lambda: any(
                event.kind == "output" and event.value == "sibling" for event in original.output
            )
        )
        await pilot.press("alt+right")
        await wait_for(lambda: pane.has_focus)
        prompt = pane.driver._app.query_one("#prompt")
        prompt.load_text("!cd src")
        await pilot.press("enter")
        await wait_for(
            lambda: (
                active.session.cwd == "/src"
                and any("✓ anyshell · added to context" in line.text for line in pane.frame)
            )
        )
        prompt.load_text("!!pwd")
        await pilot.press("enter")
        await wait_for(
            lambda: (
                active.session.history[-1] == "pwd"
                and any("/src" in line.text for line in pane.frame)
                and any("✓ anyshell · not added to context" in line.text for line in pane.frame)
            )
        )
        prompt.load_text("!answer = 42")
        await pilot.press("enter")
        await wait_for(lambda: active.session.variables.get("answer") == 42)
        tools = {tool.name: tool for tool in pane.driver._app.session.tools}
        assert set(tools) == {"read", "write", "edit", "anyshell"}
        fs = active.session.filesystem
        path = "/src/docs/notes.txt"
        await tools["write"].execute(
            "write", {"path": "docs/notes.txt", "content": "first\nsecond\n"}
        )
        assert fs.read_text(path) == "first\nsecond\n"
        read = await tools["read"].execute(
            "read", {"path": "docs/notes.txt", "offset": 2, "limit": 1}
        )
        assert read.text.splitlines()[0] == "second"
        async with fs.open(path) as handle:
            edit = await tools["edit"].execute(
                "edit",
                {
                    "path": "docs/notes.txt",
                    "edits": [{"oldText": "second", "newText": "updated"}],
                },
            )
            with anyio.fail_after(2):
                await handle.wait_changed()
        assert "-second\n+updated" in edit.details["patch"]
        result = await tools["anyshell"].execute(
            "replace", {"command": "edit docs/notes.txt --replace first ready"}
        )
        assert result.details["exit_code"] == 0
        assert fs.read_text(path) == "ready\nupdated\n"
        result = await tools["anyshell"].execute("model-command", {"command": "echo {answer}; pwd"})
        assert result.text == "42\n/src"
        assert result.details["exit_code"] == 0
        assert active.session.history[-1] == "echo {answer}; pwd"
        result = await tools["anyshell"].execute(
            "model-timeout", {"command": "sleep 30", "timeout": 0.1}
        )
        assert result.details["exit_code"] == 124
        assert result.text.endswith("Command timed out")
        for _ in range(2):
            prompt.load_text("!!for number in range(30): echo {number}")
            await pilot.press("enter")
            await pilot.pause()
        transcript = pane.driver._app.query_one("#transcript")
        await wait_for(lambda: transcript.show_vertical_scrollbar and transcript.scroll_y > 0)
        scrollbar = transcript.vertical_scrollbar
        assert scrollbar.region.width == 2
        initial_scroll = transcript.scroll_y
        screen = pane.driver._app.screen
        with pane.driver._app._context():
            thumb_y = next(
                y
                for y in range(scrollbar.region.y, scrollbar.region.bottom)
                if screen.get_style_at(scrollbar.region.x, y).meta.get("@mouse.down") == "grab"
            )
        await pilot.mouse_down(pane, offset=(scrollbar.region.x, thumb_y))
        await wait_for(lambda: scrollbar.grabbed is not None)
        await pilot._post_mouse_events(
            [MouseMove], pane, offset=(scrollbar.region.x, thumb_y - 3), button=1
        )
        await wait_for(lambda: transcript.scroll_y < initial_scroll)
        await pilot.mouse_up(pane, offset=(scrollbar.region.x, thumb_y - 3))
        await wait_for(lambda: scrollbar.grabbed is None)
        await pilot.press("slash", "l", "o", "g", "i", "n", "enter")
        await wait_for(lambda: type(pane.driver._app.screen).__name__ == "LoginMethodPickerScreen")
        await pilot.press("escape", "ctrl+d")
        await wait_for(lambda: not active.query(TauPane) and editor.has_focus)
        assert app.is_running
        assert active.session.last_status == 0
        assert active.session.cwd == "/src"
        assert active.session.variables["answer"] == 42
        assert original.session.cwd == "/"

        editor.value = "tau-view"
        await pilot.press("enter")
        await wait_for(lambda: bool(active.query(TauPane)))
        pane = active.query_one(TauPane)
        await wait_for(
            lambda: pane.driver is not None and any("Ask Tau" in line.text for line in pane.frame)
        )
        pane.driver._app.query_one("#prompt").load_text("!sleep 30")
        await pilot.press("enter")
        await wait_for(lambda: active.session.running)
        await pilot.press("alt+w")
        await wait_for(
            lambda: (
                len(app.query(Shell)) == 1
                and not active.session.running
                and original_editor.has_focus
            )
        )


async def test_inline_chat(tmp_path, monkeypatch):
    import sys
    from shlex import quote

    from rich.console import Console
    from rich.markdown import Markdown

    from anytau.anyshell import register
    from tau_agent import AssistantMessage, ToolCall
    from tau_agent.provider_events import AssistantDoneEvent, TextDeltaEvent
    from tau_coding import session as tau_session
    from tau_coding.provider_config import (
        OpenAICompatibleProviderConfig,
        ProviderSettings,
        save_provider_settings,
    )

    monkeypatch.setenv("TAU_HOME", str(tmp_path / "tau"))
    ovh = OpenAICompatibleProviderConfig(
        name="ovh", models=("test-model",), default_model="test-model"
    )
    save_provider_settings(
        ProviderSettings(default_provider="ovh", providers=(*ProviderSettings().providers, ovh))
    )
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "sub").mkdir()
    notes = workspace / "sub" / "notes.txt"
    notes.write_text("before\n")
    shell = anyshell.Session(anyshell.LocalFileSystem(workspace), allow_external=True)
    register(shell)
    output = []
    calls = []
    providers = []
    native = f"{quote(sys.executable)} -c {quote('print(123)')}"

    class Provider:
        closed = False

        async def aclose(self):
            self.closed = True

        async def stream_response(self, *, model, system, messages, tools, **kwargs):
            calls.append([message.role for message in messages])
            assert model == "test-model"
            assert str(workspace) not in system
            assert "Current working directory: /" in system
            assert "Run shell commands in the current workspace." in system
            assert {tool.name for tool in tools} == {"read", "write", "edit", "anyshell"}
            if len(calls) == 1:
                commands = ["git init; git status", native, f"!{native}"]
                content = [
                    ToolCall(id=f"tool-{i}", name="anyshell", arguments={"command": command})
                    for i, command in enumerate(commands)
                ]
                content.append(
                    ToolCall(
                        id="edit-notes",
                        name="edit",
                        arguments={
                            "path": "sub/notes.txt",
                            "edits": [{"oldText": "before", "newText": "after"}],
                        },
                    )
                )
                content.append(
                    ToolCall(
                        id="read-notes",
                        name="read",
                        arguments={"path": "sub/notes.txt", "offset": 1, "limit": 1},
                    )
                )
                content.append(
                    ToolCall(
                        id="write-new",
                        name="write",
                        arguments={"path": "sub/new.txt", "content": "new"},
                    )
                )
                yield AssistantDoneEvent(
                    reason="toolUse",
                    message=AssistantMessage(content=content, stop_reason="toolUse"),
                )
                return
            if len(calls) == 2:
                results = [message for message in messages if message.role == "toolResult"]
                assert "On branch" in results[0].content[0].text
                assert all(
                    str(workspace) not in item.text for result in results for item in result.content
                )
                assert any(
                    item.text == "Successfully wrote to /sub/new.txt."
                    for result in results
                    for item in result.content
                )
                assert any(
                    item.text == "Successfully replaced 1 block(s) in /sub/notes.txt."
                    for result in results
                    for item in result.content
                )
                assert all(
                    "Command exited with code" in result.content[0].text for result in results[1:3]
                )
            if len(calls) == 3:
                assert [message.content for message in messages if message.role == "user"] == [
                    "first? '",
                    "second? (",
                ]
                assert shell.cwd == "/sub"
            message = AssistantMessage(content="**A reply**\n\n- item")
            yield TextDeltaEvent(content_index=0, delta="**A reply**", partial=message)
            yield AssistantDoneEvent(reason="stop", message=message)

    def build(config, **kwargs):
        assert config.name == "ovh"
        provider = Provider()
        providers.append(provider)
        return provider

    monkeypatch.setattr(tau_session, "_create_runtime_provider", build)

    async def emit(event):
        assert event.kind != "view"
        if event.kind in {"output", "error"}:
            output.append(event.value)

    commands = (
        "tau",
        "tau --provider ovh",
        "?first? '",
        "cd sub",
        "tau",
        "? second? (",
        native,
    )
    async with shell.background():
        for command in commands:
            result = await shell.execute(command, emit)
            assert result.status == 0, (command, output)
        assert output.count("Tau chat uses ovh (test-model). Enter ? followed by a message.") == 2
        replies = [item for item in output if isinstance(item, Markdown)]
        assert len(replies) == 2
        console = Console(color_system=None)
        with console.capture() as capture:
            console.print(replies[0])
        assert "A reply" in capture.get() and "**" not in capture.get()
        assert output[-1] == "123"
        assert output.count("$ git init; git status") == 1
        assert "Tau · read sub/notes.txt:1-1" in output
        assert "Tau · edit sub/notes.txt" in output
        assert "Tau · write sub/new.txt" in output
        (diff,) = [item for item in output if isinstance(item, anyshell.DiffOutput)]
        assert diff.path == "/sub/notes.txt"
        assert "-before\n+after" in diff.patch
        assert diff.patch.startswith("--- /sub/notes.txt\n+++ /sub/notes.txt\n")
        assert notes.read_text() == "after\n"
    assert len(providers) == 1 and providers[0].closed


@pytest.mark.parametrize("direction", ["left", "right", "up", "down"])
async def test_inline_chat_splits_pane_and_runs_command_there(tmp_path, monkeypatch, direction):
    from anyshell.frontend import Shell, ShellApp

    from anytau.anyshell import register
    from tau_agent import AssistantMessage, ToolCall
    from tau_agent.provider_events import AssistantDoneEvent
    from tau_coding import session as tau_session
    from tau_coding.provider_config import (
        OpenAICompatibleProviderConfig,
        ProviderSettings,
        save_provider_settings,
    )

    monkeypatch.setenv("TAU_HOME", str(tmp_path / "tau"))
    provider_config = OpenAICompatibleProviderConfig(
        name="ovh", models=("test-model",), default_model="test-model"
    )
    save_provider_settings(
        ProviderSettings(
            default_provider="ovh", providers=(*ProviderSettings().providers, provider_config)
        )
    )
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    shell = anyshell.Session(anyshell.LocalFileSystem(workspace))
    if not hasattr(shell, "pane_host"):
        pytest.skip("requires AnyShell workspace controls")
    register(shell)

    class Provider:
        async def aclose(self):
            pass

        async def stream_response(self, *, messages, tools, **kwargs):
            assert {tool.name for tool in tools} == {"read", "write", "edit", "anyshell", "pane"}
            results = [message for message in messages if message.role == "toolResult"]
            if not results:
                call = ToolCall(
                    id="split", name="pane", arguments={"action": "split", "direction": direction}
                )
            elif len(results) == 1:
                assert results[0].content[0].text == '{"pane_id": 2}'
                call = ToolCall(
                    id="run",
                    name="anyshell",
                    arguments={"command": "answer = 42", "pane_id": 2},
                )
            elif len(results) == 2:
                call = ToolCall(
                    id="focus", name="pane", arguments={"action": "focus", "pane_id": 1}
                )
            elif len(results) == 3:
                assert results[-1].content[0].text == '{"pane_id": 1}'
                call = ToolCall(
                    id="unsupported-split",
                    name="pane",
                    arguments={"action": "split", "direction": "diagonal"},
                )
            else:
                assert results[-1].is_error
                yield AssistantDoneEvent(reason="stop", message=AssistantMessage(content="Done"))
                return
            yield AssistantDoneEvent(
                reason="toolUse",
                message=AssistantMessage(content=[call], stop_reason="toolUse"),
            )

    monkeypatch.setattr(tau_session, "_create_runtime_provider", lambda *_args, **_kw: Provider())
    async with ShellApp(shell).run_test(size=(100, 25)) as pilot:
        await pilot.app.query_one(Shell)._jobs_ready.wait()
        events = []

        async def emit(event):
            events.append(event)

        with anyio.fail_after(10):
            result = await shell.execute(
                f"? Split {direction}, set answer there, then focus here", emit
            )
        assert result.status == 0, events
        output = [event.value for event in events if event.kind == "output"]
        assert f'Tau · pane {{"action": "split", "direction": "{direction}"}}' in output
        assert 'Tau · pane result · {"pane_id": 2}' in output
        assert 'Tau · pane {"action": "split", "direction": "diagonal"}' in output
        assert any(
            isinstance(item, str) and item.startswith("Tau · pane error · ") and "right" in item
            for item in output
        ), output
        host = shell.pane_host
        assert host.pane_session(2).variables["answer"] == 42
        assert "answer" not in shell.variables
        panes = {pane.session: pane.region for pane in pilot.app.query(Shell)}
        original, new = panes[shell], panes[host.pane_session(2)]
        if direction == "left":
            assert new.right <= original.x
        elif direction == "right":
            assert original.right <= new.x
        elif direction == "up":
            assert new.bottom <= original.y
        else:
            assert original.bottom <= new.y
        assert host.list_panes() == [
            {"id": 1, "cwd": "/", "focused": True},
            {"id": 2, "cwd": "/", "focused": False},
        ]

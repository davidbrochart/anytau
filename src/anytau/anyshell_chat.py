"""Tau's persistent chat behind the AnyShell prompt."""

from __future__ import annotations

from contextlib import aclosing
from pathlib import Path
from typing import TYPE_CHECKING

import anyio
from anyshell import DiffOutput, Event, LocalFileSystem, ShellError
from rich.markdown import Markdown

from .anyshell_pane import _execute_shell_command, _file_operations, _terminal_tool

if TYPE_CHECKING:
    from anyio.abc import TaskGroup
    from anyshell import Session
    from anyshell.engine import Emitter

    from tau_coding.session import CodingSession


class InlineTau:
    def __init__(self) -> None:
        self.provider_name: str | None = None
        self.model: str | None = None
        self.conversation: CodingSession | None = None
        self._command_lock = anyio.Lock()
        self._output_width = 88
        self._prompting = False

    def status(self) -> str:
        from tau_coding.provider_config import load_provider_settings, resolve_provider_selection

        if self.conversation is not None:
            provider, model = self.conversation.provider_name, self.conversation.model
        elif self.provider_name is not None:
            provider, model = self.provider_name, self.model
        else:
            selection = resolve_provider_selection(load_provider_settings())
            provider, model = selection.provider.name, selection.model
        return f"Tau chat uses {provider} ({model}). Enter ? followed by a message."

    async def select(self, provider: str | None, model: str | None) -> str:
        from tau_coding.provider_config import load_provider_settings, resolve_provider_selection

        if self._prompting:
            raise ShellError("cannot change provider during a chat response")
        selection = resolve_provider_selection(
            load_provider_settings(), provider_name=provider or self.provider_name, model=model
        )
        current = (
            (self.conversation.provider_name, self.conversation.model)
            if self.conversation is not None
            else (self.provider_name, self.model)
        )
        chosen = (selection.provider.name, selection.model)
        reset = current != chosen and self.conversation is not None
        if reset:
            await self.aclose()
        self.provider_name, self.model = chosen
        message = f"Tau chat will use {self.provider_name} ({self.model})."
        if reset:
            message += " A fresh conversation will start."
        return message + " Enter ? followed by a message."

    async def _open(self, shell: Session, task_group: TaskGroup) -> CodingSession:
        from tau_agent.session import InMemorySessionStorage
        from tau_coding.provider_config import load_provider_settings, resolve_provider_selection
        from tau_coding.session import CodingSessionConfig
        from tau_coding.session_preparation import prepare_coding_session

        fs = shell.filesystem
        if not isinstance(fs, LocalFileSystem):
            raise ShellError("Tau chat requires a local filesystem")
        settings = load_provider_settings()
        selection = resolve_provider_selection(
            settings, provider_name=self.provider_name, model=self.model
        )

        async def execute(tool_call_id, arguments, signal=None, on_update=None):
            return await _execute_shell_command(
                shell, self._output_width, self._command_lock, arguments, signal
            )

        prepared = await prepare_coding_session(
            CodingSessionConfig(
                task_group=task_group,
                provider=None,
                model=selection.model,
                storage=InMemorySessionStorage(),
                cwd=fs.native_path(shell.cwd),
                provider_name=selection.provider.name,
                requested_provider=self.provider_name,
                requested_model=self.model,
                provider_settings=settings,
                runtime_provider_config=selection.provider,
                terminal_tool=_terminal_tool(execute),
                file_operations=_file_operations(shell),
                extensions_enabled=False,
            )
        )
        try:
            return await prepared.adopt()
        except BaseException:
            with anyio.CancelScope(shield=True):
                await prepared.abort()
            raise

    async def prompt(
        self,
        shell: Session,
        text: str,
        emit: Emitter,
        *,
        output_width: int,
        task_group: TaskGroup,
    ) -> None:
        self._output_width = output_width
        self._prompting = True
        failure = None
        try:
            if self.conversation is None:
                self.conversation = await self._open(shell, task_group)
            async with aclosing(self.conversation.prompt(text)) as events:
                async for event in events:
                    if event.type == "message_update":
                        update = event.assistant_message_event
                        if update.type == "text_delta" and update.delta:
                            await emit(Event("chat_delta", update.delta))
                    elif event.type == "tool_execution_start":
                        command = (
                            event.args.get("command") if event.tool_name == "anyshell" else None
                        )
                        label = f"$ {command}" if command else f"Tau · {event.tool_name}"
                        await emit(Event("output", label))
                    elif (
                        event.type == "tool_execution_end"
                        and event.tool_name == "edit"
                        and not event.is_error
                        and isinstance(event.result.details, dict)
                    ):
                        patch = event.result.details.get("patch")
                        if isinstance(patch, str) and patch.strip():
                            path = event.result.details.get("path")
                            fs = shell.filesystem
                            title = ""
                            if isinstance(path, str) and isinstance(fs, LocalFileSystem):
                                native = Path(path)
                                if native.is_relative_to(fs.root):
                                    title = "/" + native.relative_to(fs.root).as_posix()
                            await emit(Event("output", DiffOutput(patch, title)))
                    elif event.type == "message_end" and event.message.role == "assistant":
                        if event.message.text.strip():
                            await emit(Event("output", Markdown(event.message.text)))
                        if event.message.stop_reason in {"error", "aborted"}:
                            failure = event.message.error_message or "model request failed"
                        else:
                            failure = None
            if failure:
                raise ShellError(failure)
        finally:
            self._prompting = False

    async def aclose(self) -> None:
        conversation, self.conversation = self.conversation, None
        if conversation is not None:
            await conversation.aclose()

"""Task ownership for a running AnyTau frontend."""

from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine
from contextlib import asynccontextmanager
from functools import wraps
from typing import Any, Concatenate

import anyio
from anyio.abc import TaskGroup


@asynccontextmanager
async def task_scope() -> AsyncIterator[TaskGroup]:
    """Own and cancel a frontend's background tasks."""
    error: BaseException | None = None
    async with anyio.create_task_group() as group:
        try:
            yield group
        except (Exception, anyio.get_cancelled_exc_class()) as exc:
            error = exc
        finally:
            group.cancel_scope.cancel()
    if error is not None:
        raise error


def with_task_group[**P, T](
    function: Callable[Concatenate[TaskGroup, P], Awaitable[T]],
) -> Callable[P, Coroutine[Any, Any, T]]:
    @wraps(function)
    async def run(*args: P.args, **kwargs: P.kwargs) -> T:
        async with task_scope() as group:
            return await function(group, *args, **kwargs)

    return run


type BackgroundTask[T] = anyio.TaskHandle[anyio.Future[T]]


def start_task[T](
    group: TaskGroup | None, awaitable: Awaitable[T], *, name: str | None = None
) -> BackgroundTask[T]:
    """Schedule work and capture its outcome without failing the task group."""
    if group is None:
        if isinstance(awaitable, Coroutine):
            awaitable.close()
        raise RuntimeError("AnyTau background tasks require a task group owned by the caller")

    async def run() -> anyio.Future[T]:
        outcome: anyio.Future[T] = anyio.Future()
        try:
            outcome.return_value = await awaitable
        except (Exception, anyio.get_cancelled_exc_class()) as error:
            outcome.exception = error
        return outcome

    return group.start_soon(run, name=name)


def task_done(task: anyio.TaskHandle[Any]) -> bool:
    return task.status not in (anyio.TaskHandle.Status.PENDING, anyio.TaskHandle.Status.CANCELLING)


def task_result[T](task: BackgroundTask[T]) -> T:
    outcome = task.return_value
    if (error := outcome.exception) is not None:
        raise error
    return outcome.return_value


async def await_task[T](task: BackgroundTask[T]) -> T:
    await task.wait()
    return task_result(task)


async def shield[T](awaitable: Awaitable[T]) -> T:
    with anyio.CancelScope(shield=True):
        return await awaitable
    raise AssertionError("Shielded await did not return")


async def cancellation_error() -> BaseException:
    """Create a cancellation exception for the active backend."""
    with anyio.CancelScope(shield=True) as scope:
        scope.cancel()
        try:
            await anyio.lowlevel.checkpoint()
        except anyio.get_cancelled_exc_class() as error:
            return error
    raise AssertionError("Cancellation checkpoint did not raise")

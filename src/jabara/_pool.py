"""The thread budget of one call and the ordered pool that codes the chunks of an archive's tensors."""

from __future__ import annotations

import os
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from types import TracebackType
from typing import TYPE_CHECKING, Generic, NoReturn, TypeAlias, TypeVar

from jabara.codecs import Codec

if TYPE_CHECKING:
    from typing_extensions import Self


T = TypeVar("T")
R = TypeVar("R")
K = TypeVar("K")


def _check_threads(threads: int | None) -> None:
    if threads is not None and threads < 1:
        raise ValueError(f"threads must be at least 1, got {threads}")


def _thread_count(threads: int | None) -> int:
    _check_threads(threads)
    return min(8, os.cpu_count() or 1) if threads is None else threads


# A pool pays off from two items up: one item runs on the calling thread.
_POOLED = 2


def _map(fn: Callable[[T], R], items: Sequence[T], pool: ThreadPoolExecutor | None) -> list[R]:
    if pool is None or len(items) < _POOLED:
        return [fn(item) for item in items]
    return list(pool.map(fn, items))


def _threaded_copy(codec: Codec, threads: int) -> Codec | None:
    """The copy `codec.with_threads(threads)` returns, checked, or None for a codec without threads of its own."""
    threaded = codec.with_threads(threads)
    if threaded is None:
        return None
    # The index records the original's id and params, and a reader at threads=1 decodes with the original.
    if type(threaded) is not type(codec) or threaded.id != codec.id or threaded.params != codec.params:
        raise TypeError(
            f"codec {codec.id}: with_threads must return a copy of the same class with the same id and params, "
            f"got {type(threaded).__qualname__} {threaded.id} with params {threaded.params!r}"
        )
    return threaded


@dataclass(frozen=True, slots=True)
class _Chunk(Generic[K, R]):
    """`run` codes one chunk of the tensor `key` names, on the pool, or on the calling thread without a pool or, when
    `small` (under `_INLINE_ENCODE_BELOW` or `_INLINE_DECODE_BELOW` bytes), while no task is on the pool."""

    key: K
    run: Callable[[], list[R]]
    small: bool


@dataclass(frozen=True, slots=True)
class _Alone(Generic[K, R]):
    """`run` codes on the calling thread once every earlier result is out, so no pool thread works while it runs: a
    whole tensor with a codec that has threads of its own, or the chunk of a tensor read by itself."""

    key: K
    run: Callable[[], list[R]]


@dataclass(frozen=True, slots=True)
class _End(Generic[K]):
    """The end of the tensor `key` names, yielded in its turn as `(key, None)`."""

    key: K


@dataclass(frozen=True, slots=True)
class _Barrier:
    """A point that every earlier result passes before the next task is taken; it yields nothing. It goes before a
    base tensor that the task source decodes whole on the same workers."""


# One step of `_Workers.ordered`: each `run` returns the results of one or more chunks.
_Task: TypeAlias = "_Chunk[K, R] | _Alone[K, R] | _End[K] | _Barrier"


def _unreachable(task: NoReturn) -> NoReturn:
    raise AssertionError(f"not a task: {task!r}")


class _Workers:
    """The thread budget of one call: a pool of `threads` threads, or, with `threads=1`, the calling thread alone.

    `ordered` runs the chunks of every tensor of the call on the pool, so chunks of different tensors are coded
    together, except a small chunk while none of the call is on the pool, which runs on the calling thread. It hands
    back the results in task order, so nothing a caller writes or raises depends on which chunk finishes first.
    At most `window` tasks are in flight: submitted, or done and waiting for an earlier one.
    A task of a delta tensor decodes the base chunk it refers to itself, so the window holds for the base's chunks too.
    A base decoded with a codec that has threads of its own is decoded whole with these same workers behind a barrier,
    so its chunks start when no earlier chunk is in flight and the window holds for them too.
    """

    def __init__(self, threads: int) -> None:
        self.threads = threads
        self.pool = ThreadPoolExecutor(threads) if threads > 1 else None
        self.window = 2 * threads if self.pool is not None else 1

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        if self.pool is not None:
            self.pool.shutdown(cancel_futures=True)  # waits for the tasks already running

    def threaded(self, codec: Codec) -> Codec | None:
        """The copy of `codec` with this budget's threads inside, or None to code its chunks on the pool."""
        return _threaded_copy(codec, self.threads) if self.pool is not None else None

    def ordered(self, tasks: Iterable[_Task[K, R]]) -> Iterator[tuple[K, list[R] | None]]:
        """Yield `(task.key, task.run())` for each task, in task order; `(key, None)` for an `_End`, and nothing for
        a `_Barrier`.

        A task's exception is raised where its result would be yielded, after every earlier result. An `Exception`
        from `tasks` itself (the caller refusing the next tensor) is raised after every result of the tasks taken
        before it, as when each tensor ran to the end before the next was looked at. An `_Alone` task, and a
        `_Barrier`, wait until every earlier result is out, so no pool thread works while it runs and no earlier
        chunk is held while it goes on. A `small` `_Chunk` runs on the calling thread when no task is on the pool,
        and otherwise goes to the pool behind them: run inline, it would first wait for the pool to empty, and the
        pool would idle while a file of large and small tensors goes on.
        """
        pending: deque[tuple[K, Future[list[R]] | None]] = deque()
        on_pool = 0  # the entries of `pending` that are not ends; counted here, since ends can pile up

        def take(keep: int) -> Iterator[tuple[K, list[R] | None]]:
            """Yield from the front of `pending` until at most `keep` of its tasks are on the pool. Ends take no
            room in the window, and one at the front is yielded at once.
            """
            nonlocal on_pool
            while pending and (pending[0][1] is None or on_pool > keep):
                key, future = pending.popleft()
                if future is None:
                    yield key, None
                else:
                    on_pool -= 1
                    yield key, future.result()

        source = iter(tasks)
        refusal: Exception | None = None
        try:
            while True:
                try:
                    task = next(source)
                except StopIteration:
                    break
                except Exception as e:  # noqa: BLE001 - raised below, once the results of the earlier tasks are out
                    refusal = e
                    break
                pool = self.pool
                match task:
                    case _Chunk() if pool is not None and not (task.small and on_pool == 0):
                        pending.append((task.key, pool.submit(task.run)))
                        on_pool += 1
                    case _End():
                        pending.append((task.key, None))
                    case _Chunk() | _Alone():
                        if pending:
                            yield from take(0)
                        yield task.key, task.run()
                        continue
                    case _Barrier():
                        if pending:
                            yield from take(0)
                        continue
                    case _:
                        _unreachable(task)
                yield from take(self.window - 1)
            yield from take(0)
            if refusal is not None:
                raise refusal
        finally:
            for _, future in pending:
                if future is not None:
                    future.cancel()

"""Bounded process execution with explicit child-process ownership.

Each spawned process receives initialization data once, and only ``workers``
results can be waiting for an earlier result in ordered mode. Small metadata
receipts may instead be returned as completed, refilling idle workers before
yielding. The caller must exhaust or close either iterator; closing also
terminates outstanding work.
"""
from __future__ import annotations

from contextlib import contextmanager
import logging
import multiprocessing as mp
from multiprocessing.connection import wait
import os
import signal
import threading
import time
import traceback
from typing import Any, Callable, Iterable, Iterator, Optional, Sequence


class RemoteWorkerError(RuntimeError):
    """A worker failed, exited unexpectedly, or could not transport a result."""


def platform_worker_limit() -> Optional[int]:
    """Return the scheduler's platform cap, or None when no cap is needed.

    Python 3.11/3.12 on Windows can wait on at most 63 handles after reserving
    one for SIGINT. This scheduler waits on one pipe per worker and does not
    include process sentinels in that wait. POSIX has no corresponding cap.
    """
    return 63 if os.name == "nt" else None


def effective_worker_count(requested: int, task_count: int) -> int:
    """Apply the available-task and platform limits to a validated request."""
    limit = platform_worker_limit()
    return min(requested, task_count) if limit is None else min(requested, task_count, limit)


@contextmanager
def _spawn_thread_environment(worker_threads):
    """Limit numerical imports in children before their initializer can run.

    Under spawn, unpickling a function can import NumPy before threadpoolctl.
    Restore the parent's exact environment after process creation.
    """
    names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS")
    previous = {name: os.environ.get(name) for name in names}
    try:
        for name in names:
            os.environ[name] = str(worker_threads)
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@contextmanager
def _complete_start_before_sigint():
    """Deliver Ctrl-C only after Process.start has retained the child handle.

    The Python handler defers interrupts even if another existing parent thread
    receives SIGINT.  On POSIX the spawning thread also blocks SIGINT, so the
    child inherits protection throughout bootstrap/imports.  Neither measure
    alone covers both the parent and the not-yet-initialized child.
    """
    previous_handler = signal.getsignal(signal.SIGINT)
    defer_handler = (threading.current_thread() is threading.main_thread()
                     and callable(previous_handler))
    pending = []

    def defer(signum, frame):
        if not pending:
            pending.append((signum, frame))

    if defer_handler:
        signal.signal(signal.SIGINT, defer)
    previous_mask = None
    try:
        if hasattr(signal, "pthread_sigmask"):
            previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
        yield
    finally:
        # Restore the mask while the temporary Python handler is still active:
        # an OS-pending signal must be recorded before restoring the handler.
        try:
            if previous_mask is not None:
                signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)
        finally:
            if defer_handler:
                signal.signal(signal.SIGINT, previous_handler)
                if pending:
                    previous_handler(*pending[0])


def _worker_entry(connection, function, initializer, initargs, worker_threads):
    # The parent owns cancellation.  A Ctrl-C must not leave child processes
    # trying to write tracebacks or incomplete results into an abandoned pipe.
    if hasattr(signal, "SIGINT"):
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if hasattr(signal, "pthread_sigmask"):
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT})
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = str(worker_threads)
    try:
        from threadpoolctl import threadpool_limits
        # Imports in __main__ can already have loaded numerical libraries under
        # spawn.  Apply runtime limits too, and keep the controller alive.
        with threadpool_limits(limits=worker_threads):
            if initializer is not None:
                initializer(*initargs)
            # Initializers may import a numerical library for the first time.
            with threadpool_limits(limits=worker_threads):
                connection.send({"kind": "ready", "pid": os.getpid()})
                while True:
                    task = connection.recv()
                    if task is None:
                        break
                    index, item = task
                    started_at = time.time()
                    start = time.perf_counter()
                    try:
                        value = function(item)
                        connection.send({
                            "kind": "result", "index": index, "pid": os.getpid(),
                            "started_at": started_at, "finished_at": time.time(),
                            "elapsed_seconds": time.perf_counter() - start,
                            "value": value,
                        })
                    except BaseException as exc:
                        connection.send({"kind": "error", "index": index,
                                         "pid": os.getpid(), "error_type": type(exc).__name__,
                                         "message": str(exc), "traceback": traceback.format_exc()})
                        break
    except (EOFError, BrokenPipeError):
        pass  # The parent was interrupted or rejected another worker result.
    except BaseException as exc:
        try:
            connection.send({"kind": "error", "pid": os.getpid(),
                             "error_type": type(exc).__name__, "message": str(exc),
                             "traceback": traceback.format_exc()})
        except (EOFError, BrokenPipeError, OSError):
            pass
    finally:
        connection.close()


def _stop_workers(records, successful):
    started = []
    for record in records:
        if record["process"].pid is None:
            record["connection"].close()
            record["process"].close()
        else:
            started.append(record)
    records = started
    if successful:
        for record in records:
            try:
                record["connection"].send(None)
            except (OSError, EOFError):
                pass
    else:
        for record in records:
            if record["process"].is_alive():
                record["process"].terminate()
    deadline = time.monotonic() + 3.0
    for record in records:
        record["process"].join(max(0.0, deadline - time.monotonic()))
    for record in records:
        process = record["process"]
        if process.is_alive():
            process.kill()
    deadline = time.monotonic() + 3.0
    for record in records:
        process = record["process"]
        process.join(max(0.0, deadline - time.monotonic()))
        record["connection"].close()
        if not process.is_alive():
            process.close()


def ordered_process_map(
    function: Callable[[Any], Any], items: Iterable[Any], *, workers: int,
    worker_threads: int = 1, initializer: Optional[Callable[..., None]] = None,
    initargs: Sequence[Any] = (),
) -> Iterator[dict]:
    """Yield result/timing records in input order from real spawn workers.

    Bounded lookahead limits retained large model results. For small private
    artifact receipts use ``unordered_process_map`` to avoid straggler stalls.
    """
    yield from _process_map(function, items, workers=workers, worker_threads=worker_threads,
                            initializer=initializer, initargs=initargs, ordered=True)


def unordered_process_map(
    function: Callable[[Any], Any], items: Iterable[Any], *, workers: int,
    worker_threads: int = 1, initializer: Optional[Callable[..., None]] = None,
    initargs: Sequence[Any] = (),
) -> Iterator[dict]:
    """Yield small result/timing records as completed, retaining input indexes.

    Each record's ``index`` identifies the original input item. Idle workers
    receive their next task before a completed result is yielded, so a slow
    earlier task or consumer-side receipt validation does not stop other work.
    This mode is intended for small receipts, not large daily result arrays.
    """
    yield from _process_map(function, items, workers=workers, worker_threads=worker_threads,
                            initializer=initializer, initargs=initargs, ordered=False)


def _process_map(
    function: Callable[[Any], Any], items: Iterable[Any], *, workers: int,
    worker_threads: int, initializer: Optional[Callable[..., None]],
    initargs: Sequence[Any], ordered: bool,
) -> Iterator[dict]:
    """Shared owned-process lifecycle for ordered and completed-result modes.

    ``function`` and ``initializer`` must be importable module-level callables;
    use the standard ``if __name__ == '__main__':`` guard in Python programs.
    Worker crashes are detected without waiting forever for a missing result.
    Infrastructure/task errors abort the pool.  Applications may return their
    own structured error values when selected task failures are recoverable.
    """
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    if isinstance(worker_threads, bool) or not isinstance(worker_threads, int) or worker_threads < 1:
        raise ValueError("worker_threads must be a positive integer")
    items = list(items)
    if not items:
        return
    context = mp.get_context("spawn")
    count = effective_worker_count(workers, len(items))
    if count < min(workers, len(items)):
        logging.getLogger("cmipkit.parallel").warning(
            "Windows process-wait limit reduces workers from %d to %d", workers, count)
    records = []
    successful = False
    try:
        for index in range(count):
            parent, child = context.Pipe(duplex=True)
            process = context.Process(target=_worker_entry,
                                      args=(child, function, initializer, tuple(initargs), worker_threads),
                                      name=f"cmip-worker-{index + 1}")
            # Register ownership before start(), so an interrupt immediately
            # after it launches cannot leave an untracked live child.
            records.append({"process": process, "connection": parent,
                            "ready": False, "task": None})
            # spawn can launch an OS child and block transferring initargs
            # before assigning Process._popen.  Defer SIGINT across that gap.
            with _complete_start_before_sigint():
                try:
                    with _spawn_thread_environment(worker_threads):
                        process.start()
                finally:
                    child.close()
        by_connection = {r["connection"]: r for r in records}
        pending = {}
        next_submit = 0
        next_yield = 0

        def submit_idle():
            nonlocal next_submit
            if all(record["ready"] for record in records):
                for record in records:
                    if (record["task"] is None and next_submit < len(items)
                            and (not ordered or next_submit < next_yield + count)):
                        record["connection"].send((next_submit, items[next_submit]))
                        record["task"] = next_submit
                        next_submit += 1

        while next_yield < len(items):
            connections = wait(list(by_connection), timeout=0.2)
            for connection in connections:
                record = by_connection[connection]
                try:
                    message = connection.recv()
                except (EOFError, OSError) as exc:
                    process = record["process"]
                    process.join(timeout=0.1)
                    raise RemoteWorkerError(
                        f"worker {process.pid} exited unexpectedly (exitcode={process.exitcode}, "
                        f"task={record['task']}); inspect the worker log") from exc
                if message.get("kind") == "ready":
                    record["ready"] = True
                elif message.get("kind") == "error":
                    raise RemoteWorkerError(
                        f"worker {message.get('pid')} task {message.get('index', 'initialization')} "
                        f"failed: {message.get('error_type')}: {message.get('message')}\n"
                        f"{message.get('traceback', '')}")
                elif message.get("kind") == "result":
                    if message.get("index") != record["task"]:
                        raise RemoteWorkerError("worker returned an unexpected task index")
                    pending[message["index"]] = message
                    record["task"] = None
                else:
                    raise RemoteWorkerError("worker returned an invalid protocol message")
            for record in records:
                process = record["process"]
                if process.exitcode is not None:
                    raise RemoteWorkerError(
                        f"worker {process.pid} exited unexpectedly (exitcode={process.exitcode}, "
                        f"task={record['task']}); inspect the worker log")
            if ordered:
                # Preserve bounded lookahead for large model result payloads.
                while next_yield in pending:
                    message = pending.pop(next_yield)
                    message.pop("kind", None)
                    yield message
                    next_yield += 1
                submit_idle()
            else:
                # One active task per worker remains the concurrency bound.
                # Refill before yielding: consumers may spend time checking
                # artifact hashes while subsequent tiles continue to compute.
                submit_idle()
                while pending:
                    message = pending.pop(next(iter(pending)))
                    message.pop("kind", None)
                    next_yield += 1
                    yield message
        successful = True
    finally:
        _stop_workers(records, successful)

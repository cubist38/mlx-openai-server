"""Tests for :class:`app.core.inference_worker.InferenceWorker`."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager, nullcontext
import threading
import types
from typing import Any

import pytest

from app.core.inference_worker import InferenceWorker


@pytest.mark.asyncio
async def test_submit_runs_inside_worker_thread_local_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Submitted work should execute inside the worker-owned MLX stream context."""
    fake_mlx = types.ModuleType("mlx")
    fake_mx = types.ModuleType("mlx.core")
    local = threading.local()
    stream_obj = object()

    fake_mx.default_device = lambda: "gpu"
    fake_mx.new_thread_local_stream = lambda device: stream_obj

    @contextmanager
    def fake_stream(stream: object) -> Any:
        local.active_stream = stream
        try:
            yield
        finally:
            local.active_stream = None

    fake_mx.stream = fake_stream
    fake_mlx.core = fake_mx
    monkeypatch.setitem(__import__("sys").modules, "mlx", fake_mlx)
    monkeypatch.setitem(__import__("sys").modules, "mlx.core", fake_mx)

    worker = InferenceWorker()
    worker.start()
    try:
        result = await worker.submit(
            lambda: local.active_stream is stream_obj and worker._stream is stream_obj
        )
    finally:
        worker.stop()

    assert result is True
    assert worker._stream is None


@pytest.mark.asyncio
async def test_cancelled_submission_is_skipped_in_queue() -> None:
    """A cancelled request must not run when the worker reaches it."""
    worker = InferenceWorker()
    ran = threading.Event()
    pending = asyncio.create_task(worker.submit(ran.set))
    await asyncio.sleep(0)
    assert worker.get_stats()["queue_size"] == 1
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending

    worker.start()
    try:
        assert await worker.submit(lambda: "next") == "next"
        assert not ran.is_set()
    finally:
        worker.stop()


@pytest.mark.asyncio
async def test_submit_timeout_releases_running_work(monkeypatch: pytest.MonkeyPatch) -> None:
    """A timeout should signal the running call and free the worker for a retry."""
    worker = InferenceWorker(timeout=0.25)
    monkeypatch.setattr(worker, "_create_stream_context", lambda: nullcontext)
    started = threading.Event()
    cancelled = threading.Event()

    def generate(*, cancel_event: threading.Event) -> None:
        """Wait for the caller to give up, with a bound for test failures."""
        started.set()
        cancel_event.wait(timeout=2)

    worker.start()
    try:
        with pytest.raises(TimeoutError, match="Inference timed out"):
            await worker.submit(generate, cancel_event=cancelled)
        assert started.is_set()
        assert cancelled.is_set()
        assert await worker.submit(lambda: "retry") == "retry"
    finally:
        cancelled.set()
        worker.stop()

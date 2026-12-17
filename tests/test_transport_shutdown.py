"""Exercise server shutdown at explicit points in the RPC lifecycle."""

from __future__ import annotations

import concurrent.futures
import socket
import threading
from collections.abc import Iterator

import pytest

from tinyros import ConnectionLost, TinyClient, TinyServer

WAIT = 5.0
RunningRPC = tuple[
    TinyServer, TinyClient, threading.Event, threading.Event, list[str]
]


@pytest.fixture
def running_rpc(
    free_port: int,
) -> Iterator[RunningRPC]:
    server = TinyServer("shutdown", "127.0.0.1", free_port, workers=1)
    entered = threading.Event()
    release = threading.Event()
    calls: list[str] = []

    def callback(value: str) -> str:
        calls.append(value)
        if value in {"running", "raises"}:
            entered.set()
            assert release.wait(WAIT)
        if value == "raises":
            raise ValueError("callback failed")
        return value

    server.bind("stop", callback)
    server.start()
    client = TinyClient("127.0.0.1", free_port, "shutdown")
    try:
        yield server, client, entered, release, calls
    finally:
        release.set()
        server.close()
        client.close()


def _signal_pool_shutdown(
    server: TinyServer, monkeypatch: pytest.MonkeyPatch
) -> threading.Event:
    draining = threading.Event()
    shutdown = server._pool.shutdown

    def signal(*, wait: bool, cancel_futures: bool) -> None:
        draining.set()
        shutdown(wait=wait, cancel_futures=cancel_futures)

    monkeypatch.setattr(server._pool, "shutdown", signal)
    return draining


@pytest.mark.parametrize("value", ["running", "raises"])
def test_close_preserves_reply_after_reader_exits(
    running_rpc: RunningRPC, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    server, client, entered, release, _ = running_rpc
    draining = _signal_pool_shutdown(server, monkeypatch)
    reply = client.call("stop", value)
    assert entered.wait(WAIT)
    with server._conns_lock:
        (reader,) = server._reader_threads.values()

    with concurrent.futures.ThreadPoolExecutor() as executor:
        closed = executor.submit(server.close)
        try:
            assert draining.wait(WAIT)
            reader.join(WAIT)
            assert not reader.is_alive()
            assert not closed.done()
            assert not reply.done()
        finally:
            release.set()
        if value == "raises":
            with pytest.raises(ValueError, match="callback failed"):
                reply.result(WAIT)
        else:
            assert reply.result(WAIT) == value
        closed.result(WAIT)


@pytest.mark.parametrize(
    "dequeued", [False, True], ids=["cancelled", "dequeued-during-close"]
)
def test_close_prevents_queued_callback(
    running_rpc: RunningRPC, monkeypatch: pytest.MonkeyPatch, dequeued: bool
) -> None:
    server, client, entered, release, calls = running_rpc
    running = client.call("stop", "running")
    assert entered.wait(WAIT)

    submit = server._pool.submit
    scheduled: concurrent.futures.Future[concurrent.futures.Future] = (
        concurrent.futures.Future()
    )

    def capture(*args, **kwargs):
        job = submit(*args, **kwargs)
        scheduled.set_result(job)
        return job

    monkeypatch.setattr(server._pool, "submit", capture)
    queued = client.call("stop", "queued")
    job = scheduled.result(WAIT)
    finished = threading.Event()
    job.add_done_callback(lambda _: finished.set())
    draining = threading.Event()
    cancel = threading.Event()
    shutdown = server._pool.shutdown

    def pause_before_cancel(*, wait: bool, cancel_futures: bool) -> None:
        draining.set()
        if dequeued:
            assert cancel.wait(WAIT)
        shutdown(wait=wait, cancel_futures=cancel_futures)

    monkeypatch.setattr(server._pool, "shutdown", pause_before_cancel)
    with concurrent.futures.ThreadPoolExecutor() as executor:
        closed = executor.submit(server.close)
        try:
            assert draining.wait(WAIT)
            if dequeued:
                release.set()
            assert finished.wait(WAIT)
            assert job.cancelled() is not dequeued
            assert not queued.done()
        finally:
            cancel.set()
            release.set()
        assert running.result(WAIT) == "running"
        with pytest.raises(ConnectionLost):
            queued.result(WAIT)
        closed.result(WAIT)
    assert calls == ["running"]


def test_close_rejects_submission_waiting_for_slot(
    running_rpc: RunningRPC, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, client, entered, release, calls = running_rpc
    draining = _signal_pool_shutdown(server, monkeypatch)
    running = client.call("stop", "running")
    assert entered.wait(WAIT)

    waiting = threading.Event()
    resume = threading.Event()
    acquire = server._pool_semaphore.acquire

    def wait_for_slot(*args, **kwargs):
        waiting.set()
        assert resume.wait(WAIT)
        return acquire(*args, **kwargs)

    submitted = threading.Event()
    submit = server._pool.submit

    def capture(*args, **kwargs):
        submitted.set()
        return submit(*args, **kwargs)

    monkeypatch.setattr(server._pool_semaphore, "acquire", wait_for_slot)
    monkeypatch.setattr(server._pool, "submit", capture)
    late = client.call("stop", "late")
    assert waiting.wait(WAIT)
    with server._conns_lock:
        (reader,) = server._reader_threads.values()

    with concurrent.futures.ThreadPoolExecutor() as executor:
        closed = executor.submit(server.close)
        try:
            assert draining.wait(WAIT)
            resume.set()
            reader.join(WAIT)
            assert not reader.is_alive()
            assert not submitted.is_set()
        finally:
            resume.set()
            release.set()
        assert running.result(WAIT) == "running"
        with pytest.raises(ConnectionLost):
            late.result(WAIT)
        closed.result(WAIT)
    assert calls == ["running"]


def test_close_completes_if_peer_disconnects_during_drain(
    running_rpc: RunningRPC, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, client, entered, release, calls = running_rpc
    draining = _signal_pool_shutdown(server, monkeypatch)
    client.call("stop", "running")
    assert entered.wait(WAIT)

    with concurrent.futures.ThreadPoolExecutor() as executor:
        closed = executor.submit(server.close)
        try:
            assert draining.wait(WAIT)
            client.close(timeout=WAIT)
        finally:
            release.set()
        closed.result(WAIT)
    assert calls == ["running"]
    assert not server._conns
    assert not server._conn_send_locks
    assert not server._reader_threads


def test_close_rejects_accepted_socket_after_zero_timeout(
    free_port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    accepted = threading.Event()
    resume = threading.Event()
    server = TinyServer("late-accept", "127.0.0.1", free_port)
    accept = socket.socket.accept

    def pause_after_accept(listener):
        peer = accept(listener)
        if listener is server._server_sock:
            accepted.set()
            assert resume.wait(WAIT)
        return peer

    monkeypatch.setattr(socket.socket, "accept", pause_after_accept)
    server.start()
    with socket.create_connection(
        ("127.0.0.1", free_port), timeout=WAIT
    ) as peer:
        try:
            assert accepted.wait(WAIT)
            server.close(timeout=0)
        finally:
            resume.set()
            server.close()
            assert server._accept_thread is not None
            server._accept_thread.join(WAIT)
        assert not server._accept_thread.is_alive()
        assert peer.recv(1) == b""
        assert not server._conns
        assert not server._reader_threads

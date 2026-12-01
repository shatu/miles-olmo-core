"""Weight-bucket requests survive an event-loop stall that outlasts the keep-alive expiry.

Reproduces the A4B post-save publication crash (01M8RNZ1Y9 after the step-39 and step-59 saves) with real HTTP and
no engine: a request takes an idle pooled connection, the loop is blocked past the keep-alive expiry, and a later
request's pool maintenance closes that connection under it. The servers keep connections open for 60 s, as miles'
SGLang engines do, so every failure is the client's own.
"""

import asyncio
import multiprocessing
import socket
import time

import httpx
import pytest
import uvicorn

from miles.utils import http_utils

ENGINES = 8
STALL_AFTER = 5  # requests 0..5 take their connections before the stall, 6..7 after
EXPIRY_S = 0.2  # stands in for httpx's 5 s keep-alive expiry
STALL_S = 0.6


async def app(scope, receive, send):
    while (await receive()).get("more_body", False):
        pass
    await asyncio.sleep(0.05)  # an engine waiting for the broadcast
    await send({"type": "http.response.start", "status": 200, "headers": [(b"content-length", b"2")]})
    await send({"type": "http.response.body", "body": b"{}"})


def serve(pipe):
    sockets = []
    for _ in range(ENGINES):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        sock.listen(128)
        sockets.append(sock)
    pipe.send([sock.getsockname()[1] for sock in sockets])

    async def main():
        servers = [
            uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off", timeout_keep_alive=60))
            for _ in sockets
        ]
        await asyncio.gather(*(server.serve(sockets=[sock]) for server, sock in zip(servers, sockets, strict=True)))

    asyncio.run(main())


@pytest.fixture(scope="module")
def engine_urls():
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    server = context.Process(target=serve, args=(child,))
    server.start()
    assert parent.poll(10), "HTTP fixture did not bind"
    urls = [f"http://127.0.0.1:{port}/update_weights_from_distributed" for port in parent.recv()]
    deadline = time.monotonic() + 10
    for url in urls:
        while True:
            try:
                httpx.post(url, timeout=0.5)
                break
            except httpx.TransportError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.01)
    yield urls
    server.terminate()
    server.join(timeout=5)


def failures_after_a_stall(provider, urls, monkeypatch):
    limits = provider._LIMITS
    monkeypatch.setattr(
        provider,
        "_LIMITS",
        httpx.Limits(
            max_connections=limits.max_connections,
            max_keepalive_connections=limits.max_keepalive_connections,
            keepalive_expiry=EXPIRY_S,
        ),
    )
    monkeypatch.setattr(provider, "_clients", {})

    async def scenario():
        client = provider.client()
        await asyncio.gather(*(client.post(url) for url in urls))  # the previous bucket

        async def stall():
            time.sleep(STALL_S)

        tasks = []
        for index, url in enumerate(urls):
            tasks.append(asyncio.create_task(client.post(url)))
            if index == STALL_AFTER:
                tasks.append(asyncio.create_task(stall()))
        results = await asyncio.gather(*tasks, return_exceptions=True)
        await client.aclose()
        return [type(result).__name__ for result in results if isinstance(result, BaseException)]

    return asyncio.run(scenario())


def test_shared_keep_alive_client_loses_requests_to_a_loop_stall(engine_urls, monkeypatch):
    """Documents the race the fresh-connection client exists for. If an httpcore upgrade fixes it, this fails and
    request_bucket can go back to the shared client."""
    failed = failures_after_a_stall(http_utils.GeneralHttpClientProvider, engine_urls, monkeypatch)
    assert failed and set(failed) == {"ReadError"}


def test_fresh_connection_client_survives_a_loop_stall(engine_urls, monkeypatch):
    assert failures_after_a_stall(http_utils.FreshConnectionHttpClientProvider, engine_urls, monkeypatch) == []

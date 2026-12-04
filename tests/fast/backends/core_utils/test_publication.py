"""Check the flattened wire contract independently of CUDA placement."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
import torch
from miles.backends.core_utils.publication import publication
from miles.utils import http_utils


@pytest.mark.parametrize("fails", [False, True])
def test_engine_diagnostics_preserve_result_and_identity(monkeypatch, fails):
    monkeypatch.setenv("OI_MILES_PUBLICATION_DIAGNOSTICS", "1")
    trace = Mock()
    monkeypatch.setattr(publication, "trace", trace)
    remote = AsyncMock(return_value={"success": True})
    engine = SimpleNamespace(server_url="http://engine-node:12345", _make_request=remote)
    if fails:
        remote.side_effect = RuntimeError("engine failed")
        with pytest.raises(RuntimeError, match="engine failed"):
            asyncio.run(publication.request_bucket(engine, {}, 8))
    else:
        assert asyncio.run(publication.request_bucket(engine, {}, 8)) == {"success": True}
    phases = [call.args[0] for call in trace.call_args_list]
    assert phases == ["engine_request_start", "engine_request_error" if fails else "engine_request_complete"]
    for call in trace.call_args_list:
        assert call.kwargs["engine_index"] == 8
        assert call.kwargs["address"] == engine.server_url
    remote.assert_awaited_once()
    assert remote.await_args.args == ("update_weights_from_distributed", {})


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("fails", [False, True])
def test_publication_diagnostics_retire_watchdog(monkeypatch, enabled, fails):
    monkeypatch.setenv("OI_MILES_PUBLICATION_DIAGNOSTICS", "1" if enabled else "0")
    start = Mock()
    cancel = Mock()
    monkeypatch.setattr(publication.faulthandler, "dump_traceback_later", start)
    monkeypatch.setattr(publication.faulthandler, "cancel_dump_traceback_later", cancel)

    @publication.diagnose_update
    def update(value):
        if fails:
            raise RuntimeError("publication failed")
        return value

    if fails:
        with pytest.raises(RuntimeError, match="publication failed"):
            update(7)
    else:
        assert update(7) == 7
    assert start.call_count == cancel.call_count == int(enabled)
    if enabled:
        start.assert_called_once_with(60, repeat=True)


def test_flattened_broadcast_preserves_mixed_dtypes_and_order(monkeypatch):
    updater = publication.FlattenedDistributedUpdater.__new__(publication.FlattenedDistributedUpdater)
    updater._is_src_rank = True
    updater._group_name = "test"
    updater._model_update_groups = object()
    remote = AsyncMock(return_value={"success": True})
    updater.rollout_engines = [SimpleNamespace(_make_request=remote)]
    broadcast = Mock(return_value=SimpleNamespace(wait=lambda: None))
    monkeypatch.setattr(publication.dist, "broadcast", broadcast)
    # Non-contiguous expert transpose and mixed dtype exercise the byte contract.
    tensors = [
        ("expert", torch.arange(12, dtype=torch.bfloat16).reshape(3, 4).T),
        ("decay", torch.tensor([0.125, 1.234567], dtype=torch.float32)),
    ]
    updater.update_bucket_weights(tensors, weight_version=7)
    assert broadcast.call_count == 1
    flat = broadcast.call_args.args[0]
    operation, payload = remote.call_args.args
    assert operation == "update_weights_from_distributed"
    assert payload["weight_version"] == "7"
    offset = 0
    for name, dtype, shape in zip(payload["names"], payload["dtypes"], payload["shapes"], strict=True):
        original = dict(tensors)[name]
        restored = flat[offset : offset + original.nbytes].view(getattr(torch, dtype)).reshape(shape)
        torch.testing.assert_close(restored, original, rtol=0, atol=0)
        offset += original.nbytes
    assert offset == flat.numel()
    remote.return_value = {"success": False, "message": "load rejected"}
    with pytest.raises(RuntimeError, match="load rejected"):
        updater.update_bucket_weights(tensors, weight_version=8)


def test_dispatched_counts_every_request():
    dispatched = publication.Dispatched(3)
    assert not dispatched.wait(0.01)
    for _ in range(3):
        dispatched.mark()
    assert dispatched.wait(0.01)
    assert publication.Dispatched(0).wait(0)


def test_every_engine_request_starts_before_the_broadcast(monkeypatch):
    """The trainer enters dist.broadcast only after all engines' bucket requests are handed to the loop
    (01M8QTNCX3: the broadcast began with half the requests unsent, behind a 19.8 s event-loop stall)."""
    started = []

    def engine(index):
        async def make_request(operation, payload, **kwargs):
            started.append(index)
            await asyncio.sleep(0.01)
            return {"success": True}

        return SimpleNamespace(_make_request=make_request)

    updater = publication.FlattenedDistributedUpdater.__new__(publication.FlattenedDistributedUpdater)
    updater._is_src_rank = True
    updater._group_name = "test"
    updater._model_update_groups = object()
    updater.rollout_engines = [engine(i) for i in range(16)]
    seen_at_broadcast = []

    def broadcast(*args, **kwargs):
        seen_at_broadcast.append(sorted(started))
        return SimpleNamespace(wait=lambda: None)

    monkeypatch.setattr(publication.dist, "broadcast", broadcast)
    updater.update_bucket_weights([("w", torch.ones(4, dtype=torch.bfloat16))], weight_version=1)
    assert seen_at_broadcast == [list(range(16))]


@pytest.mark.parametrize("diagnostics", ["0", "1"])
def test_bucket_requests_use_a_client_without_idle_connections(monkeypatch, diagnostics):
    """A pooled keep-alive connection can be closed under a bucket request after a loop stall (01M8RNZ1Y9 steps 39,
    59); bucket requests use the fresh-connection client instead of the shared one."""
    monkeypatch.setenv("OI_MILES_PUBLICATION_DIAGNOSTICS", diagnostics)
    monkeypatch.setattr(publication, "trace", Mock())
    remote = AsyncMock(return_value={"success": True})
    engine = SimpleNamespace(server_url="http://engine-node:12345", _make_request=remote)

    async def scenario():
        await publication.request_bucket(engine, {}, 0)
        return http_utils.FreshConnectionHttpClientProvider.client(), http_utils.GeneralHttpClientProvider.client()

    fresh, shared = asyncio.run(scenario())
    assert remote.await_args.kwargs["client"] is fresh
    assert fresh is not shared
    assert http_utils.FreshConnectionHttpClientProvider._LIMITS.max_keepalive_connections == 0


def _connect_failure(kind):
    request = httpx.Request("POST", "http://engine-node:12345/update_weights_from_distributed")
    return kind("connect failed", request=request)


@pytest.mark.parametrize("diagnostics", ["0", "1"])
def test_bucket_request_retries_a_connection_that_never_opened(monkeypatch, diagnostics):
    """Right after a checkpoint save, opening a connection to the engines timed out on every engine at once
    (01M8X45S9K steps 99 and 139, 01M8WNPFEY step 319). The request never reached the engine, so it is sent again."""
    monkeypatch.setenv("OI_MILES_PUBLICATION_DIAGNOSTICS", diagnostics)
    monkeypatch.setattr(publication, "trace", Mock())
    monkeypatch.setattr(publication, "CONNECT_RETRY_S", 0.0)
    remote = AsyncMock(
        side_effect=[_connect_failure(httpx.ConnectTimeout), _connect_failure(httpx.ConnectError), {"success": True}]
    )
    engine = SimpleNamespace(server_url="http://engine-node:12345", _make_request=remote)
    assert asyncio.run(publication.request_bucket(engine, {"names": ["w"]}, 3)) == {"success": True}
    assert remote.await_count == 3
    for call in remote.await_args_list:
        assert call.args == ("update_weights_from_distributed", {"names": ["w"]})


def test_bucket_request_gives_up_after_the_connect_attempts(monkeypatch):
    monkeypatch.setattr(publication, "CONNECT_RETRY_S", 0.0)
    remote = AsyncMock(side_effect=_connect_failure(httpx.ConnectTimeout))
    engine = SimpleNamespace(server_url="http://engine-node:12345", _make_request=remote)
    with pytest.raises(httpx.ConnectTimeout):
        asyncio.run(publication.request_bucket(engine, {}, 0))
    assert remote.await_count == publication.CONNECT_ATTEMPTS


@pytest.mark.parametrize("error", [httpx.ReadError, httpx.ReadTimeout, httpx.RemoteProtocolError])
def test_bucket_request_is_not_resent_once_it_may_have_reached_the_engine(monkeypatch, error):
    """Only a connection that never opened is retried: an engine that got the request may already be in the
    broadcast, and a second request would desynchronize it."""
    monkeypatch.setattr(publication, "CONNECT_RETRY_S", 0.0)
    remote = AsyncMock(side_effect=_connect_failure(error))
    engine = SimpleNamespace(server_url="http://engine-node:12345", _make_request=remote)
    with pytest.raises(error):
        asyncio.run(publication.request_bucket(engine, {}, 0))
    remote.assert_awaited_once()


def test_bucket_client_waits_longer_to_connect():
    timeout = http_utils.FreshConnectionHttpClientProvider._TIMEOUT
    assert timeout.connect == 60.0
    assert timeout.read is None
    assert http_utils.GeneralHttpClientProvider._TIMEOUT.connect == 10.0


@pytest.mark.parametrize("inside_update", [False, True])
def test_bucket_watchdog_dumps_stacks_per_bucket(monkeypatch, inside_update):
    monkeypatch.setenv("OI_MILES_PUBLICATION_DIAGNOSTICS", "1")
    monkeypatch.setattr(publication, "trace", Mock())
    calls = []
    monkeypatch.setattr(
        publication.faulthandler, "dump_traceback_later", lambda seconds, repeat: calls.append(("arm", seconds))
    )
    monkeypatch.setattr(publication.faulthandler, "cancel_dump_traceback_later", lambda: calls.append(("cancel",)))

    def bucket():
        with publication.bucket_watchdog():
            calls.append(("bucket",))

    if inside_update:
        publication.diagnose_update(bucket)()
        assert calls == [
            ("arm", publication.UPDATE_DUMP_S),
            ("arm", publication.BUCKET_DUMP_S),
            ("bucket",),
            ("arm", publication.UPDATE_DUMP_S),
            ("cancel",),
        ]
    else:
        bucket()
        assert calls == [("arm", publication.BUCKET_DUMP_S), ("bucket",), ("cancel",)]


def test_bucket_watchdog_is_off_without_diagnostics(monkeypatch):
    monkeypatch.setenv("OI_MILES_PUBLICATION_DIAGNOSTICS", "0")
    arm = Mock()
    monkeypatch.setattr(publication.faulthandler, "dump_traceback_later", arm)
    with publication.bucket_watchdog():
        pass
    arm.assert_not_called()


def test_slow_bucket_dispatch_is_reported(monkeypatch):
    updater = publication.FlattenedDistributedUpdater.__new__(publication.FlattenedDistributedUpdater)
    updater._is_src_rank = True
    updater._group_name = "test"
    updater._model_update_groups = object()
    updater.rollout_engines = [SimpleNamespace(_make_request=AsyncMock(return_value={"success": True}))]
    monkeypatch.setattr(publication.dist, "broadcast", Mock(return_value=SimpleNamespace(wait=lambda: None)))
    warning = Mock()
    monkeypatch.setattr(publication.logger, "warning", warning)
    tensors = [("w", torch.ones(4, dtype=torch.bfloat16))]
    updater.update_bucket_weights(tensors, weight_version=1)
    warning.assert_not_called()
    monkeypatch.setattr(publication, "SLOW_DISPATCH_S", 0.0)
    updater.update_bucket_weights(tensors, weight_version=2)
    assert "event-loop thread was blocked" in warning.call_args.args[0]

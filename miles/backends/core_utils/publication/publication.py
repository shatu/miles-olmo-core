"""Core publication using the flattened NCCL protocol qualified by olmo-miles."""

import asyncio
import contextlib
import faulthandler
import functools
import os
import socket
import threading
import time

import httpx
from torch import distributed as dist

from miles.backends.core_utils.publication import transport
from miles.backends.training_utils.weight_update.protocols.cuda_ipc import FlattenedTensorBucket
from miles.utils import async_utils, http_utils, logger_utils

logger = logger_utils.setup_logger(__name__)

UPDATE_DUMP_S = 60
# One bucket normally takes ~0.05 s. Dump every thread's stack while one takes longer, to show what blocks the loop
# thread for ~20 s on the first publication after a checkpoint save (cause still unknown).
BUCKET_DUMP_S = 5
# Warn when the bucket requests take this long to start: the event-loop thread was blocked.
SLOW_DISPATCH_S = 2.0
_update_watchdog = False


def trace(phase, **details):
    """Opt-in host progress markers; do not add CUDA synchronization."""
    if os.environ.get("OI_MILES_PUBLICATION_DIAGNOSTICS") == "1":
        logger.info(
            "Core publication progress: host=%s pid=%s phase=%s details=%s",
            socket.gethostname(),
            os.getpid(),
            phase,
            details,
        )


def diagnose_update(function):
    """Dump actor thread stacks while a publication remains in progress."""

    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        global _update_watchdog
        if os.environ.get("OI_MILES_PUBLICATION_DIAGNOSTICS") != "1":
            return function(*args, **kwargs)
        # Ray's driver deadline can otherwise kill an actor before the NCCL
        # watchdog reports the collective or host operation it is waiting on.
        faulthandler.dump_traceback_later(UPDATE_DUMP_S, repeat=True)
        _update_watchdog = True
        trace("update_start")
        try:
            return function(*args, **kwargs)
        finally:
            _update_watchdog = False
            faulthandler.cancel_dump_traceback_later()
            trace("update_exit")

    return wrapped


@contextlib.contextmanager
def bucket_watchdog():
    """With diagnostics on, dump every thread's stack each BUCKET_DUMP_S while one bucket is in flight.

    faulthandler's timer thread needs no GIL, so the dump also names a thread that holds it. Afterwards the update's
    own watchdog is restored, or the timer is cancelled outside an update.
    """
    if os.environ.get("OI_MILES_PUBLICATION_DIAGNOSTICS") != "1":
        yield
        return
    faulthandler.dump_traceback_later(BUCKET_DUMP_S, repeat=True)
    try:
        yield
    finally:
        if _update_watchdog:
            faulthandler.dump_traceback_later(UPDATE_DUMP_S, repeat=True)
        else:
            faulthandler.cancel_dump_traceback_later()


# Every engine's bucket request starts before the trainer enters the broadcast, which the engines must all join.
# The first publication after a checkpoint save has twice blocked the trainer's event-loop thread for ~20 s mid-way
# through starting a bucket's requests (01M8RNZ1Y9 steps 39, 59). The requests then go out late; they used to fail
# with httpx.ReadError from a pooled-connection race, which request_bucket's fresh-connection client avoids.
DISPATCH_TIMEOUT_S = 60.0
SEND_SETTLE_S = 0.003


class Dispatched:
    """Counts bucket requests that have been handed to the event loop; the trainer waits for all before broadcasting."""

    def __init__(self, expected):
        self.expected = expected
        self._count = 0
        self._lock = threading.Lock()
        self._all = threading.Event()
        if expected <= 0:
            self._all.set()

    def mark(self):
        with self._lock:
            self._count += 1
            if self._count >= self.expected:
                self._all.set()

    def wait(self, timeout):
        # Event.wait releases the GIL, so the loop thread keeps sending while the trainer waits.
        return self._all.wait(timeout)


# The first publication after a checkpoint save can find the engines unreachable for a while: bucket requests failed
# with httpx.ConnectTimeout on every engine at once while the trainer's loop thread sat idle (01M8X45S9K after the
# step-99 and step-139 saves, 01M8WNPFEY after the step-319 save), most likely while the save's writeback still
# saturates the trainer node's network. A request whose connection never opened never reached the engine, so it is
# safe to send again; the engines that did receive theirs wait in the broadcast meanwhile.
CONNECT_ATTEMPTS = 5
CONNECT_RETRY_S = 2.0


async def _send_bucket(engine, payload, client, identity):
    for attempt in range(1, CONNECT_ATTEMPTS + 1):
        try:
            return await engine._make_request("update_weights_from_distributed", payload, client=client)
        except (httpx.ConnectError, httpx.ConnectTimeout) as error:
            if attempt == CONNECT_ATTEMPTS:
                raise
            delay = CONNECT_RETRY_S * attempt
            logger.warning(
                "Weight-bucket request to engine %s (%s) could not connect (%s, attempt %d/%d); retrying in %.0f s",
                identity["engine_index"],
                identity["address"],
                type(error).__name__,
                attempt,
                CONNECT_ATTEMPTS,
                delay,
            )
            trace("engine_request_retry", **identity, error_type=type(error).__name__, attempt=attempt)
            await asyncio.sleep(delay)


async def request_bucket(engine, payload, engine_index, dispatched=None):
    if dispatched is not None:
        dispatched.mark()
    # A new connection per request: a pooled one can be closed under the request after a loop stall (http_utils).
    client = http_utils.FreshConnectionHttpClientProvider.client()
    identity = dict(engine_index=engine_index, address=getattr(engine, "server_url", "unknown"))
    if os.environ.get("OI_MILES_PUBLICATION_DIAGNOSTICS") != "1":
        return await _send_bucket(engine, payload, client, identity)
    trace("engine_request_start", **identity)
    started = time.monotonic()
    try:
        result = await _send_bucket(engine, payload, client, identity)
    except BaseException as error:
        trace("engine_request_error", **identity, error_type=type(error).__name__)
        raise
    trace("engine_request_complete", **identity, seconds=time.monotonic() - started)
    return result


class FlattenedDistributedUpdater(transport.DistributedUpdater):
    """One NCCL broadcast per bucket, preserving the HF name/shape order.

    ``last_bucket_timing`` splits each bucket into the broadcast wait, which
    covers the engine accepting the request and receiving the bytes, and the
    engine wait, which covers reconstruction and ``load_weights`` until the
    engine responds. The split attributes publication time between transport
    and engine-side loading without instrumenting the engine.
    """

    last_bucket_timing = None

    def update_bucket_weights(self, named_tensors, weight_version=None):
        self.last_bucket_timing = None
        if not self._is_src_rank or not named_tensors:
            return
        names = [name for name, _ in named_tensors]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate names in a weight bucket")
        if any(tensor.numel() == 0 for _, tensor in named_tensors):
            raise ValueError("Empty tensor in a weight bucket")
        if len({tensor.device for _, tensor in named_tensors}) != 1:
            raise ValueError("Weight bucket must reside on one device")
        trace("flatten_start", tensors=len(names), first=names[0], last=names[-1])
        bucket = FlattenedTensorBucket(named_tensors=named_tensors)
        flat = bucket.get_flattened_tensor()
        expected = sum(tensor.nbytes for _, tensor in named_tensors)
        if flat.element_size() != 1 or flat.numel() != expected or not flat.is_contiguous():
            raise ValueError("Pinned SGLang flattened byte layout changed")
        payload = dict(
            names=names,
            dtypes=[str(tensor.dtype).removeprefix("torch.") for _, tensor in named_tensors],
            shapes=[list(tensor.shape) for _, tensor in named_tensors],
            group_name=self._group_name,
            weight_version=str(weight_version),
            load_format="flattened_bucket",
            flush_cache=False,
        )
        # The pinned engine's public wrapper does not expose load_format.
        # This is the same HTTP request contract used by olmo-miles direct export.
        started = time.perf_counter()
        with bucket_watchdog():
            dispatched = Dispatched(len(self.rollout_engines))
            pending = [
                async_utils.submit(request_bucket(engine, payload, index, dispatched))
                for index, engine in enumerate(self.rollout_engines)
            ]
            if not dispatched.wait(DISPATCH_TIMEOUT_S):
                logger.warning(
                    "Only some weight-bucket requests started within %.0f s; broadcasting anyway", DISPATCH_TIMEOUT_S
                )
            dispatch_seconds = time.perf_counter() - started
            if dispatch_seconds >= SLOW_DISPATCH_S:
                logger.warning(
                    "Weight-bucket requests took %.1f s to start (%s tensors from %s): the event-loop thread was blocked",
                    dispatch_seconds,
                    len(names),
                    names[0],
                )
            time.sleep(SEND_SETTLE_S)  # lets the loop thread write the requests the coroutines just started
            trace("broadcast_start", bytes=expected, engines=len(pending))
            dist.broadcast(flat, 0, group=self._model_update_groups, async_op=True).wait()
            broadcast_done = time.perf_counter()
            trace("broadcast_complete", seconds=broadcast_done - started)
            results = async_utils.wait_futures(pending)
        finished = time.perf_counter()
        trace("engine_load_complete", seconds=finished - broadcast_done)
        self.last_bucket_timing = {
            "tensors": len(names),
            "bytes": expected,
            "broadcast_seconds": broadcast_done - started,
            "engine_seconds": finished - broadcast_done,
        }
        for result in results:
            success = result.get("success", True) if isinstance(result, dict) else getattr(result, "success", True)
            if not success:
                raise RuntimeError(f"SGLang rejected weight bucket: {result}")

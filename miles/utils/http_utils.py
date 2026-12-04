import asyncio
import ipaddress
import json
import multiprocessing
import os
import random
import socket
import subprocess
import time

import aiohttp
import httpx

from miles.utils import logger_utils
from miles.utils.http_post_errors import HTTPPostFailure
from miles.utils.http_post_observer import PostObserver
from miles.utils.logging_utils import configure_logger_raw
from miles.utils.rollout_replay import compact_token_logprobs as compact_token_logprobs_response
from miles.utils.rollout_replay import decode_response_routes

logger = logger_utils.setup_logger(__name__)

MILES_HOST_IP_ENV = "MILES_HOST_IP"
MILES_PREFER_IPV6_ENV = "MILES_PREFER_IPV6"

_CONNECT_ATTEMPT_TIMEOUT_SECONDS = 1.0
_CONNECT_RETRY_INTERVAL_SECONDS = 0.5


def find_available_port(base_port: int):
    port = base_port + random.randint(100, 1000)
    while True:
        if is_port_available(port):
            return port
        if port < 60000:
            port += 42
        else:
            port -= 43


def is_port_available(port):
    """Return whether a port is available."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("", port))
            s.listen(1)
            return True
        except OSError:
            return False
        except OverflowError:
            return False


def wait_for_server_ready(
    host: str,
    port: int,
    process: "multiprocessing.Process | subprocess.Popen | None" = None,
    timeout: float = 30,
) -> None:
    """Poll until a TCP port is accepting connections.

    Raises ``RuntimeError`` if the process dies or the timeout is exceeded.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        if process is not None and not _is_process_running(process):
            raise RuntimeError(f"Server process died before port {port} became ready")
        try:
            with socket.create_connection((host, port), timeout=1):
                return
        except OSError:
            time.sleep(0.5)
    raise RuntimeError(f"Server at {host}:{port} not ready after {timeout}s")


async def wait_tcp_ready_async(host: str, port: int, *, timeout: float = 30) -> None:
    """Poll until a TCP port accepts connections."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        try:
            _reader, writer = await asyncio.wait_for(
                asyncio.open_connection(host.strip("[]"), port), timeout=_CONNECT_ATTEMPT_TIMEOUT_SECONDS
            )
            writer.close()
            await writer.wait_closed()
            return
        except (OSError, asyncio.TimeoutError):
            await asyncio.sleep(_CONNECT_RETRY_INTERVAL_SECONDS)
    raise RuntimeError(f"Server at {host}:{port} not ready after {timeout}s")


def _is_process_running(process: "multiprocessing.Process | subprocess.Popen") -> bool:
    if isinstance(process, subprocess.Popen):
        return process.poll() is None
    return process.is_alive()


def resolve_ip(host: str) -> str:
    bare = host.strip("[]")
    try:
        ipaddress.ip_address(bare)
    except ValueError:
        pass
    else:
        return wrap_ipv6(bare)

    # "Prefer" is indeed strict to match old semantics
    prefer_ipv6 = os.getenv(MILES_PREFER_IPV6_ENV, "0").lower() in ("1", "true", "yes", "on")
    family = socket.AF_INET6 if prefer_ipv6 else socket.AF_INET
    # getaddrinfo allows specifying the family (AF_INET or AF_INET6)
    # Result format: [(family, type, proto, canonname, sockaddr), ...]
    infos = socket.getaddrinfo(bare, None, family=family, type=socket.SOCK_STREAM)
    for info in infos:
        ip = info[4][0]  # The first element of sockaddr is the IP
        # Must filter out loopback addresses to avoid "127.0.0.1" issues
        if not ipaddress.ip_address(ip).is_loopback:
            return wrap_ipv6(ip)

    raise RuntimeError(f"{host!r} resolves to no non-loopback {family.name} address, so nothing can bind on it")


def wrap_ipv6(host):
    """Wrap IPv6 address in [] if needed."""
    try:
        ipaddress.IPv6Address(host.strip("[]"))
        return f"[{host.strip('[]')}]"
    except ipaddress.AddressValueError:
        return host


def router_worker_base_urls(urls: list[str]) -> list[str]:
    """Strip the `@<rank>` suffix dp-aware routing adds; ranks of one engine dedupe to one address."""
    bases = []
    for url in urls:
        base, sep, rank = url.rpartition("@")
        if sep and rank.isdigit():
            url = base
        if url not in bases:
            bases.append(url)
    return bases


def run_router(args):
    # Spawned as a fresh interpreter, so it inherits no logging config.
    configure_logger_raw("router")
    try:
        from sglang_router.launch_router import launch_router

        router = launch_router(args)
        if router is None:
            return 1
        return 0
    except Exception as e:
        logger.info(e)
        return 1


def terminate_process(process: multiprocessing.Process, timeout: float = 1.0) -> None:
    """Terminate a process gracefully, with forced kill as fallback.

    Args:
        process: The process to terminate
        timeout: Seconds to wait for graceful termination before forcing kill
    """
    if not process.is_alive():
        return

    process.terminate()
    process.join(timeout=timeout)
    if process.is_alive():
        process.kill()
        process.join()


class GeneralHttpClientProvider:
    _CONNECT_TIMEOUT = 10.0
    _WRITE_TIMEOUT = 60.0
    _POOL_TIMEOUT = 60.0
    _TIMEOUT = httpx.Timeout(connect=_CONNECT_TIMEOUT, read=None, write=_WRITE_TIMEOUT, pool=_POOL_TIMEOUT)
    _LIMITS = httpx.Limits(max_connections=None, max_keepalive_connections=None)

    # TODO: entries are never evicted and the clients are never aclose()d, so a caller that keeps
    # creating event loops (repeated asyncio.run) leaks one client and its keep-alive sockets per
    # loop. Today's call sites use a bounded number of loops; add eviction before that stops holding.
    _clients: dict[asyncio.AbstractEventLoop, httpx.AsyncClient] = {}

    @classmethod
    def client(cls) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        client = cls._clients.get(loop)
        if client is None:
            client = httpx.AsyncClient(timeout=cls._TIMEOUT, limits=cls._LIMITS)
            cls._clients[loop] = client
        return client


class FreshConnectionHttpClientProvider(GeneralHttpClientProvider):
    """A client that opens a new connection for every request and keeps none idle.

    httpcore 1.0.9 hands a request an idle pooled connection, then yields before marking it active. If the event loop
    is blocked for longer than the keep-alive expiry (httpx's 5 s) inside that window, the next request's pool
    maintenance sees the connection as expired and closes it, and a request that has meanwhile started on it fails
    with httpx.ReadError although the server closed nothing. With no idle connections there is nothing to expire.
    The trainer's weight-bucket requests use it: 20 s loop stalls after checkpoint saves turned into ReadErrors that
    ended A4B runs (01M8RNZ1Y9 after the step-39 and step-59 saves, 01M86732NA after 119 and 139).

    Opening a connection can itself take longer than the shared client's 10 s right after a checkpoint save, so this
    client allows 60 s; publication.request_bucket also retries a request whose connection never opened.
    """

    _CONNECT_TIMEOUT = 60.0
    _TIMEOUT = httpx.Timeout(
        connect=_CONNECT_TIMEOUT,
        read=None,
        write=GeneralHttpClientProvider._WRITE_TIMEOUT,
        pool=GeneralHttpClientProvider._POOL_TIMEOUT,
    )
    _LIMITS = httpx.Limits(max_connections=None, max_keepalive_connections=0)
    _clients: dict[asyncio.AbstractEventLoop, httpx.AsyncClient] = {}


# TODO: the client below is not general — it carries a rollout-specific connection limit and an
# optional ray-distributed POST path. Rename it (or fold it into GeneralHttpClientProvider with the
# limit as an argument) once the rollout request path is reworked.
_http_client: httpx.AsyncClient | None = None
_client_concurrency: int = 0

# Optional Ray-based distributed POST dispatch
_distributed_post_enabled: bool = False
_post_actors: list[object] = []
_post_actor_idx: int = 0


def _next_actor():
    global _post_actor_idx
    if not _post_actors:
        return None
    actor = _post_actors[_post_actor_idx % len(_post_actors)]
    _post_actor_idx = (_post_actor_idx + 1) % len(_post_actors)
    return actor


async def _post(
    client, url, payload, max_retries=60, action="post", headers=None, *, return_bytes=False, observation=None
):
    retry_count = 0
    while retry_count < max_retries:
        try:
            if action in ("delete", "get"):
                assert not payload
                response = await getattr(client, action)(url, headers=headers)
            else:
                response = await getattr(client, action)(url, json=payload or {}, headers=headers)
            response.raise_for_status()
            if observation is not None:
                observation.update(response_bytes=len(response.content), response_body_ready_unix=time.time())
            if return_bytes:
                return response.content
            decode_start, decode_cpu_start = time.monotonic(), time.thread_time()
            try:
                output = response.json()
            except json.JSONDecodeError:
                output = response.text
            finally:
                if observation is not None:
                    observation.update(
                        json_decode_seconds=time.monotonic() - decode_start,
                        json_decode_thread_cpu_seconds=time.thread_time() - decode_cpu_start,
                    )
        except Exception as e:
            retry_count += 1

            if isinstance(e, httpx.HTTPStatusError):
                response_text = e.response.text
            else:
                response_text = None

            logger.info(
                f"Error: {e}, retrying... (attempt {retry_count}/{max_retries}, url={url}, response={response_text})"
            )
            if retry_count >= max_retries:
                logger.info(f"Max retries ({max_retries}) reached, failing... (url={url})")
                raise e
            await asyncio.sleep(1)
            continue
        break

    return output


async def wait_http_ok(url: str, *, json_payload=None, timeout: float = 180.0, request_timeout: float = 60.0) -> None:
    """Poll ``url`` until it answers HTTP 200 (POST when ``json_payload`` is given,
    else GET); raise ``TimeoutError`` past the deadline."""
    deadline = time.time() + timeout
    last_error = "no attempt made"
    async with httpx.AsyncClient() as client:
        while True:
            try:
                if json_payload is not None:
                    response = await client.post(url, json=json_payload, timeout=request_timeout)
                else:
                    response = await client.get(url, timeout=request_timeout)
                if response.status_code == 200:
                    return
                last_error = f"HTTP {response.status_code}"
            except httpx.HTTPError as e:
                last_error = repr(e)
            if time.time() > deadline:
                raise TimeoutError(f"{url} not ready after {timeout}s: {last_error}")
            await asyncio.sleep(5)


async def post_bytes_no_retry(url: str, payload: dict, *, timeout: float, client=None) -> bytes:
    """Perform one raw-bytes POST with a total timeout.

    With ``client`` (a loop-owned ``aiohttp.ClientSession`` from the collection transport),
    the POST uses that bounded pool; aiohttp failures surface as ``httpx.TransportError``
    so callers keep one error contract.
    """
    if client is not None:
        return await asyncio.wait_for(_post_bytes_aiohttp(client, url, payload), timeout=timeout)
    assert _http_client is not None, "init_http_client() must run before post_bytes_no_retry()"

    async def _do() -> bytes:
        response = await _http_client.post(url, json=payload)
        if not (200 <= response.status_code < 300):
            raise RuntimeError(f"POST {url} failed with {response.status_code}: {response.text}")
        return response.content

    return await asyncio.wait_for(_do(), timeout=timeout)


async def _post_bytes_aiohttp(client, url: str, payload: dict) -> bytes:
    started = time.monotonic()
    try:
        async with client.post(url, json=payload, allow_redirects=False) as response:
            body = await response.read()
            if not (200 <= response.status < 300):
                raise RuntimeError(f"POST {url} failed with {response.status}: {body.decode(errors='replace')}")
            logger.info(
                "sample_reply url=%s total_s=%.6f bytes=%d server_timing=%s",
                url,
                time.monotonic() - started,
                len(body),
                response.headers.get("Server-Timing", ""),
            )
            return body
    except aiohttp.ClientConnectorError as exc:
        raise httpx.ConnectError(str(exc)) from exc
    except aiohttp.ClientError as exc:
        raise httpx.ReadError(str(exc)) from exc


def init_http_client(args):
    """Initialize HTTP client and optionally enable distributed POST via Ray."""
    global _http_client, _client_concurrency, _distributed_post_enabled
    rollout_num_gpus = args.rollout_num_gpus or 0
    if rollout_num_gpus == 0 and not args.eval_uses_snapshots:
        return

    _client_concurrency = args.sglang_server_concurrency * rollout_num_gpus // args.rollout_num_gpus_per_engine
    if args.eval_num_gpus > 0:
        _client_concurrency += args.sglang_server_concurrency * args.eval_num_gpus // args.eval_num_gpus_per_engine
    _client_concurrency = max(_client_concurrency, args.sglang_server_concurrency)
    if _http_client is None:
        _http_client = httpx.AsyncClient(
            limits=_rollout_client_limits(_client_concurrency),
            timeout=httpx.Timeout(None),
        )

    # Optionally initialize distributed POST via Ray without changing interfaces
    if args.use_distributed_post:
        _init_ray_distributed_post(args)
        _distributed_post_enabled = True


def _rollout_client_limits(concurrency):
    # Large generation responses can stall the consumer after HTTPX chooses an
    # idle socket but before it writes. The server can close that socket in the
    # meantime, losing a whole prompt group to ReadError. New connections avoid
    # this idle-reuse race without retrying potentially delivered generations.
    # General/control clients owned by other providers retain their own pools.
    return httpx.Limits(max_connections=max(1, concurrency), max_keepalive_connections=0)


def _init_ray_distributed_post(args):
    """Initialize one or more Ray async actors per node for HTTP POST.

    Uses NodeAffinitySchedulingStrategy to place actors on distinct nodes.
    Controlled by --http-post-actors-per-node and --http-post-num-cpus.
    """
    global _post_actors
    if _post_actors:
        return  # Already initialized

    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    # Discover alive nodes
    nodes = [n for n in ray.nodes() if n.get("Alive")]
    if not nodes:
        raise RuntimeError("No alive Ray nodes to place HTTP POST actors.")

    # Define the async actor
    @ray.remote
    class _HttpPosterActor:
        def __init__(self, *, concurrency: int, observation_dir=None):
            self._observer = PostObserver(observation_dir)
            # Lazy creation to this actor's event loop
            self._client = httpx.AsyncClient(
                limits=_rollout_client_limits(concurrency),
                timeout=httpx.Timeout(None),
            )

        async def do_post(
            self,
            url,
            payload,
            max_retries=60,
            action="post",
            headers=None,
            *,
            return_bytes=False,
            decode_routed_experts=False,
            compact_token_logprobs=False,
        ):
            observation = self._observer.start(payload)
            result = None
            try:
                response = await _post(
                    self._client,
                    url,
                    payload,
                    max_retries,
                    action=action,
                    headers=headers,
                    return_bytes=return_bytes,
                    observation=observation,
                )
                # Decode after the HTTP retry loop: malformed replay is not a
                # transport failure and must never replay a delivered request.
                processed = response
                if not return_bytes:
                    if decode_routed_experts:
                        processed = decode_response_routes(processed, observation=observation)
                    if compact_token_logprobs:
                        processed = compact_token_logprobs_response(processed, observation=observation)
                result = processed
                return result
            except httpx.HTTPError as error:
                return HTTPPostFailure.capture(error, method=action, url=url)
            finally:
                self._observer.finish(observation, result)

    # Create actors per node
    created = []
    workers_per_node = getattr(args, "http_post_actors_per_node", None)
    workers_per_node = args.num_gpus_per_node if workers_per_node is None else workers_per_node
    worker_cpus = getattr(args, "http_post_num_cpus", 0.001)
    if workers_per_node < 1 or worker_cpus <= 0:
        raise ValueError("HTTP worker count and CPU reservation must be positive")
    total_workers = len(nodes) * workers_per_node
    per_actor_conc = max(1, (_client_concurrency + total_workers - 1) // total_workers)
    observed = getattr(getattr(args, "olmo_core", None), "pipeline_observation_interval", 0) > 0
    observation_dir = getattr(args, "save", None) if observed else None
    logger.info(
        "Distributed HTTP: nodes=%d workers_per_node=%d total_workers=%d cpus_per_worker=%g concurrency_per_worker=%d",
        len(nodes),
        workers_per_node,
        total_workers,
        worker_cpus,
        per_actor_conc,
    )

    for node in nodes:
        node_id = node["NodeID"]
        scheduling = NodeAffinitySchedulingStrategy(node_id=node_id, soft=False)
        for _ in range(workers_per_node):
            actor = _HttpPosterActor.options(
                name=None,
                lifetime="detached",
                scheduling_strategy=scheduling,
                max_concurrency=per_actor_conc,
                num_cpus=worker_cpus,
            ).remote(concurrency=per_actor_conc, observation_dir=observation_dir)
            created.append(actor)

    _post_actors = created


def _rollout_client() -> httpx.AsyncClient:
    # a process where init_http_client never ran, such as a subproc agent call, gets a default client
    return _http_client if _http_client is not None else GeneralHttpClientProvider.client()


# TODO may generalize the name since it now contains http DELETE/GET etc (with retries and remote-execution)
async def post(
    url,
    payload,
    max_retries=60,
    action="post",
    headers=None,
    *,
    return_bytes=False,
    decode_routed_experts=False,
    compact_token_logprobs=False,
):
    """POST ``payload`` and return the parsed response.

    ``decode_routed_experts`` turns the base64 routing blob into an int32 array
    and ``compact_token_logprobs`` turns per-token logprob records into flat
    arrays. Both run where the JSON was parsed, so a distributed HTTP worker
    ships buffers to the producer instead of nested Python objects.
    """
    # If distributed mode is enabled and actors exist, dispatch via Ray.
    if _distributed_post_enabled and _post_actors:
        # A remote failure can follow successful request delivery. Propagate it;
        # the rollout's bounded whole-group recovery owns retries, not this layer.
        actor = _next_actor()
        if actor is not None:
            ref = actor.do_post.remote(
                url,
                payload,
                max_retries,
                action=action,
                headers=headers,
                return_bytes=return_bytes,
                decode_routed_experts=decode_routed_experts,
                compact_token_logprobs=compact_token_logprobs,
            )
            try:
                result = await ref
            except asyncio.CancelledError:
                # A local timeout alone does not cancel a queued/running Ray call.
                import ray

                try:
                    ray.cancel(ref)
                except Exception as error:
                    logger.warning("Could not cancel abandoned distributed HTTP call: %s", error)
                raise
            if isinstance(result, HTTPPostFailure):
                raise result.exception()
            return result

    response = await _post(
        _rollout_client(),
        url,
        payload,
        max_retries,
        action=action,
        headers=headers,
        return_bytes=return_bytes,
    )
    if return_bytes:
        return response
    if decode_routed_experts:
        response = decode_response_routes(response)
    if compact_token_logprobs:
        response = compact_token_logprobs_response(response)
    return response


# TODO unify w/ `post` to add retries and remote-execution
async def get(url):
    response = await _rollout_client().get(url)
    response.raise_for_status()
    output = response.json()
    return output

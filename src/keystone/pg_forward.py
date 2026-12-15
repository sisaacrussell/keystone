"""Forward Protect's PostgreSQL connections to an external server over plain TCP."""

from __future__ import annotations

import asyncio
import errno
import logging
import os
import re
import signal
import socket
import sys
import time
from collections.abc import AsyncIterator, Mapping
from contextlib import ExitStack, asynccontextmanager, suppress
from dataclasses import dataclass
from ipaddress import IPv4Network, IPv6Network, ip_address, ip_network

from .auth import normalize_ip
from .peer_networks import parse_peer_network, resolve_trusted_peers

LOG = logging.getLogger(__name__)
_CONNECT_TIMEOUT = 5.0
_HALF_CLOSE_TIMEOUT = 5.0
_MAX_CONNECTIONS = 64
_IPV6_UNAVAILABLE = {errno.EAFNOSUPPORT, errno.EPROTONOSUPPORT, errno.EADDRNOTAVAIL}
_HOST_LABEL = re.compile(r"[a-zA-Z0-9_](?:[a-zA-Z0-9_-]{0,61}[a-zA-Z0-9_])?")


@dataclass(frozen=True)
class ForwardConfig:
    host: str
    port: int
    listen_port: int
    allowed_networks: tuple[IPv4Network | IPv6Network, ...]

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str],
        *,
        config_path: str | os.PathLike[str] | None = None,
    ) -> ForwardConfig:
        host = env.get("KEYSTONE_POSTGRES_HOST", "").strip()
        if not host:
            raise ValueError("KEYSTONE_POSTGRES_HOST: required")
        if host.startswith("[") and host.endswith("]") and ":" in host:
            host = host[1:-1]  # Accept URI-style IPv6 literals.
        if normalize_ip(host) is None or any(char in host for char in "[]%"):
            name = host.removesuffix(".")
            if (
                len(name) > 253
                or not all(_HOST_LABEL.fullmatch(label) for label in name.split("."))
                or ("." in name and re.fullmatch(r"[0-9.]+", name))
            ):
                raise ValueError("KEYSTONE_POSTGRES_HOST: expected a hostname or IP address")

        port = _parse_port(env, "KEYSTONE_POSTGRES_PORT", minimum=1)
        listen_port = _parse_port(env, "KEYSTONE_POSTGRES_LISTEN_PORT", minimum=0)
        var = "KEYSTONE_CONTROLLER_HOST"
        controller = env.get(var, "").strip()
        if not controller:
            raise ValueError(f"{var}: required")
        try:
            network = parse_peer_network(controller)
        except ValueError as exc:
            raise ValueError(f"{var}: {exc}") from exc

        trusted = resolve_trusted_peers(env, config_path)
        return cls(host, port, listen_port, (network, *(ip_network(peer) for peer in trusted)))

    @property
    def upstream(self) -> str:
        """The upstream as ``host:port``, bracketing IPv6 literals."""
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"{host}:{self.port}"

    def allows(self, peer: str | None) -> bool:
        normalized = normalize_ip(peer)
        if normalized is None:
            return False
        address = ip_address(normalized)
        return any(address in network for network in self.allowed_networks)


def _parse_port(env: Mapping[str, str], var: str, *, minimum: int) -> int:
    value = env.get(var, "5432").strip()
    if re.fullmatch(r"[0-9]{1,5}", value) and minimum <= (port := int(value)) <= 65535:
        return port
    raise ValueError(f"{var}: expected a port from {minimum} to 65535")


async def _copy(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    while chunk := await reader.read(65536):
        writer.write(chunk)
        await writer.drain()
    writer.write_eof()


async def _forward(
    config: ForwardConfig, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
) -> None:
    writers = [writer]
    try:
        try:
            async with asyncio.timeout(_CONNECT_TIMEOUT):
                upstream_reader, upstream_writer = await asyncio.open_connection(
                    config.host, config.port, happy_eyeballs_delay=0.25
                )
        except OSError as exc:
            LOG.warning("Could not connect to PostgreSQL upstream: %s", str(exc) or "timed out")
            return

        writers.append(upstream_writer)
        for stream in writers:
            stream.get_extra_info("socket").setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)

        pumps = [
            asyncio.create_task(_copy(reader, upstream_writer)),
            asyncio.create_task(_copy(upstream_reader, writer)),
        ]
        try:
            done, pending = await asyncio.wait(pumps, return_when=asyncio.FIRST_COMPLETED)
            for pump in done:
                pump.result()
            # A TCP FIN leaves the reverse direction open for any final response.
            async with asyncio.timeout(_HALF_CLOSE_TIMEOUT):
                await asyncio.gather(*pending)
        finally:
            for pump in pumps:
                pump.cancel()
            await asyncio.gather(*pumps, return_exceptions=True)
    except OSError as exc:
        LOG.debug("PostgreSQL relay closed: %s", exc)
    finally:
        for stream in writers:
            stream.close()
        try:
            with suppress(TimeoutError):
                async with asyncio.timeout(1):
                    await asyncio.gather(
                        *(stream.wait_closed() for stream in writers), return_exceptions=True
                    )
        finally:
            for stream in writers:
                stream.transport.abort()


@asynccontextmanager
async def listen(config: ForwardConfig) -> AsyncIterator[int]:
    active: dict[asyncio.Task[None], asyncio.StreamWriter] = {}
    closing = False
    last_rejection = float("-inf")

    def accept(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal last_rejection
        peername = writer.get_extra_info("peername")
        peer = peername[0] if peername else None
        if closing:
            writer.close()
        elif not config.allows(peer):
            writer.close()
            now = time.monotonic()
            if now - last_rejection >= 10:
                last_rejection = now
                LOG.warning("Rejected PostgreSQL connection from %s", peer or "unknown")
        elif len(active) >= _MAX_CONNECTIONS:
            writer.close()
        else:
            task = asyncio.create_task(_forward(config, reader, writer))
            active[task] = writer
            task.add_done_callback(active.pop)

    with ExitStack() as sockets:
        ipv4 = sockets.enter_context(socket.create_server(("0.0.0.0", config.listen_port)))
        port = ipv4.getsockname()[1]
        listeners = [ipv4]
        try:
            ipv6 = socket.create_server(("::", port), family=socket.AF_INET6)
        except OSError as exc:
            if exc.errno not in _IPV6_UNAVAILABLE:
                raise
        else:
            listeners.append(sockets.enter_context(ipv6))

        servers = []
        try:
            for sock in listeners:
                servers.append(await asyncio.start_server(accept, sock=sock))
            LOG.info(
                "Listening on TCP %d, forwarding to %s, allowing %s",
                port, config.upstream, ", ".join(map(str, config.allowed_networks)),
            )
            yield port
        finally:
            closing = True
            for server in servers:
                server.close()
            for task, writer in active.items():
                writer.transport.abort()
                task.cancel()
            await asyncio.gather(*active, return_exceptions=True)
            await asyncio.gather(*(server.wait_closed() for server in servers))


async def _run(config: ForwardConfig) -> None:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)
    async with listen(config):
        await stop.wait()
    # All relay sockets are closed. A cancelled getaddrinfo can still block in
    # libc, so exit without waiting for asyncio's resolver threads to finish.
    os._exit(0)


if __name__ == "__main__":
    try:
        config = ForwardConfig.from_env(os.environ, config_path=os.environ.get("KEYSTONE_CONFIG") or None)
    except ValueError as exc:
        sys.exit(f"ERROR: {exc}")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        asyncio.run(_run(config))
    except OSError as exc:
        sys.exit(f"ERROR: Could not start PostgreSQL forwarder: {exc}")

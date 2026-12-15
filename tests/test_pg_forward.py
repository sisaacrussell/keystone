from __future__ import annotations

import asyncio
import errno
import re
import signal
import socket
import subprocess
import sys
from contextlib import asynccontextmanager, suppress
from unittest.mock import AsyncMock

import pytest

from keystone import pg_forward
from keystone.pg_forward import ForwardConfig, listen

HOST = "KEYSTONE_POSTGRES_HOST"
PORT = "KEYSTONE_POSTGRES_PORT"
LISTEN_PORT = "KEYSTONE_POSTGRES_LISTEN_PORT"
CONTROLLER = "KEYSTONE_CONTROLLER_HOST"
TRUSTED = "KEYSTONE_CONTROLLER_TRUSTED_PEERS"
ENV = {HOST: "127.0.0.1", CONTROLLER: "127.0.0.1", LISTEN_PORT: "0"}
PAYLOAD = bytes(range(256)) * 300


@pytest.mark.parametrize(
    ("var", "value"),
    [
        (HOST, None),
        (HOST, ""),
        (HOST, "postgresql://db.example.invalid"),
        (HOST, "db.example.invalid:5432"),
        (HOST, "192.0.2.256"),
        (HOST, "2001:db8:::1"),
        (PORT, ""),
        (PORT, "0"),
        (PORT, "65536"),
        (PORT, "invalid"),
        (LISTEN_PORT, "-1"),
        (CONTROLLER, None),
        (CONTROLLER, "protect.example.invalid"),
        (CONTROLLER, "0.0.0.0/0"),
        (CONTROLLER, "::/0"),
        (TRUSTED, "192.0.2.10, ::/0"),
        (TRUSTED, "192.0.2.10, invalid"),
    ],
)
def test_invalid_config(var, value):
    env = ENV.copy()
    if value is None:
        env.pop(var)
    else:
        env[var] = value
    with pytest.raises(ValueError, match=rf"^{var}: "):
        ForwardConfig.from_env(env)


def test_invalid_config_cli():
    result = subprocess.run(
        [sys.executable, "-I", "-m", "keystone.pg_forward"],
        env={CONTROLLER: "192.0.2.10"},
        capture_output=True, text=True, timeout=5, check=False,
    )
    assert result.returncode == 1
    assert result.stderr == f"ERROR: {HOST}: required\n"


@pytest.mark.parametrize("host", ["postgres_db", "db.example.invalid.", "192.0.2.10", "2001:db8::1"])
def test_config_validates_hosts_without_resolving_them(host, monkeypatch):
    def unexpected_lookup(*args, **kwargs):
        pytest.fail("upstream lookup during config validation")

    monkeypatch.setattr(socket, "getaddrinfo", unexpected_lookup)
    config = ForwardConfig.from_env({HOST: host, CONTROLLER: "192.0.2.10"})
    assert config.host == host
    assert config.port == config.listen_port == 5432



def test_config_accepts_bracketed_ipv6_and_formats_upstream():
    config = ForwardConfig.from_env({HOST: "[2001:db8::1]", PORT: "15432", CONTROLLER: "192.0.2.10"})
    assert config.host == "2001:db8::1"
    assert config.upstream == "[2001:db8::1]:15432"
    assert ForwardConfig.from_env({HOST: "db.example.invalid", CONTROLLER: "192.0.2.10"}).upstream == (
        "db.example.invalid:5432"
    )

def test_allowlist():
    config = ForwardConfig.from_env({
        **ENV, CONTROLLER: "192.0.2.9/28", TRUSTED: " 192.0.2.25, [2001:db8::1]/64, , "
    })
    assert list(map(str, config.allowed_networks)) == ["192.0.2.0/28", "192.0.2.25/32", "2001:db8::/64"]
    for peer in ("192.0.2.15", "::ffff:192.0.2.15", "192.0.2.25", "2001:db8::2"):
        assert config.allows(peer)
    for peer in ("192.0.2.16", "::ffff:192.0.2.16", "2001:db8:1::1", "invalid", None):
        assert not config.allows(peer)


def test_allowlist_reads_trusted_peers_from_config_yaml(tmp_path):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("controller:\n  trusted_peers:\n    - 198.51.100.1\n    - 2001:db8::/64\n")
    # Without explicit config_path, KEYSTONE_CONFIG in env is not silently parsed.
    env_only = ForwardConfig.from_env({**ENV, CONTROLLER: "192.0.2.10", "KEYSTONE_CONFIG": str(cfg_path)})
    assert list(map(str, env_only.allowed_networks)) == ["192.0.2.10/32"]

    config = ForwardConfig.from_env(
        {**ENV, CONTROLLER: "192.0.2.10"},
        config_path=cfg_path,
    )
    assert list(map(str, config.allowed_networks)) == [
        "192.0.2.10/32",
        "198.51.100.1/32",
        "2001:db8::/64",
    ]
    override = ForwardConfig.from_env(
        {**ENV, CONTROLLER: "192.0.2.10", TRUSTED: "198.51.100.9"},
        config_path=cfg_path,
    )
    assert list(map(str, override.allowed_networks)) == ["192.0.2.10/32", "198.51.100.9/32"]


@asynccontextmanager
async def connect(port, host="127.0.0.1"):
    async with asyncio.timeout(3):
        reader, writer = await asyncio.open_connection(host, port)
        try:
            yield reader, writer
        finally:
            writer.close()
            with suppress(OSError):
                await writer.wait_closed()


@pytest.mark.parametrize("client_half_closes", [True, False])
@pytest.mark.parametrize("host", ["127.0.0.1", "::1"])
async def test_relay_preserves_bytes_and_propagates_eof(client_half_closes, host):
    if host == "::1":
        try:
            with socket.socket(socket.AF_INET6) as probe:
                probe.bind((host, 0))
        except OSError as exc:
            if exc.errno not in (errno.EAFNOSUPPORT, errno.EPROTONOSUPPORT, errno.EADDRNOTAVAIL):
                raise
            pytest.skip("IPv6 loopback unavailable")

    async def echo(reader, writer):
        try:
            # Wait for the client's FIN before replying in the half-close case.
            received = await reader.read() if client_half_closes else await reader.readexactly(len(PAYLOAD))
            writer.write(received)
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    async with await asyncio.start_server(echo, "127.0.0.1", 0) as upstream:
        upstream_port = upstream.sockets[0].getsockname()[1]
        config = ForwardConfig.from_env({**ENV, PORT: str(upstream_port), CONTROLLER: host})
        async with listen(config) as port, connect(port, host) as (reader, writer):
            writer.write(PAYLOAD)
            await writer.drain()
            if client_half_closes:
                writer.write_eof()
            assert await reader.readexactly(len(PAYLOAD)) == PAYLOAD
            assert await reader.read() == b""


async def test_rejected_peer_is_logged_and_never_reaches_upstream(monkeypatch, caplog):
    forward = AsyncMock()
    monkeypatch.setattr(pg_forward, "_forward", forward)
    config = ForwardConfig.from_env({**ENV, CONTROLLER: "192.0.2.10"})
    async with listen(config) as port:
        for _ in range(2):
            async with connect(port) as (reader, _):
                assert await reader.read() == b""

    forward.assert_not_called()
    assert caplog.messages == ["Rejected PostgreSQL connection from 127.0.0.1"]


async def test_unreachable_upstream_then_recovers(monkeypatch):
    # Reserve a port without opening it for connections until after the first attempt.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        config = ForwardConfig.from_env({**ENV, PORT: str(sock.getsockname()[1])})

        async def respond(reader, writer):
            writer.write(b"ready")
            writer.close()
            await writer.wait_closed()

        async with listen(config) as port:
            with monkeypatch.context() as patch:
                # Some kernels let a connection to a bound socket time out instead of refusing it.
                patch.setattr(pg_forward, "_CONNECT_TIMEOUT", 0.25)
                async with connect(port) as (reader, _):
                    assert await reader.read() == b""
            async with await asyncio.start_server(respond, sock=sock):
                async with connect(port) as (reader, _):
                    assert await reader.read() == b"ready"


async def test_upstream_hostname_is_resolved_for_each_connection(monkeypatch):
    def respond(payload):
        def handler(reader, writer):
            writer.write(payload)
            writer.close()
        return handler

    async with (
        await asyncio.start_server(respond(b"first"), "127.0.0.1", 0) as first,
        await asyncio.start_server(respond(b"second"), "127.0.0.1", 0) as second,
    ):
        addresses = iter([first.sockets[0].getsockname(), second.sockets[0].getsockname()])

        async def resolve(host, port, **kwargs):
            assert (host, port) == ("db.example.invalid", 5432)
            return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", next(addresses))]

        monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", resolve)
        config = ForwardConfig.from_env({**ENV, HOST: "db.example.invalid"})
        async with listen(config) as port:
            for expected in (b"first", b"second"):
                async with connect(port) as (reader, _):
                    assert await reader.read() == expected


async def test_ipv4_still_listens_without_ipv6(monkeypatch):
    create_server = socket.create_server

    def ipv4_only(address, *, family=socket.AF_INET):
        if family == socket.AF_INET6:
            raise OSError(errno.EAFNOSUPPORT, "IPv6 disabled")
        return create_server(address, family=family)

    monkeypatch.setattr(socket, "create_server", ipv4_only)
    config = ForwardConfig.from_env({**ENV, CONTROLLER: "192.0.2.10"})
    async with listen(config) as port, connect(port) as (reader, _):
        assert await reader.read() == b""


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
async def test_cli_signals_close_both_ends(sig):
    async def echo(reader, writer):
        try:
            writer.write(await reader.readexactly(1))
            await writer.drain()
            assert await reader.read() == b""
        finally:
            writer.close()
            await writer.wait_closed()
            upstream_closed.set()

    upstream_closed = asyncio.Event()
    async with await asyncio.start_server(echo, "127.0.0.1", 0) as upstream:
        upstream_port = upstream.sockets[0].getsockname()[1]
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-I", "-m", "keystone.pg_forward",
            env={**ENV, PORT: str(upstream_port)}, stderr=asyncio.subprocess.PIPE,
        )
        try:
            async with asyncio.timeout(5):
                startup = (await process.stderr.readline()).decode()
                match = re.fullmatch(
                    rf"INFO: Listening on TCP (\d+), forwarding to 127\.0\.0\.1:{upstream_port}, "
                    r"allowing 127\.0\.0\.1/32\n",
                    startup,
                )
                assert match, startup
                async with connect(int(match[1])) as (reader, writer):
                    writer.write(b"x")
                    await writer.drain()
                    assert await reader.readexactly(1) == b"x"
                    process.send_signal(sig)
                    assert await reader.read() == b""
                    await upstream_closed.wait()
                    assert await process.wait() == 0
                assert await process.stderr.read() == b""
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()

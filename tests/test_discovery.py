"""Tests for UDP discovery announcements."""

from __future__ import annotations

import asyncio
import logging
import socket

import pytest

from keystone.discovery import DiscoveryService, DiscoveryTarget, send_discovery_announce


@pytest.fixture
def announce_target():
    mac = "020000000001"
    return DiscoveryTarget(
        mac=mac,
        advertise_ip="192.0.2.10",
        hostname="keystone",
        info_provider=lambda: {"mac": mac},
        adopted_provider=lambda: False,
    )


@pytest.fixture
def announce_receiver():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
        receiver.bind(("127.0.0.1", 0))
        receiver.settimeout(2)
        yield receiver


async def test_announce_shares_discovery_service_source_port(announce_target, announce_receiver):
    service = DiscoveryService(port=0, targets=[announce_target])
    await service.start()
    try:
        assert service._transport is not None
        source_port = service._transport.get_extra_info("sockname")[1]
        host, port = announce_receiver.getsockname()
        assert send_discovery_announce(announce_target, host, port, source_port=source_port) == (host, port)
        packet, addr = announce_receiver.recvfrom(4096)
        assert packet.startswith(b"\x01\x00")
        assert addr == (host, source_port)
    finally:
        await service.stop()


def test_announce_uses_ephemeral_source_port_when_bind_fails(announce_target, announce_receiver, caplog):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as holder:
        holder.bind(("0.0.0.0", 0))
        source_port = holder.getsockname()[1]
        host, port = announce_receiver.getsockname()
        assert send_discovery_announce(announce_target, host, port, source_port=source_port) == (host, port)
        packet, addr = announce_receiver.recvfrom(4096)
        assert packet.startswith(b"\x01\x00")
        assert addr[1] != source_port
        assert any(
            name == "keystone.discovery" and level == logging.WARNING
            and str(source_port) in message and "ephemeral" in message
            for name, level, message in caplog.record_tuples
        )


class _FakeTransport:
    def __init__(self) -> None:
        self.sent: list[tuple[bytes, tuple[str, int]]] = []
        self.packet = asyncio.Event()

    def sendto(self, data: bytes, addr: tuple[str, int]) -> None:
        self.sent.append((data, addr))
        self.packet.set()

    def close(self) -> None:
        pass


async def test_unicast_announce_loop_restarts_after_all_adopted():
    adopted = True
    target = DiscoveryTarget(
        mac="AA:BB:CC:DD:EE:FF",
        advertise_ip="192.0.2.10",
        hostname="keystone",
        info_provider=lambda: {"mac": "AA:BB:CC:DD:EE:FF"},
        adopted_provider=lambda: adopted,
    )
    svc = DiscoveryService(
        port=0,
        targets=[target],
        unicast_controller_host="192.0.2.1",
        unicast_controller_port=10001,
        unicast_interval_s=0.01,
    )
    transport = _FakeTransport()
    svc._transport = transport  # type: ignore[assignment]
    svc._unicast_task = asyncio.create_task(svc._unicast_announce_loop())
    try:
        await asyncio.wait_for(svc._unicast_task, timeout=1)
        assert svc._unicast_task.done()
        assert transport.sent == []

        adopted = False
        svc.ensure_unicast_announce_loop()
        task = svc._unicast_task
        assert task is not None and not task.done()
        await asyncio.wait_for(transport.packet.wait(), timeout=1)
        assert transport.sent
    finally:
        await svc.stop()

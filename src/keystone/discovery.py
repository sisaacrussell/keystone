"""Read-only Ubiquiti v1 UDP discovery responder (port 10001 / multicast 233.89.188.1)."""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import logging
import socket
import struct
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

LOG = logging.getLogger(__name__)

DISCOVERY_PORT = 10001
DISCOVERY_MCAST_GROUP = "233.89.188.1"
_UNICAST_ANNOUNCE_INTERVAL_S = 30.0
_HEADER = struct.Struct(">BBH")
_TLV = struct.Struct(">BH")


def _mac_bytes(mac: str) -> bytes:
    cleaned = mac.replace(":", "").replace("-", "").strip()
    if len(cleaned) != 12:
        raise ValueError(f"Invalid MAC: {mac!r}")
    return bytes.fromhex(cleaned)


def parse_discovery_query(wire: bytes, mac: str) -> int | None:
    """Return command (0 or 4) for valid v1 discovery queries, else None."""
    if len(wire) < 4 or len(wire) > 64:
        return None
    version, command, length = _HEADER.unpack_from(wire)
    if version != 1 or len(wire) != 4 + length:
        return None
    if command == 0 and length == 0:
        return 0
    if command == 4 and length == 6 and wire[4:] == _mac_bytes(mac):
        return 4
    return None


def build_discovery_response(
    info: dict[str, Any],
    *,
    ip: str,
    hostname: str,
    adopted: bool,
    command: int = 0,
) -> bytes:
    """Build a Ubiquiti v1 TLV discovery response packet for an AI Key."""
    mac = _mac_bytes(info["mac"])
    addr = ipaddress.IPv4Address(ip)
    uptime = max(0, min(int(info.get("uptime", 0)), 0xFFFFFFFF))
    sysid = int(str(info.get("sysid", "0xa5f0")), 16)
    platform = str(info.get("type", "UP-AI-KEY"))
    version = str(info.get("version", "2.2.8"))

    fields = [
        (0x02, mac + addr.packed),  # IPINFO (addresses[] on Protect 7.4+; primary on older Protect)
        (0x2F, mac + addr.packed),  # PRIMARY_ADDRESS (required for host/ip on Protect 7.4+)
        (0x01, mac),
        (0x0A, struct.pack(">I", uptime)),
        (0x0B, hostname.encode("utf-8")[:63]),
        (0x0C, platform.encode("utf-8")[:63]),
        (0x17, struct.pack(">I", int(not adopted))),
        (0x03, version.encode("utf-8")[:127]),
        (0x10, struct.pack("<H", sysid)),
    ]
    payload = b"".join(_TLV.pack(kind, len(val)) + val for kind, val in fields)
    return _HEADER.pack(1, command, len(payload)) + payload


@dataclass
class DiscoveryTarget:
    """Single virtual UniFi device advertised by the UDP 10001 discovery responder."""

    mac: str
    advertise_ip: str
    hostname: str
    info_provider: Callable[[], dict[str, Any]]
    adopted_provider: Callable[[], bool]


def resolve_ipv4(host: str) -> str:
    """Resolve an IPv4 address or hostname to a concrete IPv4 string."""
    cleaned = (host or "").strip()
    if not cleaned:
        raise ValueError("Controller host is empty")
    try:
        return str(ipaddress.IPv4Address(cleaned))
    except ValueError:
        pass
    infos = socket.getaddrinfo(cleaned, None, socket.AF_INET, socket.SOCK_DGRAM)
    if not infos:
        raise OSError(f"No IPv4 address resolved for {cleaned!r}")
    return str(infos[0][4][0])


def _enable_discovery_port_reuse(sock: socket.socket) -> None:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if hasattr(socket, "SO_REUSEPORT"):
        with contextlib.suppress(OSError):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)


def send_discovery_announce(
    target: DiscoveryTarget,
    controller_host: str,
    controller_port: int,
    *,
    source_port: int | None = DISCOVERY_PORT,
) -> tuple[str, int]:
    """Send a single unsolicited Ubiquiti v1 discovery packet directly to Protect's UDP socket."""
    if not 1 <= int(controller_port) <= 65535:
        raise ValueError(f"controller_port must be between 1 and 65535 (got {controller_port!r})")
    dest_ip = resolve_ipv4(controller_host)
    pkt = build_discovery_response(
        target.info_provider(),
        ip=target.advertise_ip,
        hostname=target.hostname,
        adopted=target.adopted_provider(),
        command=0,
    )
    dest = (dest_ip, int(controller_port))
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP) as udp_sock:
        bind_port = int(source_port) if source_port is not None else 0
        if 1 <= bind_port <= 65535:
            _enable_discovery_port_reuse(udp_sock)
            try:
                udp_sock.bind(("0.0.0.0", bind_port))
            except OSError as exc:
                LOG.warning("Cannot bind UDP discovery source port %d (%s). Using an ephemeral port.", bind_port, exc)
        udp_sock.sendto(pkt, dest)
    return dest


class DiscoveryProtocol(asyncio.DatagramProtocol):
    def __init__(self, targets: list[DiscoveryTarget]) -> None:
        self._targets = targets
        self.datagrams_received = 0
        self.reply_attempts = 0
        self.socket_errors = 0
        self._transport: asyncio.DatagramTransport | None = None

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self._transport = transport  # type: ignore[assignment]

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        if self._transport is None:
            return
        self.datagrams_received += 1
        for target in self._targets:
            cmd = parse_discovery_query(data, target.mac)
            if cmd is None:
                continue
            try:
                reply = build_discovery_response(
                    target.info_provider(),
                    ip=target.advertise_ip,
                    hostname=target.hostname,
                    adopted=target.adopted_provider(),
                    command=cmd,
                )
                self.reply_attempts += 1
                self._transport.sendto(reply, addr)
                LOG.debug(
                    "Attempted v1 discovery reply cmd=%d for %s (%s) from %s:%d",
                    cmd,
                    target.hostname,
                    target.mac,
                    addr[0],
                    addr[1],
                )
            except Exception as exc:
                LOG.debug("Failed to answer discovery query for %s: %s", target.mac, exc)

    def error_received(self, exc: Exception) -> None:
        self.socket_errors += 1
        if self.socket_errors == 1:
            LOG.warning("UDP discovery socket error: %s", exc)


class DiscoveryService:
    """Async UDP 10001 discovery listener (unicast + optional multicast join)."""

    def __init__(
        self,
        *,
        port: int,
        targets: list[DiscoveryTarget] | None = None,
        mac: str = "",
        advertise_ip: str = "",
        hostname: str = "",
        info_provider: Callable[[], dict[str, Any]] | None = None,
        adopted_provider: Callable[[], bool] | None = None,
        unicast_controller_host: str = "",
        unicast_controller_port: int = 0,
        unicast_interval_s: float = _UNICAST_ANNOUNCE_INTERVAL_S,
    ) -> None:
        self._port = port
        if targets is not None:
            self._targets = list(targets)
        else:
            assert info_provider is not None and adopted_provider is not None
            self._targets = [
                DiscoveryTarget(
                    mac=mac,
                    advertise_ip=advertise_ip,
                    hostname=hostname,
                    info_provider=info_provider,
                    adopted_provider=adopted_provider,
                )
            ]
        self._unicast_announces = 0
        self._unicast_host = (unicast_controller_host or "").strip()
        self._unicast_port = int(unicast_controller_port or 0)
        self._unicast_interval_s = float(unicast_interval_s)
        self._transport: asyncio.DatagramTransport | None = None
        self._unicast_task: asyncio.Task[None] | None = None
        self._protocol: DiscoveryProtocol | None = None

    def status(self) -> dict[str, int] | None:
        if self._protocol is None:
            return None
        return {
            "datagramsReceived": self._protocol.datagrams_received,
            "replyAttempts": self._protocol.reply_attempts,
            "socketErrors": self._protocol.socket_errors,
            "unicastAnnounces": self._unicast_announces,
        }

    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        _enable_discovery_port_reuse(sock)
        sock.bind(("0.0.0.0", self._port))
        self._join_multicast(sock)
        sock.setblocking(False)
        self._transport, self._protocol = await loop.create_datagram_endpoint(
            lambda: DiscoveryProtocol(self._targets),
            sock=sock,
        )
        summary = ", ".join(f"{t.hostname}@{t.advertise_ip}({t.mac})" for t in self._targets)
        LOG.info("UDP discovery listening on 0.0.0.0:%d (advertising %s)", self._port, summary)
        self._unicast_announces = 0
        if self._unicast_host and 1 <= self._unicast_port <= 65535:
            self._unicast_task = asyncio.create_task(
                self._unicast_announce_loop(),
                name="keystone-discovery-unicast",
            )

    def ensure_unicast_announce_loop(self) -> None:
        """Restart unicast discovery if configured and the previous loop exited."""
        if self._transport is None:
            return
        if not (self._unicast_host and 1 <= self._unicast_port <= 65535):
            return
        if self._unicast_task is not None and not self._unicast_task.done():
            return
        self._unicast_task = asyncio.create_task(
            self._unicast_announce_loop(),
            name="keystone-discovery-unicast",
        )

    async def _unicast_announce_loop(self) -> None:
        """Periodically unicast v1 discovery packets to Protect's UDP socket until adopted."""
        logged = False
        while self._transport is not None:
            pending = [t for t in self._targets if not t.adopted_provider()]
            if not pending:
                if logged:
                    LOG.info("All discovery targets adopted; stopping unicast discovery announces")
                return
            try:
                dest_ip = await asyncio.to_thread(resolve_ipv4, self._unicast_host)
            except Exception as exc:
                LOG.warning(
                    "Unicast discovery announce to %s:%d failed: %s",
                    self._unicast_host,
                    self._unicast_port,
                    exc,
                )
                await asyncio.sleep(self._unicast_interval_s)
                continue

            sent = 0
            for target in pending:
                if target.adopted_provider():
                    continue
                try:
                    pkt = build_discovery_response(
                        target.info_provider(),
                        ip=target.advertise_ip,
                        hostname=target.hostname,
                        adopted=False,
                        command=0,
                    )
                    self._transport.sendto(pkt, (dest_ip, self._unicast_port))
                    self._unicast_announces += 1
                    sent += 1
                except Exception as exc:
                    LOG.warning(
                        "Unicast discovery announce for %s (%s) to %s:%d failed: %s",
                        target.hostname,
                        target.mac,
                        dest_ip,
                        self._unicast_port,
                        exc,
                    )
            if sent and not logged:
                LOG.info(
                    "Sent unicast v1 discovery announce to %s:%d for %d unadopted target(s)",
                    dest_ip,
                    self._unicast_port,
                    sent,
                )
                logged = True
            await asyncio.sleep(self._unicast_interval_s)

    def _join_multicast(self, sock: socket.socket) -> None:
        """Join Ubiquiti multicast discovery on advertised LAN interfaces and the default interface."""
        ifaces: list[str] = []
        for target in self._targets:
            try:
                addr = ipaddress.IPv4Address(target.advertise_ip)
            except ValueError:
                continue
            if not (addr.is_loopback or addr.is_unspecified or addr.is_multicast):
                ip_str = str(addr)
                if ip_str not in ifaces:
                    ifaces.append(ip_str)
        ifaces.append("0.0.0.0")

        joined = False
        last_exc: OSError | None = None
        for iface in ifaces:
            try:
                mreq = socket.inet_aton(DISCOVERY_MCAST_GROUP) + socket.inet_aton(iface)
                sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
                joined = True
            except OSError as exc:
                last_exc = exc
        if not joined and last_exc is not None:
            LOG.warning(
                "Multicast join on %s skipped (%s); unicast UDP %d active",
                DISCOVERY_MCAST_GROUP,
                last_exc,
                self._port,
            )

    async def stop(self) -> None:
        if self._unicast_task is not None:
            self._unicast_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._unicast_task
            self._unicast_task = None
        if self._transport is not None:
            self._transport.close()
            self._transport = None
            self._protocol = None

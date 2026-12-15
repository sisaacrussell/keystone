"""Resolve a Protect-paired camera's Device and Events services using WS-Discovery."""

from __future__ import annotations

import asyncio
import ipaddress
import socket
import uuid
from collections.abc import Container
from contextlib import suppress
from dataclasses import dataclass
from xml.parsers.expat import ExpatError

import aiohttp
from yarl import URL

from .config import normalize_mac
from .onvif_events import (
    DEVICE,
    EVENTS,
    MEDIA,
    SCHEMA,
    SOAP,
    WSA04,
    _child,
    _children,
    _Client,
    _Endpoint,
    _ProtocolError,
    _SoapBuilder,
    _text,
    onvif_endpoint_url,
)

WSD = "http://schemas.xmlsoap.org/ws/2005/04/discovery"
NETWORK = "http://www.onvif.org/ver10/network/wsdl"
# ONVIF devices advertise both types. Some bridges answer only the transmitter type.
_TYPES = ("tds:Device", "dn:NetworkVideoTransmitter")
_DISCOVERY_TIME = 1.5
_PORT = 3702
_MAX_ENDPOINTS = 32


@dataclass(frozen=True)
class DeviceAddress:
    epr: str
    url: URL
    macs: frozenset[str]


def _probe_matches(data: bytes, message_ids: Container[str], hosts: set[str], *, from_device: bool = True) -> set[DeviceAddress]:
    """Only a reply sent by the device itself can vouch for its MAC scope."""
    try:
        root = _SoapBuilder().parseString(data).documentElement
    except (ExpatError, LookupError, ValueError):
        return set()
    header = _child(root, "Header", SOAP)
    if (root.namespaceURI != SOAP or root.localName != "Envelope"
            or _text(_child(header, "RelatesTo", WSA04)) not in message_ids
            or _text(_child(header, "Action", WSA04)) != WSD + "/ProbeMatches"):
        return set()
    matches = _child(_child(root, "Body", SOAP), "ProbeMatches", WSD)
    urls = set()
    for match in _children(matches, "ProbeMatch", WSD):
        ref = _child(match, "EndpointReference", WSA04)
        epr = _text(_child(ref, "Address", WSA04))
        if not epr:
            continue
        macs = set()
        scopes = _text(_child(match, "Scopes", WSD)).split() if from_device else []
        for scope in scopes:
            prefix, _, value = scope.lower().rpartition("/")
            if prefix == "onvif://www.onvif.org/macaddress":
                with suppress(ValueError):
                    macs.add(normalize_mac(value))
        for address in _text(_child(match, "XAddrs", WSD)).split():
            with suppress(_ProtocolError):
                url = onvif_endpoint_url(address)
                if url.host in hosts and len(urls) < _MAX_ENDPOINTS:
                    urls.add(DeviceAddress(epr, url, frozenset(macs)))
    return urls


async def _probe_device(host: str, family: int, peer: tuple) -> set[DeviceAddress]:
    ip = ipaddress.ip_address(peer[0])
    if ip.is_unspecified or ip.is_multicast or str(ip) == "255.255.255.255":
        return set()
    message_ids = {f"urn:uuid:{uuid.uuid4()}": types for types in _TYPES}
    probes = [(f'<s:Envelope xmlns:s="{SOAP}" xmlns:a="{WSA04}" xmlns:d="{WSD}" xmlns:tds="{DEVICE}" xmlns:dn="{NETWORK}">'
               f'<s:Header><a:Action>{WSD}/Probe</a:Action><a:MessageID>{message_id}</a:MessageID>'
               '<a:To>urn:schemas-xmlsoap-org:ws:2005:04:discovery</a:To></s:Header>'
               f'<s:Body><d:Probe><d:Types>{types}</d:Types></d:Probe></s:Body></s:Envelope>').encode()
              for message_id, types in message_ids.items()]
    loop = asyncio.get_running_loop()
    found = set()
    # Select the paired stream's route on multihomed hosts. Discovery carries no credentials.
    with socket.socket(family, socket.SOCK_DGRAM) as route, socket.socket(family, socket.SOCK_DGRAM) as sock:
        route.connect(peer)
        local = route.getsockname()
        sock.bind((local[0], 0, *local[2:]))
        sock.setblocking(False)
        if family == socket.AF_INET:
            sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(local[0]))
            sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 1)
            group = ("239.255.255.250", _PORT)
        else:
            scope = peer[3] or local[3]
            group = ("ff02::c", _PORT, 0, scope)
        for probe in probes:
            await loop.sock_sendto(sock, probe, peer)
            with suppress(OSError):
                await loop.sock_sendto(sock, probe, group)
        with suppress(TimeoutError):
            async with asyncio.timeout(_DISCOVERY_TIME):
                for _ in range(128):
                    data, sender = await loop.sock_recvfrom(sock, 65535)
                    # A proxy can answer the multicast probe from its own address for the
                    # paired host. Its addresses still need the device's own MAC proof.
                    found.update(_probe_matches(data, message_ids, {host, peer[0]},
                                                from_device=sender[0] == peer[0]))
                    if len(found) >= _MAX_ENDPOINTS:
                        break
    return found


async def _device_urls(host: str) -> set[DeviceAddress]:
    infos = await asyncio.get_running_loop().getaddrinfo(host, _PORT, type=socket.SOCK_DGRAM)
    peers = dict.fromkeys((family, peer) for family, _, _, _, peer in infos)
    found = set()
    for family, peer in list(peers)[:4]:
        with suppress(OSError):
            found.update(await _probe_device(host, family, peer))
    return found


async def discover_events(session: aiohttp.ClientSession, stream: URL, mac: str) -> URL:
    """Check device identity before using the stream login, including on shared-IP bridges."""
    try:
        mac = normalize_mac(mac)
    except ValueError:
        raise _ProtocolError("Pairing did not supply a camera MAC") from None
    endpoints = await _device_urls(stream.host)
    anonymous = _Client(session, "", "")
    matches: dict[str, list[URL]] = {}
    for address in endpoints:
        if address.macs:
            if mac in address.macs:
                matches.setdefault(address.epr, []).append(address.url)
            continue
        try:
            response = await anonymous.call(_Endpoint(address.url), "GetNetworkInterfaces", timeout=2)
        except (aiohttp.ClientError, OSError, _ProtocolError):
            continue
        for interface in _children(response, "NetworkInterfaces", DEVICE):
            hw = _text(_child(_child(interface, "Info", SCHEMA), "HwAddress", SCHEMA))
            with suppress(ValueError):
                if normalize_mac(hw) == mac:
                    matches.setdefault(address.epr, []).append(address.url)
                    break
    if len(matches) != 1:
        raise _ProtocolError("Camera identity unavailable or ambiguous")
    # One physical device may advertise both HTTP and HTTPS for the same endpoint reference.
    urls = next(iter(matches.values()))
    device = _Endpoint(min(urls, key=lambda u: (u.scheme != "https", str(u))))
    client = _Client(session, stream.user or "", stream.password or "", challenge=True)
    response = None
    with suppress(_ProtocolError):
        response = await client.call(device, "GetServices", "<tds:IncludeCapability>false</tds:IncludeCapability>")
    services = {
        _text(_child(service, "Namespace", DEVICE)): _text(_child(service, "XAddr", DEVICE))
        for service in _children(response, "Service", DEVICE)
    }
    if not services.get(EVENTS) or not services.get(MEDIA):
        response = await client.call(device, "GetCapabilities", "<tds:Category>All</tds:Category>")
        caps = _child(response, "Capabilities", DEVICE)
        for namespace, name in ((EVENTS, "Events"), (MEDIA, "Media")):
            if value := _text(_child(_child(caps, name, SCHEMA), "XAddr", SCHEMA)):
                services[namespace] = value

    def service_url(namespace: str) -> URL:
        url = onvif_endpoint_url(services.get(namespace, ""))
        # The service port may differ on the device (ONVIF Core 8.1.2).
        if (url.scheme, url.host) != (device.url.scheme, device.url.host):
            raise _ProtocolError("Service outside paired device")
        return url

    events = service_url(EVENTS)
    # A MAC identifies an encoder, not an RTSP input. Prove there is a single
    # input before accepting its anonymous motion property on behalf of this stream.
    sources = await client.call(_Endpoint(service_url(MEDIA)), "GetVideoSources")
    inputs = {source.getAttribute("token") for source in _children(sources, "VideoSources", MEDIA)}
    if len(inputs) != 1 or "" in inputs:
        raise _ProtocolError("A single camera video input could not be verified")
    return events

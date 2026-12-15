"""Discovery and service negotiation against loopback devices with independent addresses."""

import asyncio
import hashlib
from contextlib import AsyncExitStack
from urllib.request import parse_http_list, parse_keqv_list
from xml.etree import ElementTree as ET

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from yarl import URL

from keystone import onvif_discovery as disco
from keystone import onvif_events as ev

MAC = "00:00:5E:00:53:01"
OTHER = "00:00:5E:00:53:02"


def matches(mid, entries):
    parts = []
    for epr, urls, mac in entries:
        scopes = f"onvif://www.onvif.org/MacAddress/{mac}" if mac else "onvif://www.onvif.org/name/Video"
        parts.append(f"<d:ProbeMatch><a:EndpointReference><a:Address>{epr}</a:Address></a:EndpointReference>"
                     f"<d:Scopes>{scopes}</d:Scopes><d:XAddrs>{urls}</d:XAddrs></d:ProbeMatch>")
    return (f'<s:Envelope xmlns:s="{ev.SOAP}" xmlns:d="{disco.WSD}" xmlns:a="{ev.WSA04}">'
            f"<s:Header><a:Action>{disco.WSD}/ProbeMatches</a:Action><a:RelatesTo>{mid}</a:RelatesTo></s:Header>"
            f'<s:Body><d:ProbeMatches>{"".join(parts)}</d:ProbeMatches></s:Body></s:Envelope>').encode()


def response(body):
    return web.Response(content_type="application/soap+xml", body=(
        f'<s:Envelope xmlns:s="{ev.SOAP}" xmlns:d="{ev.DEVICE}" xmlns:t="{ev.SCHEMA}">'
        f'<s:Body>{body}</s:Body></s:Envelope>').encode())


@pytest.mark.parametrize("probe_type", disco._TYPES)
@pytest.mark.parametrize("legacy", [True, False])
async def test_shared_ip_probe_matches_and_device_identity(monkeypatch, legacy, probe_type):
    async with AsyncExitStack() as stack:
        devices, reads = [], []

        def handle(mac):
            async def post(req):
                node = ET.fromstring(await req.read()).find(f"{{{ev.SOAP}}}Body")[0]
                name = node.tag.split("}")[1]
                reads.append((mac, name))
                assert not req.headers.get("Authorization")
                if name == "GetVideoSources":
                    assert node.tag == f"{{{ev.MEDIA}}}GetVideoSources"
                    return response(f'<m:GetVideoSourcesResponse xmlns:m="{ev.MEDIA}"><m:VideoSources token="video"/>'
                                    '</m:GetVideoSourcesResponse>')
                if name == "GetNetworkInterfaces":
                    return response(f"<d:GetNetworkInterfacesResponse><d:NetworkInterfaces><t:Info>"
                                    f"<t:HwAddress>{mac}</t:HwAddress></t:Info>"
                                    "</d:NetworkInterfaces></d:GetNetworkInterfacesResponse>")
                if name == "GetServices" and legacy:
                    return web.Response(status=501)
                target = devices[mac == OTHER].make_url("/custom/alarm")
                media = devices[mac == OTHER].make_url("/device")
                if name == "GetCapabilities":
                    assert node.findtext(f"{{{ev.DEVICE}}}Category") == "All"
                    return response(f"<d:GetCapabilitiesResponse><d:Capabilities><t:Events><t:XAddr>{target}</t:XAddr>"
                                    f"</t:Events><t:Media><t:XAddr>{media}</t:XAddr></t:Media></d:Capabilities></d:GetCapabilitiesResponse>")
                assert name == "GetServices"
                return response(f"<d:GetServicesResponse><d:Service><d:Namespace>{ev.EVENTS}</d:Namespace>"
                                f"<d:XAddr>{target}</d:XAddr></d:Service><d:Service><d:Namespace>{ev.MEDIA}</d:Namespace>"
                                f"<d:XAddr>{media}</d:XAddr></d:Service></d:GetServicesResponse>")
            return post

        for mac in (MAC, OTHER):
            app = web.Application()
            app.router.add_post("/device", handle(mac))
            devices.append(await stack.enter_async_context(TestServer(app)))

        class Responder(asyncio.DatagramProtocol):
            def connection_made(self, transport):
                self.transport = transport

            def datagram_received(self, data, peer):
                probe = ET.fromstring(data)
                if probe.findtext(f".//{{{disco.WSD}}}Types") != probe_type:
                    return  # Scrypted's ONVIF Rebroadcast answers only the transmitter type.
                mid = probe.findtext(f".//{{{ev.WSA04}}}MessageID")
                entries = [(f"urn:uuid:00000000-0000-4000-8000-{i:012x}", str(d.make_url("/device")), "") for i, d in enumerate(devices)]
                self.transport.sendto(matches("unrelated", entries), peer)
                self.transport.sendto(matches(mid, entries), peer)

        udp, _ = await asyncio.get_running_loop().create_datagram_endpoint(Responder, local_addr=("127.0.0.1", 0))
        stack.callback(udp.close)
        monkeypatch.setattr(disco, "_PORT", udp.get_extra_info("sockname")[1])
        monkeypatch.setattr(disco, "_DISCOVERY_TIME", 0.06)
        session = await stack.enter_async_context(aiohttp.ClientSession())
        stream = URL("rtsp://viewer:sample@127.0.0.1/live")
        for mac, device in zip((MAC, OTHER), devices, strict=True):
            assert await disco.discover_events(session, stream, mac) == device.make_url("/custom/alarm")
        assert reads.count((OTHER, "GetServices")) == reads.count((MAC, "GetServices")) == 1
        assert reads.count((MAC, "GetCapabilities")) == int(legacy)


def test_probe_rejects_foreign_referrals_and_handles_multiple_addresses_for_one_epr():
    safe = "https://192.0.2.10:8443/device"
    raw = matches("one", [("urn:uuid:camera", f"{safe} http://192.0.2.11/other", MAC)])
    assert disco._probe_matches(raw, {"one", "two"}, {"192.0.2.10"}) == {
        disco.DeviceAddress("urn:uuid:camera", URL(safe), frozenset({"00005E005301"}))
    }
    assert not disco._probe_matches(raw, {"two"}, {"192.0.2.10"})
    # A proxy answering for the paired host keeps the address but cannot vouch for its MAC.
    assert disco._probe_matches(raw, {"one"}, {"192.0.2.10"}, from_device=False) == {
        disco.DeviceAddress("urn:uuid:camera", URL(safe), frozenset())
    }


@pytest.mark.parametrize("source_count", [1, 2])
async def test_protected_camera_digest_and_standard_mac_scope(monkeypatch, source_count):
    calls = []
    realm, nonce = "fixture", "abcdef"
    challenge = f'Digest realm="{realm}", nonce="{nonce}", algorithm=SHA-256, qop="auth"'

    def digest(value):
        return hashlib.sha256(value.encode()).hexdigest()

    async def event_properties(req):
        body = await req.read()
        assert ET.fromstring(body).find(f".//{{{ev._SEC}}}Security") is None
        authorization = req.headers.get("Authorization")
        calls.append(bool(authorization))
        if not authorization:
            return web.Response(status=401, headers={"WWW-Authenticate": challenge})
        fields = parse_keqv_list(parse_http_list(authorization.removeprefix("Digest ")))
        expected = digest(":".join((digest(f"viewer:{realm}:sample"), nonce, fields["nc"], fields["cnonce"],
                                    "auth", digest(f"POST:{req.path}"))))
        assert fields["username"] == "viewer" and fields["response"] == expected
        return response(f'<e:GetEventPropertiesResponse xmlns:e="{ev.EVENTS}"/>')

    async with AsyncExitStack() as stack:
        events = web.Application()
        events.router.add_post("/alarm", event_properties)
        service = await stack.enter_async_context(TestServer(events))
        target = service.make_url("/alarm")

        async def device_read(req):
            node = ET.fromstring(await req.read()).find(f"{{{ev.SOAP}}}Body")[0]
            if node.tag == f"{{{ev.MEDIA}}}GetVideoSources":
                tokens = "".join(f'<m:VideoSources token="input{i}"/>' for i in range(source_count))
                return response(f'<m:GetVideoSourcesResponse xmlns:m="{ev.MEDIA}">{tokens}</m:GetVideoSourcesResponse>')
            assert node.tag == f"{{{ev.DEVICE}}}GetServices"
            assert req.headers.get("Authorization") is None
            return response(f"<d:GetServicesResponse><d:Service><d:Namespace>{ev.EVENTS}</d:Namespace>"
                            f"<d:XAddr>{target}</d:XAddr></d:Service><d:Service><d:Namespace>{ev.MEDIA}</d:Namespace>"
                            f"<d:XAddr>{req.url}</d:XAddr></d:Service></d:GetServicesResponse>")

        app = web.Application()
        app.router.add_post("/device", device_read)
        device = await stack.enter_async_context(TestServer(app))
        addr = disco.DeviceAddress("urn:uuid:77777777-1234-4abc-8000-000000000001", device.make_url("/device"), frozenset({"00005E005301"}))

        async def addresses(_host):
            return {addr}

        monkeypatch.setattr(disco, "_device_urls", addresses)
        session = await stack.enter_async_context(aiohttp.ClientSession())
        stream = URL("rtsp://viewer:sample@127.0.0.1/live")
        if source_count > 1:
            with pytest.raises(ev._ProtocolError, match="single camera video input"):
                await disco.discover_events(session, stream, MAC)
            assert not calls  # Decline the whole encoder before opening its Events service.
            return
        url = await disco.discover_events(session, stream, MAC)
        assert url == target and url.port != addr.url.port
        await ev._Client(session, stream.user, stream.password, challenge=True).call(ev._Endpoint(url), "GetEventProperties")
        assert calls == [False, True]
        with pytest.raises(ev._ProtocolError, match="identity"):
            await disco.discover_events(session, stream, OTHER)


async def test_ambiguous_identity_stays_on_frame_motion(monkeypatch):
    async def candidates(_host):
        return {
            disco.DeviceAddress(f"urn:uuid:00000000-0000-4000-8000-00000000000{i}",
                                URL(f"http://192.0.2.10:{8000+i}/device"), frozenset({"00005E005301"}))
            for i in (1, 2)
        }
    monkeypatch.setattr(disco, "_device_urls", candidates)
    async with aiohttp.ClientSession() as session:
        with pytest.raises(ev._ProtocolError, match="ambiguous"):
            await disco.discover_events(session, URL("rtsp://viewer:sample@192.0.2.10/video"), MAC)


async def test_protected_identity_without_mac_scope_does_not_receive_the_stream_login(monkeypatch):
    calls = []
    async def identity(req):
        msg = ET.fromstring(await req.read())
        assert msg.find(f".//{{{ev._SEC}}}Security") is None
        assert "Authorization" not in req.headers
        calls.append(msg.find(f"{{{ev.SOAP}}}Body")[0].tag)
        return web.Response(status=401, headers={"WWW-Authenticate": 'Digest realm="camera", nonce="one"'})

    async with AsyncExitStack() as stack:
        app = web.Application()
        app.router.add_post("/device", identity)
        device = await stack.enter_async_context(TestServer(app))
        async def addresses(_):
            return {disco.DeviceAddress("camera", device.make_url("/device"), frozenset())}
        monkeypatch.setattr(disco, "_device_urls", addresses)
        session = await stack.enter_async_context(aiohttp.ClientSession())
        with pytest.raises(ev._ProtocolError, match="identity"):
            await disco.discover_events(session, URL("rtsp://viewer:sample@127.0.0.1/live"), MAC)
        assert calls == [f"{{{ev.DEVICE}}}GetNetworkInterfaces"]

"""ONVIF motion transport fixtures; all HTTP traffic stays on loopback."""

import asyncio
import base64
import hashlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape

import pytest
from aiohttp import ClientConnectorCertificateError, ClientSession, web
from aiohttp.test_utils import TestServer

from keystone import aiport
from keystone import onvif_events as ev
from keystone.aiport_detector import SmartDetectTracker
from keystone.aiport_flv import MotionVideoBuffer
from keystone.config import Config, OnvifMotionSource
from keystone.tls import build_server_ssl_context, ensure_device_certificate

_VENDOR = "urn:example:pullpoint"
_NS = {"s": ev.SOAP, "tev": ev.EVENTS, "tt": ev.SCHEMA, "tns1": ev.TOPICS, "wsnt": ev.WSNT,
       "wstop": ev.WSTOP, "a": ev.WSA, "old": ev.WSA04, "cam": _VENDOR}
_XMLNS = " ".join(f'xmlns:{name}="{uri}"' for name, uri in _NS.items())
_VIDEO = "<tt:VideoSource><tt:MotionAlarm wstop:topic='true'/></tt:VideoSource>"
_RULE = "<tns1:RuleEngine><CellMotionDetector><Motion wstop:topic='true'/></CellMotionDetector></tns1:RuleEngine>"
_PROPERTIES = f"<tev:GetEventPropertiesResponse><tev:TopicSet>{_VIDEO}{_RULE}</tev:TopicSet></tev:GetEventPropertiesResponse>"
_CLOCK = "2040-02-03T04:05:06Z"


def _utc(seconds):
    return datetime.fromtimestamp(seconds, UTC).isoformat()


def _soap(body):
    return web.Response(body=f"<s:Envelope {_XMLNS}><s:Body>{body}</s:Body></s:Envelope>".encode(),
                        content_type="application/soap+xml")


def _subscription(address, *, version="a", current=_CLOCK, expires="2040-02-03T04:07:06Z", refs=""):
    clock = f"<wsnt:CurrentTime>{current}</wsnt:CurrentTime>" if current else ""
    return (f"<tev:CreatePullPointSubscriptionResponse><tev:SubscriptionReference>"
            f"<{version}:Address>{escape(address)}</{version}:Address>{refs}</tev:SubscriptionReference>"
            f"{clock}<wsnt:TerminationTime>{expires}</wsnt:TerminationTime>"
            "</tev:CreatePullPointSubscriptionResponse>")


def _notice(topic="tns1:VideoSource/MotionAlarm", value="true", *, field="State", source="front",
            source_field="Source", op="Changed", stamp="2025-05-10T09:12:01.123Z", extra=""):
    return (f"<wsnt:NotificationMessage><wsnt:Topic>{topic}</wsnt:Topic><wsnt:Message>"
            f'<tt:Message PropertyOperation="{op}" UtcTime="{stamp}"><tt:Source>'
            f'<tt:SimpleItem Name="{source_field}" Value="{source}"/></tt:Source>'
            f'<tt:Data><tt:SimpleItem Name="{field}" Value="{value}"/>{extra}</tt:Data>'
            "</tt:Message></wsnt:Message></wsnt:NotificationMessage>")


def _pull(notices=""):
    return _soap(f"<tev:PullMessagesResponse>{notices}</tev:PullMessagesResponse>")


@asynccontextmanager
async def _device(respond) -> AsyncIterator[TestServer]:
    async def handle(req):
        data = await req.read()
        envelope = ET.fromstring(data)
        header = envelope.find("s:Header", _NS)
        body = envelope.find("s:Body", _NS)[0]
        ns, operation = body.tag[1:].split("}")
        assert ns == (ev.WSNT if operation in ("Renew", "Unsubscribe") else ev.EVENTS)
        assert header.findtext("{*}Action") == ev._ACTIONS[operation]
        assert ev._ACTIONS[operation] in req.headers["Content-Type"]
        assert header.findtext("{*}To") == str(req.url)
        return await respond(operation, req, header, body)

    app = web.Application()
    app.router.add_post("/{path:.*}", handle)
    async with TestServer(app) as server:
        yield server


async def _stop(task):
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 3)


def _element(xml):
    return ev._SoapBuilder().parseString(f"<root {_XMLNS}>{xml}</root>".encode()).documentElement.firstChild


def test_motion_is_an_advertised_exact_topic_and_source():
    props = _element(f"<tev:GetEventPropertiesResponse><wstop:TopicSet>{_RULE}{_VIDEO}"
                     "<cam:VideoSource><cam:MotionAlarm/></cam:VideoSource>"
                     "</wstop:TopicSet></tev:GetEventPropertiesResponse>")
    assert ev._advertised(props) == set(ev._MOTION)
    bad = _element("<tev:GetEventPropertiesResponse><wstop:TopicSet>"
                   "<tns1:Analytics><tns1:MotionAlarm/></tns1:Analytics>"
                   "<tns1:VideoSource><tns1:MotionAlarm wstop:topic='false'/></tns1:VideoSource>"
                   "</wstop:TopicSet></tev:GetEventPropertiesResponse>")
    assert ev._advertised(bad) == set()
    good_rule = _notice("tns1:RuleEngine/CellMotionDetector/Motion", "0", field="IsMotion",
                        source_field="VideoSourceConfigurationToken", stamp="not-a-date")
    mixed = (
        _notice(op="Initialized", value="1", stamp="2025-05-10T11:12:01.123456+02:00")
        + _notice(source="other") + _notice(source_field="Rule")
        + _notice(topic="cam:VideoSource/MotionAlarm") + _notice(topic="tns1:VideoSource/MotionAlarm/Extra")
        + _notice(topic="tns1:RuleEngine/LineDetector/Crossed") + _notice(field="Confidence")
        + _notice(value="unknown") + _notice(extra='<tt:SimpleItem Name="State" Value="false"/>')
        + good_rule + _notice(op="Deleted") + _notice(op="Unspecified")
    )
    response = _element(f"<tev:PullMessagesResponse>{mixed}</tev:PullMessagesResponse>")
    stamp = int(datetime(2025, 5, 10, 9, 12, 1, 123000, UTC).timestamp() * 1000)
    assert [(v,t) for _,v,t in ev._notifications(response, ev._MOTION[0], "front")] == [(True, stamp), (None, stamp), (None, stamp), (None, stamp), (None, stamp)]
    assert [(v,t) for _,v,t in ev._notifications(response, ev._MOTION[1], "front")] == [(False, None)]


@pytest.mark.parametrize("raw", [
    "", "rtsp://192.0.2.40/stream", "http://fixture:secret@192.0.2.40/events",
    "http://@192.0.2.40/service", "http://192.0.2.40:99999/events", "http://192.0.2.40:0/events", "//192.0.2.41/service",
    "https://192.0.2.40:443/other", "http://192.0.2.40/path#fragment",
])
def test_subscription_address_stays_on_configured_camera(raw):
    base = ev.onvif_endpoint_url("http://192.0.2.40/events")
    with pytest.raises(ev._ProtocolError, match="endpoint"):
        ev._Endpoint.subscription(_element(_subscription(raw)), base)


def test_endpoint_resolution_keeps_the_port_by_default():
    base = ev.onvif_endpoint_url("http://192.0.2.40/events")
    with pytest.raises(ev._ProtocolError, match="endpoint"):
        ev.onvif_endpoint_url("http://192.0.2.40:8000/other", base)


@pytest.mark.parametrize("raw", ["/events", "http://192.0.2.40:0/events", "https://user:private@camera.example/events"])
def test_configured_endpoint_must_be_absolute_and_safe(raw):
    with pytest.raises(ValueError, match="endpoint") as failure:
        ev.onvif_endpoint_url(raw)
    assert raw not in str(failure.value)


def test_reference_parameter_bounds_and_header_names(monkeypatch):
    url = ev.onvif_endpoint_url("https://camera.example/events")
    assert ev.onvif_endpoint_url("https://CAMERA.EXAMPLE:443/sub?q=a%2Fb", url).raw_query_string == "q=a%2Fb"
    for param in ("<a:To>https://other.example</a:To>", "<cam:Long>padding</cam:Long>"):
        if param.startswith("<cam:Long>"):
            monkeypatch.setattr(ev, "_MAX_REFERENCE_HEADERS", 32)
        refs = f"<a:ReferenceParameters>{param}</a:ReferenceParameters>"
        with pytest.raises(ev._ProtocolError):
            ev._Endpoint.subscription(_element(_subscription("/sub", refs=refs)), url)


def test_lease_keeps_camera_and_monotonic_time_domains(monkeypatch):
    clock = SimpleNamespace(monotonic=lambda: 100.0, time=lambda: 0.0)
    monkeypatch.setattr(ev, "time", clock)
    client = ev._Client(None, "", "")
    expires = "<wsnt:TerminationTime>2040-02-03T04:06:06Z</wsnt:TerminationTime>"
    # A missing CurrentTime tells us nothing about this camera's wall clock.
    assert client.renew_at(_element(f"<wsnt:RenewResponse>{expires}</wsnt:RenewResponse>")) == 100 + ev._LEASE_S * .75
    assert client.renew_at(_element(f"<tev:PullMessagesResponse><tev:CurrentTime>{_CLOCK}</tev:CurrentTime>"
                                    f"{expires}</tev:PullMessagesResponse>")) == 145
    clock.monotonic = lambda: 120.0
    clock.time = lambda: 4102444800.0
    assert client.renew_at(_element(f"<wsnt:RenewResponse>{expires}</wsnt:RenewResponse>")) == 150


async def test_untrusted_https_certificate_is_rejected_before_soap(tmp_path):
    calls = []

    async def handler(request):
        calls.append(request.path)
        return _soap(_PROPERTIES)

    app = web.Application()
    app.router.add_post("/events", handler)
    cert, key = ensure_device_certificate(tmp_path, "00:00:5E:00:53:01", "127.0.0.1")
    server = TestServer(app, scheme="https")
    await server.start_server(ssl=build_server_ssl_context(cert, key))
    try:
        async with ClientSession() as session:
            client = ev._Client(session, "fixture", "fixture-password")
            with pytest.raises(ClientConnectorCertificateError):
                await client.call(ev._Endpoint(server.make_url("/events")), "GetEventProperties")
    finally:
        await server.close()
    assert not calls


async def test_bridge_initial_unknown_empty_pull_and_cancel():
    calls = []
    states = []
    notified = asyncio.Event()

    async def respond(op, request, header, body):
        calls.append(op)
        if op == "GetEventProperties":
            return _soap(_PROPERTIES)
        if op == "CreatePullPointSubscription":
            return _soap(_subscription("?sub=fixture", version="old"))
        assert request.path_qs == "/events?sub=fixture"
        assert header.find("old:Action", _NS) is not None
        if op == "PullMessages":
            if calls.count(op) == 1:
                return _pull()
            return _pull(_notice() + _notice(value="false"))
        return _soap(f"<tev:{op}Response/>")

    async def state(value, ts):
        states.append(value)
        if value is False:
            notified.set()

    async with _device(respond) as device:
        task = asyncio.create_task(ev.listen_motion(str(device.make_url("/events")), state))
        try:
            await asyncio.wait_for(notified.wait(), 3)
        finally:
            await _stop(task)
    assert calls == ["GetEventProperties", "CreatePullPointSubscription", "SetSynchronizationPoint",
                     "PullMessages", "PullMessages", "Unsubscribe"]
    assert states == [None, True, False, None]


async def test_bridge_malformed_properties_and_undeclared_topic_prefix():
    """Scrypted's ONVIF Rebroadcast mismatches a TopicSet tag and never declares tns1."""
    calls = []
    states = []
    notified = asyncio.Event()
    xmlns = " ".join(f'xmlns:{name}="{uri}"' for name, uri in _NS.items() if name != "tns1")
    detector = "tns1:RuleEngine/ObjectDetector/ObjectDetection"
    cell = "tns1:RuleEngine/CellMotionDetector/Motion"
    pulls = [
        _notice(detector, field="IsMotion"),
        _notice("acme:VideoSource/MotionAlarm", "false") + _notice(cell) + _notice(),
        _notice(cell, "true") + _notice(value="false"),
    ]

    def reply(body):
        return web.Response(body=f"<s:Envelope {xmlns}><s:Body>{body}</s:Body></s:Envelope>".encode(),
                            content_type="application/soap+xml")

    async def respond(op, request, header, body):
        calls.append(op)
        if op == "GetEventProperties":
            return reply("<tev:GetEventPropertiesResponse><tev:TopicSet><tt:RuleEngine><tt:ObjectDetector>"
                         "<tt:ObjectDetection wstop:topic='true'/></tt:ObjectDetection></tt:RuleEngine>"
                         "</tev:TopicSet></tev:GetEventPropertiesResponse>")
        if op == "CreatePullPointSubscription":
            return reply(_subscription("?sub=fixture", version="old"))
        if op == "PullMessages":
            count = calls.count(op)
            return reply(f"<tev:PullMessagesResponse>{pulls[count - 1] if count <= len(pulls) else ''}</tev:PullMessagesResponse>")
        return reply(f"<tev:{op}Response/>")

    async def state(value, ts):
        states.append(value)
        if value is False:
            notified.set()

    async with _device(respond) as device:
        task = asyncio.create_task(ev.listen_motion(str(device.make_url("/events")), state))
        try:
            await asyncio.wait_for(notified.wait(), 3)
        finally:
            await _stop(task)
    assert calls[:6] == ["GetEventProperties", "CreatePullPointSubscription", "SetSynchronizationPoint",
                         "PullMessages", "PullMessages", "PullMessages"]
    # The preferred camera-wide alarm is selected once and the rule detector is ignored after it.
    assert states == [None, True, False, None]


@pytest.mark.parametrize("events_digest", [False, True], ids=["ws-security", "http-digest"])
async def test_pullpoint_on_another_port_negotiates_its_own_credentials(events_digest):
    calls = []
    notified = asyncio.Event()

    def require_digest(request, realm):
        auth = request.headers.get("Authorization")
        if not auth:
            challenge = f'Digest realm="{realm}", nonce="{realm}-nonce", algorithm=SHA-256, qop="auth"'
            return web.Response(status=401, headers={"WWW-Authenticate": challenge})
        assert auth.startswith("Digest ") and f'realm="{realm}"' in auth

    async def events(op, request, header, body):
        if events_digest:
            if (challenge := require_digest(request, "events")) is not None:
                return challenge
        else:
            assert header.find(f"{{{ev._SEC}}}Security") is not None
        if op == "GetEventProperties":
            response = _soap(_PROPERTIES)
        else:
            assert op == "CreatePullPointSubscription"
            assert request.cookies["events_session"] == "fixture"
            response = _soap(_subscription(str(point.make_url("/pull").with_host("localhost"))))
        response.set_cookie("events_session", "fixture")
        return response

    async def pullpoint(op, request, header, body):
        assert request.path == "/pull" and "events_session" not in request.cookies
        assert header.find(f"{{{ev._SEC}}}Security") is None
        calls.append((op, "Authorization" in request.headers))
        if (challenge := require_digest(request, "pullpoint")) is not None:
            return challenge
        return _pull(_notice(stamp=_CLOCK)) if op == "PullMessages" else _soap(f"<tev:{op}Response/>")

    async def state(value, stamp):
        if value is True:
            notified.set()

    async with _device(pullpoint) as point, _device(events) as service:
        url = service.make_url("/events").with_host("localhost")
        task = asyncio.create_task(ev.listen_motion(str(url), state, username="fixture", password="sample"))
        try:
            await asyncio.wait_for(notified.wait(), 3)
        finally:
            await _stop(task)
    assert calls == [(op, authenticated) for op in ("SetSynchronizationPoint", "PullMessages", "Unsubscribe")
                     for authenticated in (False, True)]


@pytest.mark.parametrize(("separate_port", "status", "fault_code", "expect_token"), [
    pytest.param(True, 401, "", False, id="plain-401"),
    pytest.param(True, 403, "", False, id="plain-403"),
    pytest.param(True, 401, "ter:NotAuthorized", True, id="onvif-fault"),
    pytest.param(True, 500, "wsse:FailedAuthentication", True, id="ws-security-fault"),
    pytest.param(True, 403, "cam:NotAuthorized", False, id="other-namespace"),
    pytest.param(False, 401, "", True, id="same-origin-401"),
    pytest.param(False, 403, "", True, id="same-origin-403"),
])
async def test_pullpoint_username_token_challenge(separate_port, status, fault_code, expect_token):
    calls = []
    finished = asyncio.Event()

    async def respond(op, req, header, body):
        if op == "GetEventProperties":
            return _soap(_PROPERTIES)
        if op == "CreatePullPointSubscription":
            return _soap(_subscription(str(point.make_url("/pull")) if separate_port else "/pull"))
        assert req.url.port == (point.port if separate_port else service.port)
        token = header.find(f".//{{{ev._SEC}}}UsernameToken") is not None
        assert "Authorization" not in req.headers
        calls.append((op, token))
        if op == "PullMessages":
            if token:
                return _pull(_notice(stamp=_CLOCK))
            if not fault_code:
                return web.Response(status=status)
            fault = _soap(f'<s:Fault xmlns:ter="http://www.onvif.org/ver10/error" xmlns:wsse="{ev._SEC}">'
                          f"<s:Code><s:Value>s:Sender</s:Value><s:Subcode><s:Value>{fault_code}</s:Value>"
                          '</s:Subcode></s:Code><s:Reason><s:Text xml:lang="en">Access denied</s:Text></s:Reason></s:Fault>')
            fault.set_status(status)
            return fault
        if op == "Unsubscribe" and not expect_token:
            finished.set()
        return _soap(f"<tev:{op}Response/>")

    async def state(value, stamp):
        if value is True:
            finished.set()

    async with _device(respond) as service, _device(respond) as point:
        async def resolve(session):
            return service.make_url("/events")

        task = asyncio.create_task(ev.listen_motion(resolve, state, username="fixture", password="sample"))
        try:
            await asyncio.wait_for(finished.wait(), 3)
        finally:
            await _stop(task)
    expected = [("SetSynchronizationPoint", False), ("PullMessages", False)]
    if expect_token:
        expected.append(("PullMessages", True))
    assert calls == [*expected, ("Unsubscribe", expect_token)]


async def test_renew_camera_clock_username_digest_and_reference_parameters():
    password = "local-test-password<&>"
    nonces = []
    seen_renew = asyncio.Event()
    calls = []
    path = "/subscription?sid=t%2Ftest&k=a%3Ab"

    async def respond(op, request, header, body):
        calls.append(op)
        assert request.headers.get("Authorization") is None
        wsse = header.find(f"{{{ev._SEC}}}Security")[0]
        assert wsse.findtext(f"{{{ev._SEC}}}Username") == "fixture<&>"
        nonce = base64.b64decode(wsse.findtext(f"{{{ev._SEC}}}Nonce"), validate=True)
        created = wsse.findtext(f"{{{ev._UTIL}}}Created")
        digest = hashlib.sha1(nonce + created.encode() + password.encode(), usedforsecurity=False).digest()
        assert wsse.findtext(f"{{{ev._SEC}}}Password") == base64.b64encode(digest).decode()
        assert nonce not in nonces
        nonces.append(nonce)
        if op == "GetEventProperties":
            return _soap(_PROPERTIES)
        if op == "CreatePullPointSubscription":
            refs = ('<a:ReferenceParameters xmlns:profile="urn:example:profiles"><cam:Subscription cam:index="2">'
                    "<cam:Key>profile:front</cam:Key></cam:Subscription></a:ReferenceParameters>")
            return _soap(_subscription(path, expires="2040-02-03T04:05:06.350Z", refs=refs))
        assert request.raw_path == path
        assert created.startswith("2040-02-03T04:05:")
        param = header.find("cam:Subscription", _NS)
        assert param is not None and param.get(f"{{{ev.WSA}}}IsReferenceParameter") == "true"
        assert param.get(f"{{{_VENDOR}}}index") == "2" and param.findtext("cam:Key", namespaces=_NS) == "profile:front"
        assert b'xmlns:profile="urn:example:profiles"' in await request.read()
        if op == "Renew":
            seen_renew.set()
            assert body.findtext("wsnt:TerminationTime", namespaces=_NS).startswith("PT")
            return _soap("<wsnt:RenewResponse><wsnt:TerminationTime>2040-02-03T04:10:06Z</wsnt:TerminationTime></wsnt:RenewResponse>")
        if op == "PullMessages":
            assert body.findtext("tev:MessageLimit", namespaces=_NS) == "32"
            return _pull()
        return _soap(f"<{'wsnt' if op == 'Unsubscribe' else 'tev'}:{op}Response/>")

    async def state(value, stamp):
        assert value is None and stamp is None

    async with _device(respond) as device:
        task = asyncio.create_task(ev.listen_motion(str(device.make_url("/events")), state,
                                                    username="fixture<&>", password=password))
        try:
            await asyncio.wait_for(seen_renew.wait(), 3)
        finally:
            await _stop(task)
    assert calls.count("CreatePullPointSubscription") == calls.count("Renew") == calls.count("Unsubscribe") == 1


@pytest.mark.parametrize("delayed_deletion", [False, True])
async def test_failure_falls_back_and_new_subscription_can_initialize(delayed_deletion):
    states = []
    calls = []
    restored = asyncio.Event()

    async def respond(op, req, header, body):
        calls.append(op)
        created = calls.count("CreatePullPointSubscription")
        if op == "GetEventProperties":
            return _soap(_PROPERTIES)
        if op == "CreatePullPointSubscription":
            return _soap(_subscription(f"/events?sub={created}"))
        if op == "SetSynchronizationPoint":
            return web.Response(status=405)
        assert req.query["sub"] == str(created)
        if op == "PullMessages":
            if calls.count(op) == 2:
                return web.Response(status=503)
            notice = _notice(value="true" if created == 1 else "false", op="Initialized",
                             source="front", field="IsMotion", stamp=_CLOCK)
            if created == 1 and delayed_deletion:
                notice += _notice(op="Deleted", stamp="2040-02-03T04:05:05Z")
            return _pull(notice)
        return _soap("<wsnt:UnsubscribeResponse/>")

    async def state(value, stamp):
        states.append((value, stamp is None))
        if value is False:
            restored.set()

    async with _device(respond) as device:
        task = asyncio.create_task(ev.listen_motion(str(device.make_url("/events")), state, source_token="front"))
        try:
            await asyncio.wait_for(restored.wait(), 4)
        finally:
            await _stop(task)
    before_loss = [(None, True), (True, False)]
    if delayed_deletion:
        before_loss.append((None, False))
    assert states == before_loss + [(None, True), (False, False), (None, True)]
    assert calls.count("GetEventProperties") == calls.count("CreatePullPointSubscription") == calls.count("Unsubscribe") == 2


async def test_cancelling_in_flight_pull_releases_subscription():
    waiting = asyncio.Event()
    unsubscribed = asyncio.Event()
    calls = []

    async def respond(op, request, header, body):
        calls.append(op)
        if op == "GetEventProperties":
            return _soap(_PROPERTIES)
        if op == "CreatePullPointSubscription":
            return _soap(_subscription("/allocated"))
        assert request.path == "/allocated"
        if op == "SetSynchronizationPoint":
            reply = _soap("<s:Fault><s:Code><s:Value>s:Sender</s:Value><s:Subcode>"
                          "<s:Value>tev:ActionNotSupported</s:Value></s:Subcode></s:Code></s:Fault>")
            reply.set_status(500)
            return reply
        if op == "PullMessages":
            waiting.set()
            await asyncio.wait_for(unsubscribed.wait(), 2)
            return _pull()
        assert op == "Unsubscribe"
        unsubscribed.set()
        return _soap("<wsnt:UnsubscribeResponse/>")

    async def unknown(value, stamp):
        assert value is None and stamp is None

    async with _device(respond) as device:
        task = asyncio.create_task(ev.listen_motion(str(device.make_url("/events")), unknown))
        try:
            await asyncio.wait_for(waiting.wait(), 2)
        finally:
            await _stop(task)
    assert unsubscribed.is_set()
    assert calls.count("Unsubscribe") == 1


@pytest.mark.parametrize("case", ["no_motion", "auth", "referral", "redirect", "fault", "dtd", "deep", "large", "encoding"])
async def test_unavailable_device_never_sends_a_motion_event_or_follows_a_referral(case, monkeypatch, caplog):
    states = []
    calls = []
    rejected = asyncio.Event()
    forwarded = []
    password = "fictional-test-secret"
    monkeypatch.setattr(ev, "_MAX_XML", 8192)

    async def destination(req):
        forwarded.append(req.path)
        return web.Response()

    async def respond(op, request, header, body):
        calls.append(op)
        if case == "referral" and op == "GetEventProperties":
            return _soap(_PROPERTIES)
        rejected.set()
        if case == "referral":
            return _soap(_subscription(str(other.make_url("/untrusted").with_host("localhost"))))
        if case == "redirect":
            return web.Response(status=307, headers={"Location": str(other.make_url("/untrusted"))})
        if case == "auth":
            return web.Response(status=401, headers={"WWW-Authenticate": 'Basic realm="fixture"'}, text=password)
        if case == "no_motion":
            return _soap("<tev:GetEventPropertiesResponse><tev:TopicSet><tt:VideoSource/>"
                         "</tev:TopicSet></tev:GetEventPropertiesResponse>")
        if case == "fault":
            return _soap("<s:Fault><s:Reason><s:Text>fictional-test-secret</s:Text></s:Reason></s:Fault>")
        if case == "dtd":
            return web.Response(body=b"<!DOCTYPE test><test/>")
        if case == "deep":
            return _soap("<x>" * 70 + "</x>" * 70)
        if case == "encoding":
            return web.Response(body=b'<?xml version="1.0" encoding="not-a-real-encoding"?><test/>')
        return web.Response(body=b" " * (ev._MAX_XML + 1))

    async def state(value, stamp):
        states.append(value)

    other_app = web.Application()
    other_app.router.add_route("*", "/{path:.*}", destination)
    with caplog.at_level("DEBUG", logger=ev.__name__):
        async with TestServer(other_app) as other, _device(respond) as device:
            task = asyncio.create_task(ev.listen_motion(str(device.make_url("/events")), state,
                                                        username="fixture", password=password))
            try:
                await asyncio.wait_for(rejected.wait(), 2)
                async with asyncio.timeout(2):
                    while not any(r.name == ev.__name__ for r in caplog.records):
                        await asyncio.sleep(0.01)
            finally:
                await _stop(task)
    assert states == [None]
    assert calls == (["GetEventProperties", "CreatePullPointSubscription"] if case == "referral" else ["GetEventProperties"])
    assert not forwarded
    assert password not in caplog.text


@pytest.mark.parametrize("same_pull", [False, True])
async def test_independent_motion_properties_cannot_end_the_paired_input(same_pull):
    calls, states, statuses = [], [], []
    front = _notice(source="front")
    rule_off = _notice("tns1:RuleEngine/CellMotionDetector/Motion", "false", source="front", field="IsMotion")
    rear_idle = _notice(value="false", source="rear", op="Initialized")

    async def reply(op, req, header, body):
        calls.append(op)
        if op == "GetEventProperties":
            return _soap(_PROPERTIES)
        if op == "CreatePullPointSubscription":
            return _soap(_subscription("/events?sub=1"))
        if op == "PullMessages":
            if same_pull:
                return _pull(front + rule_off + rear_idle)
            return _pull(front + rule_off if calls.count(op) == 1 else rear_idle)
        return _soap(f"<tev:{op}Response/>")

    async def state(value, _stamp):
        states.append(value)

    async with _device(reply) as device:
        await asyncio.wait_for(ev.listen_motion(str(device.make_url("/events")), state, on_status=statuses.append), 3)
    assert statuses[-1] == "ambiguous-source"
    assert states == ([None, None] if same_pull else [None, True, None])
    assert calls[-1] == "Unsubscribe"


@pytest.mark.parametrize("skew", [-30, 30])
async def test_camera_clock_and_lease_from_pull(skew, monkeypatch):
    calls, observed = [], []
    timeouts = []
    third_pull = asyncio.Event()
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(ev, "time", SimpleNamespace(time=lambda: 100.0, monotonic=loop.time))

    def utc(seconds):
        return _utc(seconds + skew)

    async def reply(op, request, header, body):
        calls.append(op)
        if op == "GetEventProperties":
            return _soap(_PROPERTIES)
        if op == "CreatePullPointSubscription":
            return _soap(_subscription("/sub", expires=utc(100.35), current=utc(100)))
        if op == "PullMessages":
            n = calls.count(op)
            timeouts.append(body.findtext("tev:Timeout", namespaces=_NS))
            if n == 3:
                third_pull.set()
            notices = ""
            if n == 1:
                notices = _notice(stamp=utc(94)) + _notice(value="false", stamp=utc(97))
            if n == 2:
                notices = _notice(value="unknown", stamp=utc(100))
            return _soap(f"<tev:PullMessagesResponse><tev:CurrentTime>{utc(100)}</tev:CurrentTime>"
                         f"<tev:TerminationTime>{utc(220)}</tev:TerminationTime>{notices}</tev:PullMessagesResponse>")
        if op == "Renew":
            return web.Response(status=405)
        return _soap(f"<tev:{op}Response/>")

    async def observe(state, stamp):
        observed.append((state, stamp))

    async with _device(reply) as device:
        task = asyncio.create_task(ev.listen_motion(str(device.make_url("/events")), observe))
        try:
            await asyncio.wait_for(third_pull.wait(), 3)
        finally:
            await _stop(task)
    assert [state for state, _ in observed] == [None, True, False, None]
    assert [t for _, t in observed[1:3]] == pytest.approx([94_000, 97_000], abs=5)
    assert "Renew" not in calls
    assert 0 < float(timeouts[0][2:-1]) <= 0.35
    assert timeouts[1:] == ["PT8S", "PT8S"]


@pytest.fixture
async def uncalibrated_camera(tmp_path, monkeypatch):
    mac = "00005E005301"
    cfg = Config(state_dir=tmp_path)
    cfg.aiport.camera_motion_events = "auto"
    cfg.resolve_defaults()
    now = 100
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(ev, "time", SimpleNamespace(time=lambda: now, monotonic=loop.time))
    monkeypatch.setattr(ev, "_MIN_POLL_S", 0)
    monkeypatch.setattr(aiport, "time", SimpleNamespace(time=lambda: now, monotonic=lambda: now))
    svc = aiport.AiPortService(cfg, expected_fingerprint="0" * 64)
    cam = aiport.PairedCameraState(mac, "rtsp://192.0.2.10/test")
    cam.tracker = SmartDetectTracker(mac, svc.snapshots)
    cam.motion_video = MotionVideoBuffer()
    cam.motion_uses_relay_clock = True
    svc._cameras[mac] = cam
    pulls = asyncio.Queue()

    async def reply(op, request, header, body):
        if op == "GetEventProperties":
            return _soap(_PROPERTIES)
        if op == "CreatePullPointSubscription":
            return _soap(_subscription("/sub", current=None))
        if op == "PullMessages":
            response = loop.create_future()
            pulls.put_nowait(response)
            notices = await response
            return _pull(notices) if notices is not None else web.Response(status=503)
        return _soap(f"<tev:{op}Response/>")

    async with _device(reply) as device:
        cfg.aiport.onvif_motion_sources[mac] = OnvifMotionSource(str(device.make_url("/events")))
        svc._start_motion_listener(cam)
        pending = await asyncio.wait_for(pulls.get(), 2)

        async def receive(second, notices):
            nonlocal pending, now
            now = second
            pending.set_result(notices)
            pending = await asyncio.wait_for(pulls.get(), 3)
            queued_level = cam.current_motion_level
            await svc._apply_motion_edges(cam, wall_ms=now * 1000, stream_ms=(now - 90) * 1000,
                                          clock_epoch=cam, frame_mono_ms=now * 1000, read_mono_ms=now * 1000)
            return queued_level

        try:
            yield cam, receive
        finally:
            pending.set_result("")
            await svc._stop_motion_listener(cam)


async def test_old_stamped_clear_without_current_time_keeps_alarm_active(uncalibrated_camera):
    cam, receive = uncalibrated_camera
    for now, stamp, value, expected in [(100, 100, "true", True), (101, 30, "false", True),
                                        (102, 300, "false", True), (103, 103, "false", False)]:
        assert await receive(now, _notice(value=value, stamp=_utc(stamp))) is expected
        assert cam.tracker.camera_motion is expected


@pytest.mark.parametrize("deletion_stamp", [None, 110, 115, 20, 99],
                         ids=["reconnect", "deleted", "future-deletion", "old-clock-deletion", "before-undated-level"])
async def test_pre_loss_level_cannot_rearm_a_saved_alarm(uncalibrated_camera, deletion_stamp):
    cam, receive = uncalibrated_camera
    await receive(100, _notice(value="true", stamp=""))
    await receive(101, _notice(value="false", stamp=""))
    assert cam.waiting_for_motion

    loss_message = None if deletion_stamp is None else _notice(op="Deleted", stamp=_utc(deletion_stamp))
    assert await receive(110, loss_message) is None
    assert cam.motion_subscription == "subscribed" and not cam.waiting_for_motion
    # This stamped OFF is newer than the last good level but older than the loss.
    assert await receive(111, _notice(value="false", stamp=_utc(109))) is None
    assert cam.tracker.camera_motion is None and not cam.waiting_for_motion
    assert await receive(112, _notice(value="true", stamp=_utc(112))) is True
    assert cam.tracker.camera_motion is True
    await receive(113, _notice(value="false", stamp=_utc(113)))
    assert cam.waiting_for_motion


async def test_delayed_pull_keeps_level_newer_than_a_dated_deletion(uncalibrated_camera):
    cam, receive = uncalibrated_camera
    await receive(100, _notice(value="true", stamp=_utc(100)))
    notices = _notice(op="Deleted", stamp=_utc(108)) + _notice(op="Initialized", value="false", stamp=_utc(109))
    assert await receive(110, notices) is False
    assert cam.waiting_for_motion


async def test_old_on_after_deletion_cannot_select_an_unproven_camera(uncalibrated_camera):
    cam, receive = uncalibrated_camera
    await receive(110, _notice(op="Deleted", stamp=_utc(110)))
    assert await receive(111, _notice(value="true", stamp=_utc(109))) is None
    assert not cam.camera_motion_selected
    assert await receive(112, _notice(value="true", stamp=_utc(112))) is True
    assert cam.camera_motion_selected


@pytest.mark.parametrize(("duplicate_stamp", "expected"), [(95, None), (105, False)], ids=["rejected", "accepted"])
async def test_deletion_uses_last_accepted_idle_level(uncalibrated_camera, duplicate_stamp, expected):
    cam, receive = uncalibrated_camera
    await receive(100, _notice(value="true", stamp=""))
    await receive(101, _notice(value="false", stamp=""))
    await receive(107, _notice(value="false", stamp=_utc(duplicate_stamp)))
    assert cam.waiting_for_motion

    # Only an accepted dated OFF makes the camera's deletion time comparable.
    assert await receive(110, _notice(op="Deleted", stamp=_utc(98))) is expected
    assert cam.tracker.camera_motion is expected
    assert cam.waiting_for_motion == (expected is False)
    assert await receive(111, _notice(value="false", stamp=_utc(99))) is expected
    assert await receive(112, _notice(value="true", stamp="")) is True

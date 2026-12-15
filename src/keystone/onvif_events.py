"""Read camera motion properties from a paired camera’s ONVIF Events service."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
import secrets
import time
import uuid
from collections.abc import Awaitable, Callable, Iterator
from contextlib import AsyncExitStack, suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from urllib.parse import urlsplit
from xml.dom import Node
from xml.dom.expatbuilder import ExpatBuilderNS
from xml.dom.minidom import Element
from xml.parsers.expat import ExpatError
from xml.sax.saxutils import escape

import aiohttp
from yarl import URL

LOG = logging.getLogger(__name__)
SOAP = "http://www.w3.org/2003/05/soap-envelope"
DEVICE = "http://www.onvif.org/ver10/device/wsdl"
MEDIA = "http://www.onvif.org/ver10/media/wsdl"
EVENTS = "http://www.onvif.org/ver10/events/wsdl"
SCHEMA = "http://www.onvif.org/ver10/schema"
TOPICS = "http://www.onvif.org/ver10/topics"
WSTOP = "http://docs.oasis-open.org/wsn/t-1"
WSNT = "http://docs.oasis-open.org/wsn/b-2"
WSA = "http://www.w3.org/2005/08/addressing"
WSA04 = "http://schemas.xmlsoap.org/ws/2004/08/addressing"
_OASIS = "http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-"
_SEC = _OASIS + "wssecurity-secext-1.0.xsd"
_UTIL = _OASIS + "wssecurity-utility-1.0.xsd"
_PASSWORD_DIGEST = _OASIS + "username-token-profile-1.0#PasswordDigest"
_NONCE_ENCODING = _OASIS + "soap-message-security-1.0#Base64Binary"
_AUTH_FAULTS = {"NotAuthorized": "http://www.onvif.org/ver10/error", "FailedAuthentication": _SEC}
_ACTIONS = {
    name: f"{EVENTS}/EventPortType/{name}Request" for name in ("GetEventProperties", "CreatePullPointSubscription")
} | {
    name: f"{EVENTS}/PullPointSubscription/{name}Request" for name in ("SetSynchronizationPoint", "PullMessages")
} | {
    name: f"http://docs.oasis-open.org/wsn/bw-2/SubscriptionManager/{name}Request" for name in ("Renew", "Unsubscribe")
}
_READ_SERVICES = {
    "GetNetworkInterfaces": DEVICE, "GetServices": DEVICE, "GetCapabilities": DEVICE,
    "GetVideoSources": MEDIA,
}
_ACTIONS.update({name: f"{ns}/{name}" for name, ns in _READ_SERVICES.items()})
_MOTION = ("VideoSource/MotionAlarm", "RuleEngine/CellMotionDetector/Motion")
_SOURCE_FIELDS = {"Source", "SourceToken", "VideoSource", "VideoSourceToken", "VideoSourceConfigurationToken", "Channel"}
_BOOL = {"true": True, "1": True, "false": False, "0": False}
_LEASE_S = 120
_PULL_S = 8  # Some cameras close an idle PullMessages connection after ten seconds.
_MAX_XML = 512 * 1024
_MAX_REFERENCE_HEADERS = 32 * 1024
_MIN_POLL_S = 0.25
_MAX_BACKOFF_S = 60
MAX_NOTIFICATION_AGE_MS = 60_000


class _ProtocolError(ValueError):
    """Only static descriptions and HTTP status codes belong in these messages."""


class _AuthenticationRequired(_ProtocolError):
    pass


class _DigestRequired(_ProtocolError):
    pass


class _UnsupportedAction(_ProtocolError):
    pass


class _MalformedReply(_ProtocolError):
    pass


class _SoapBuilder(ExpatBuilderNS):
    """SOAP forbids DTDs. Reject them before Expat processes any declarations."""

    _depth = 0

    def start_doctype_decl_handler(self, *_):
        raise _ProtocolError("DTD in SOAP response")

    def start_element_handler(self, name, attributes):
        self._depth += 1
        if self._depth > 64:
            raise _ProtocolError("Excessive SOAP nesting")
        super().start_element_handler(name, attributes)

    def end_element_handler(self, name):
        super().end_element_handler(name)
        self._depth -= 1


def _children(node: Element | None, name: str, *namespaces: str | None) -> Iterator[Element]:
    if node is not None:
        for child in node.childNodes:
            if child.nodeType == Node.ELEMENT_NODE and child.localName == name and child.namespaceURI in namespaces:
                yield child


def _child(node: Element | None, name: str, *namespaces: str) -> Element | None:
    return next(_children(node, name, *namespaces), None)


def _text(node: Element | None) -> str:
    if node is None:
        return ""
    return "".join(c.data for c in node.childNodes if c.nodeType in (Node.TEXT_NODE, Node.CDATA_SECTION_NODE)).strip()


def _bindings(node: Element) -> dict[str, str]:
    """Namespace declarations in scope, including prefixes used only inside QName values."""
    bindings = {}
    while node.nodeType == Node.ELEMENT_NODE:
        for key, value in node.attributes.items():
            if key == "xmlns" or key.startswith("xmlns:"):
                bindings.setdefault(key, value)
        node = node.parentNode
    return bindings


def _has_auth_fault_code(fault: Element) -> bool:
    code = _child(fault, "Code", SOAP)
    while code is not None:
        value = _child(code, "Value", SOAP)
        if value is not None:
            prefix, _, name = _text(value).rpartition(":")
            binding = "xmlns:" + prefix if prefix else "xmlns"
            if name in _AUTH_FAULTS and _bindings(value).get(binding) == _AUTH_FAULTS[name]:
                return True
        code = _child(code, "Subcode", SOAP)
    return False


def _advertised(response: Element) -> set[str]:
    # Some bridges use the schema namespace inside their Events-namespace TopicSet.
    topic_set = _child(response, "TopicSet", WSTOP, EVENTS)
    if topic_set is None:
        return set()
    found = set()
    for topic in _MOTION:
        nodes = [topic_set]
        for part in topic.split("/"):
            nodes = [child for node in nodes for child in _children(node, part, TOPICS, SCHEMA, None)]
        if any(node.getAttributeNS(WSTOP, "topic") not in ("false", "0") for node in nodes):
            found.add(topic)
    return found


def _datetime(text: str) -> datetime | None:
    if not text or "T" not in text:
        return None
    try:
        dt = datetime.fromisoformat(text)
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    except ValueError:
        return None


type _PropertyKey = tuple[tuple[str, str, str], ...]


def _notifications(
    response: Element, selected_topic: str, source_token: str,
) -> Iterator[tuple[_PropertyKey | None, bool | None, int | None]]:
    for notification in _children(response, "NotificationMessage", WSNT):
        topic = _child(notification, "Topic", WSNT)
        if topic is None:
            continue
        parts = _text(topic).split("/")
        names = [p.rpartition(":") for p in parts]
        if "/".join(local for _, _, local in names) != selected_topic:
            continue
        bindings = _bindings(topic)
        if not names[0][1] and bindings.get("xmlns") not in (None, "", TOPICS, SCHEMA, WSNT, EVENTS):
            continue
        # Some bridges use the conventional ONVIF topic prefix without declaring it.
        if any(colon and bindings.get("xmlns:" + prefix, TOPICS if prefix == "tns1" else None) not in (TOPICS, SCHEMA)
               for prefix, colon, _ in names):
            continue
        msg = _child(_child(notification, "Message", WSNT), "Message", SCHEMA)
        if msg is None:
            continue
        identity = tuple(sorted(
            (part, item.getAttribute("Name"), item.getAttribute("Value"))
            for part in ("Source", "Key") for contents in _children(msg, part, SCHEMA)
            for item in _children(contents, "SimpleItem", SCHEMA)
        ))
        if source_token and not any(
            part == "Source" and name in _SOURCE_FIELDS and value == source_token
            for part, name, value in identity
        ):
            continue
        if any(_child(contents, "ElementItem", SCHEMA) is not None
               for part in ("Source", "Key") for contents in _children(msg, part, SCHEMA)):
            identity = None  # This property's key cannot be compared using SimpleItems.
        occurred = _datetime(msg.getAttribute("UtcTime"))
        stamp = (occurred - datetime(1970, 1, 1, tzinfo=UTC)) // timedelta(milliseconds=1) if occurred else None
        operation = msg.getAttribute("PropertyOperation")
        if operation == "Deleted":
            yield identity, None, stamp
        elif operation in ("", "Initialized", "Changed"):
            states = {
                _BOOL.get(item.getAttribute("Value").strip().lower())
                for data in _children(msg, "Data", SCHEMA) for item in _children(data, "SimpleItem", SCHEMA)
                if item.getAttribute("Name").lower() in ("state", "ismotion")
            }
            yield identity, states.pop() if len(states) == 1 else None, stamp


def onvif_endpoint_url(value: str, base: URL | None = None, *, allow_port_change: bool = False) -> URL:
    """Validate an HTTP(S) endpoint, keeping references on the base origin by default."""
    try:
        if not isinstance(value, str) or not value or "\\" in value or any(c.isspace() or ord(c) < 32 for c in value):
            raise ValueError
        if "@" in urlsplit(value).netloc:
            raise ValueError
        # An endpoint reference can carry a signed, already percent-encoded query.
        url = URL(value, encoded=value.isascii())
        url = base.join(url) if base is not None else url
        if url.scheme not in ("http", "https") or not url.host or url.raw_user is not None or url.raw_password is not None:
            raise ValueError
        if url.port == 0 or url.fragment:
            raise ValueError
        if base is not None and (
            (url.scheme, url.host) != (base.scheme, base.host) or (not allow_port_change and url.port != base.port)
        ):
            raise ValueError
        return url
    except ValueError:
        raise _ProtocolError("Invalid or cross-origin ONVIF endpoint") from None


@dataclass(frozen=True)
class _Endpoint:
    url: URL
    addressing: str = WSA
    parameters: str = ""

    @classmethod
    def subscription(cls, response: Element, base: URL) -> _Endpoint:
        ref = _child(response, "SubscriptionReference", EVENTS)
        address = _child(ref, "Address", WSA, WSA04)
        if address is None:
            raise _ProtocolError("Missing subscription address")
        url = onvif_endpoint_url(_text(address), base, allow_port_change=True)
        version = address.namespaceURI
        headers = []
        header_bytes = 0
        for container in _children(ref, "ReferenceParameters", version):
            for param in container.childNodes:
                if param.nodeType != Node.ELEMENT_NODE:
                    continue
                if (param.namespaceURI == SOAP or (param.namespaceURI == _SEC and param.localName == "Security")
                        or (param.namespaceURI in (WSA, WSA04)
                            and param.localName in ("Action", "To", "MessageID", "ReplyTo", "FaultTo", "From", "RelatesTo"))):
                    raise _ProtocolError("Reserved SOAP header in reference parameters")
                copy = param.cloneNode(deep=True)
                scope = _bindings(param)
                for key, value in scope.items():
                    copy.setAttribute(key, value)
                if version == WSA:
                    prefix = "wsa"
                    while scope.get("xmlns:" + prefix, WSA) != WSA:
                        prefix += "_"
                    copy.setAttribute("xmlns:" + prefix, WSA)
                    copy.setAttributeNS(WSA, prefix + ":IsReferenceParameter", "true")
                xml = copy.toxml()
                header_bytes += len(xml.encode())
                if header_bytes > _MAX_REFERENCE_HEADERS:
                    raise _ProtocolError("Reference headers too large")
                headers.append(xml)
        return cls(url, version, "".join(headers))


class _Client:
    def __init__(
        self, session: aiohttp.ClientSession, username: str, password: str, *,
        challenge: bool = False, require_fault_for_wsse: bool = False,
    ):
        self.session = session
        self.username = username
        self.password = password
        self.require_fault_for_wsse = require_fault_for_wsse
        self.send_auth = bool(username) and not (challenge or require_fault_for_wsse)
        self.digest = (aiohttp.DigestAuthMiddleware(username, password, preemptive=False)
                       if username and ":" not in username else None)
        self.lease_expires: datetime | None = None
        self.clock_offset: float | None = None  # Device's UTC epoch minus our monotonic clock.

    def _camera_now(self) -> float:
        return time.time() if self.clock_offset is None else self.clock_offset + time.monotonic()

    def renew_at(self, reply: Element, previous: float | None = None) -> float:
        current = _datetime(_text(_child(reply, "CurrentTime", EVENTS, WSNT)))
        expires = _datetime(_text(_child(reply, "TerminationTime", EVENTS, WSNT)))
        now = time.monotonic()
        if current:
            self.clock_offset = current.timestamp() - now
        # An absolute termination time without a device clock cannot be compared with host UTC.
        if previous is not None and (expires is None or expires == self.lease_expires or self.clock_offset is None):
            return previous
        self.lease_expires = expires
        remaining = _LEASE_S
        if expires and self.clock_offset is not None:
            remaining = expires.timestamp() - (now + self.clock_offset)
        if remaining <= 0:
            raise _ProtocolError("Subscription expired")
        return now + remaining * 0.75

    def _security(self) -> str:
        if not self.send_auth:
            return ""
        nonce = secrets.token_bytes(16)
        created = datetime.fromtimestamp(self._camera_now(), UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        # SHA-1 is the defined UsernameToken PasswordDigest wire format.
        try:
            digest = hashlib.sha1(nonce + created.encode() + self.password.encode()).digest()
        except ValueError as exc:
            raise _ProtocolError("WS-Security PasswordDigest unavailable") from exc
        return (f'<wsse:Security s:mustUnderstand="true" xmlns:wsse="{_SEC}" xmlns:wsu="{_UTIL}">'
                f"<wsse:UsernameToken><wsse:Username>{escape(self.username)}</wsse:Username>"
                f'<wsse:Password Type="{_PASSWORD_DIGEST}">{base64.b64encode(digest).decode()}</wsse:Password>'
                f'<wsse:Nonce EncodingType="{_NONCE_ENCODING}">{base64.b64encode(nonce).decode()}</wsse:Nonce>'
                f"<wsu:Created>{created}</wsu:Created></wsse:UsernameToken></wsse:Security>")

    async def call(self, ep: _Endpoint, name: str, fields: str = "", *, timeout: float = 8) -> Element:
        try:
            return await self._request(ep, name, fields, timeout)
        except _DigestRequired:
            if not self.send_auth or not self.digest:
                raise
            self.send_auth = False
            return await self._request(ep, name, fields, timeout)
        except _AuthenticationRequired:
            if not self.username or self.send_auth:
                raise
            self.send_auth = True
            return await self._request(ep, name, fields, timeout)

    async def _request(self, ep: _Endpoint, name: str, fields: str, timeout: float) -> Element:
        action = _ACTIONS[name]
        manager = name in ("Renew", "Unsubscribe")
        namespace = _READ_SERVICES.get(name, WSNT if manager else EVENTS)
        anonymous = ep.addressing + ("/anonymous" if ep.addressing == WSA else "/role/anonymous")
        request = (f'<s:Envelope xmlns:s="{SOAP}" xmlns:a="{ep.addressing}" xmlns:tev="{EVENTS}" xmlns:wsnt="{WSNT}" xmlns:tds="{DEVICE}" xmlns:rpc="{namespace}">'
                   f'<s:Header><a:Action s:mustUnderstand="true">{action}</a:Action>'
                   f"<a:MessageID>urn:uuid:{uuid.uuid4()}</a:MessageID>"
                   f"<a:ReplyTo><a:Address>{anonymous}</a:Address></a:ReplyTo>"
                   f'<a:To s:mustUnderstand="true">{escape(str(ep.url))}</a:To>'
                   f"{ep.parameters}{self._security()}</s:Header>"
                   f"<s:Body><rpc:{name}>{fields}</rpc:{name}></s:Body></s:Envelope>")
        headers = {"Content-Type": f'application/soap+xml; charset=utf-8; action="{action}"', "Accept-Encoding": "identity"}
        async with self.session.post(ep.url, data=request.encode(), headers=headers, allow_redirects=False,
                                     timeout=aiohttp.ClientTimeout(total=timeout),
                                     middlewares=(self.digest,) if self.digest and not self.send_auth else ()) as resp:
            if resp.status == 401 and any(v.lower().startswith("digest ") for v in resp.headers.getall("WWW-Authenticate", [])):
                raise _DigestRequired(f"{name} requires HTTP Digest")
            denied = resp.status in (401, 403)
            if denied and not self.require_fault_for_wsse:
                raise _AuthenticationRequired(f"{name} HTTP {resp.status}")
            if name == "SetSynchronizationPoint" and resp.status in (404, 405, 501):
                raise _UnsupportedAction(name)
            if not denied and resp.status not in (200, 400, 500):
                raise _ProtocolError(f"{name} HTTP {resp.status}")
            xml = bytearray()
            async for chunk in resp.content.iter_chunked(16384):
                if len(xml) + len(chunk) > _MAX_XML:
                    raise _ProtocolError("SOAP response too large")
                xml.extend(chunk)
        try:
            envelope = _SoapBuilder().parseString(bytes(xml)).documentElement
        except (LookupError, ValueError, ExpatError) as exc:
            if denied:
                raise _ProtocolError(f"{name} HTTP {resp.status}") from None
            if isinstance(exc, ExpatError):
                # Only a well-formedness error is a malformed reply. A DTD, depth or encoding stays refused.
                raise _MalformedReply("Invalid SOAP XML") from exc
            raise _ProtocolError("Invalid SOAP XML") from exc
        if envelope.namespaceURI != SOAP or envelope.localName != "Envelope":
            raise _ProtocolError("Invalid SOAP envelope")
        body = _child(envelope, "Body", SOAP)
        namespaces = (WSNT, EVENTS) if manager else (namespace,)
        reply = _child(body, name + "Response", *namespaces)
        fault = _child(body, "Fault", SOAP)
        if fault:
            codes = {_text(value).rsplit(":", 1)[-1] for value in fault.getElementsByTagNameNS(SOAP, "Value")}
            reason = _text(_child(_child(fault, "Reason", SOAP), "Text", SOAP)).lower()
            if codes.intersection(_AUTH_FAULTS) and (not self.require_fault_for_wsse or _has_auth_fault_code(fault)):
                raise _AuthenticationRequired(f"{name} requires authentication")
            if denied:
                raise _ProtocolError(f"{name} HTTP {resp.status}")
            if name == "SetSynchronizationPoint" and (codes.intersection(("ActionNotSupported", "NotImplemented", "OptionalActionNotImplemented"))
                    or "not supported" in reason or "not implemented" in reason):
                raise _UnsupportedAction(name)
        if resp.status != 200 or reply is None or fault:
            raise _ProtocolError(f"{name} SOAP fault or missing response")
        return reply


def _camera_session() -> aiohttp.ClientSession:
    return aiohttp.ClientSession(auto_decompress=False, trust_env=False)


async def listen_motion(
    events_url: str | Callable[[aiohttp.ClientSession], Awaitable[URL]],
    on_state: Callable[[bool | None, int | None], Awaitable[bool | None]], *,
    username: str = "", password: str = "", source_token: str = "",
    on_status: Callable[[str], None] | None = None, resync: asyncio.Event | None = None,
) -> None:
    """Maintain one PullPoint until cancelled. An unknown level tells the consumer to use its fallback.

    The consumer can return False to reject a notification. Returning True or None accepts it.
    """
    await on_state(None, None)
    fixed = onvif_endpoint_url(events_url) if isinstance(events_url, str) else None
    failures = (aiohttp.ClientError, OSError, _ProtocolError)
    delay = 1
    async with _camera_session() as session:
        while True:
            client = _Client(session, username, password, challenge=callable(events_url))
            subscription = None
            cleanup = AsyncExitStack()
            invalidate_on_exit = False
            undated_level_received_ms = 0
            try:
                if on_status:
                    on_status("connecting" if fixed else "discovering")
                url = await events_url(session) if callable(events_url) else fixed
                assert url is not None
                service = _Endpoint(url)
                try:
                    topics = _advertised(await client.call(service, "GetEventProperties"))
                except _MalformedReply:
                    # Scrypted's ONVIF Rebroadcast sends a malformed TopicSet when it also lists
                    # object detection. Take the motion topic from its first notification instead.
                    topic = None
                else:
                    topic = next((name for name in _MOTION if name in topics), None)
                    if not topic:
                        raise _ProtocolError("No supported motion topic")
                property_key = None
                created = await client.call(service, "CreatePullPointSubscription",
                                            f"<tev:InitialTerminationTime>PT{_LEASE_S}S</tev:InitialTerminationTime>")
                subscription = _Endpoint.subscription(created, service.url)
                if subscription.url.port != service.url.port:
                    # A new HTTP origin gets its own cookies and Digest challenge.
                    pull_session = await cleanup.enter_async_context(_camera_session())
                    client = _Client(pull_session, username, password, require_fault_for_wsse=True)
                cleanup.push_async_callback(client.call, subscription, "Unsubscribe", timeout=2)
                renewal = client.renew_at(created)
                if resync is not None:
                    resync.clear()
                # Some cameras do not implement synchronization. Only a real notification establishes state.
                with suppress(_UnsupportedAction):
                    await client.call(subscription, "SetSynchronizationPoint")
                if on_status:
                    on_status("subscribed")
                while True:
                    if resync is not None and resync.is_set():
                        resync.clear()
                        with suppress(_UnsupportedAction):
                            await client.call(subscription, "SetSynchronizationPoint")
                    if time.monotonic() >= renewal:
                        renewed = await client.call(subscription, "Renew", f"<wsnt:TerminationTime>PT{_LEASE_S}S</wsnt:TerminationTime>")
                        renewal = client.renew_at(renewed)
                    wait = min(_PULL_S, max(0.1, renewal - time.monotonic()))
                    fields = f"<tev:Timeout>PT{wait:g}S</tev:Timeout><tev:MessageLimit>32</tev:MessageLimit>"
                    started = time.monotonic()
                    reply = await client.call(subscription, "PullMessages", fields, timeout=wait + 5)
                    renewal = client.renew_at(reply, renewal)
                    delay = 1
                    if topic is None:
                        topic = next((name for name in _MOTION if any(_notifications(reply, name, source_token))), None)
                    batch = list(_notifications(reply, topic, source_token)) if topic else []
                    # Each ONVIF property (topic, Source, Key) has its own state. Validate the
                    # whole pull before applying any edge to the one paired camera.
                    for key, _, _ in batch:
                        if key is None or (property_key is not None and key != property_key):
                            if on_status:
                                on_status("ambiguous-source")
                            await on_state(None, None)
                            invalidate_on_exit = False
                            return
                        property_key = key
                    # UtcTime belongs to the camera; receipt and media clocks belong to this host.
                    host_now = time.time()
                    host_now_ms = int(host_now * 1000)
                    offset_ms = round((host_now - client._camera_now()) * 1000) if client.clock_offset is not None else 0
                    for _, state, stamp in batch:
                        if stamp is not None and client.clock_offset is None:
                            plausible = 0 <= host_now_ms - stamp <= MAX_NOTIFICATION_AGE_MS
                            if state is not None and not plausible:
                                continue
                            if state is None and (not plausible or stamp < undated_level_received_ms):
                                # This camera time cannot place the removal after the known level.
                                stamp = None
                        # Delivery can be interrupted after the consumer has seen the level.
                        invalidate_on_exit = invalidate_on_exit or state is not None
                        host_stamp = stamp + offset_ms if stamp is not None else None
                        if await on_state(state, host_stamp) is False:
                            continue
                        invalidate_on_exit = state is not None
                        undated_level_received_ms = host_now_ms if state is not None and stamp is None else 0
                    # A few devices return immediately even when there is nothing to report.
                    await asyncio.sleep(max(0, _MIN_POLL_S - (time.monotonic() - started)))
            except failures as exc:
                # The consumer can reject a dated notification. Always release a lost PullPoint.
                invalidate_on_exit = subscription is not None
                if on_status:
                    on_status("retrying")
                reason = str(exc) if isinstance(exc, _ProtocolError) else type(exc).__name__
                LOG.debug("ONVIF motion unavailable (%s); retrying in %ss", reason, delay)
            finally:
                try:
                    if invalidate_on_exit:
                        await on_state(None, None)
                finally:
                    with suppress(*failures):
                        await cleanup.aclose()
            await asyncio.sleep(delay)
            delay = min(delay * 2, _MAX_BACKOFF_S)

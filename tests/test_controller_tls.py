"""Offline tests for Protect controller trust and renewal."""

import asyncio
import datetime
import ssl

import aiohttp
import pytest
from aiohttp import web
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from keystone import aiport
from keystone.cli import main as cli_main
from keystone.config import Config, load_config
from keystone.tls import (
    ControllerTCPConnector,
    build_client_ssl_context,
    ensure_device_certificate,
    fetch_peer_certificate_der,
)


def test_channel_selection_and_pin_precedence(tmp_path, monkeypatch):
    path = tmp_path / "config.yaml"
    path.write_text("controller:\n  host: 192.0.2.10\n  tls_ca_channels: [search]\n")
    cfg = load_config(path, use_env=False)
    assert cfg.controller.ca_hostname("search") == "192.0.2.10"
    assert cfg.controller.ca_hostname("control") is None
    monkeypatch.setenv("KEYSTONE_CONTROLLER_TLS_CA_CHANNELS", "control,search,api")
    monkeypatch.setenv("KEYSTONE_CONTROLLER_TLS_HOSTNAME", "nvr.example.org")
    monkeypatch.setenv("KEYSTONE_CONTROLLER_SEARCH_FINGERPRINT", "bc" * 32)
    cfg = load_config(path)
    assert cfg.controller.ca_hostname("search") is None
    assert cfg.controller.ca_hostname("control") == "nvr.example.org"
    assert cfg.controller.ca_hostname("api") == "nvr.example.org"


@pytest.mark.parametrize("value", ["search", ["typo"], None])
def test_invalid_channels_fail_closed(value):
    cfg = Config()
    cfg.controller.tls_ca_channels = value
    with pytest.raises(ValueError, match="tls_ca_channels"):
        cfg.validate_controller()


@pytest.fixture
def issuer(tmp_path, monkeypatch):
    now = datetime.datetime.now(datetime.UTC)
    day = datetime.timedelta(days=1)
    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Test CA")])

    def certificate(key, subject, *, ca=False, expired=False):
        builder = (
            x509.CertificateBuilder()
            .issuer_name(ca_name)
            .subject_name(subject)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - 2 * day)
            .not_valid_after(now - day if expired else now + day)
            .add_extension(x509.BasicConstraints(ca=ca, path_length=None), critical=True)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), False)
            .add_extension(
                x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), False
            )
        )
        if ca:
            builder = builder.add_extension(
                x509.KeyUsage(False, False, False, False, False, True, True, False, False), True
            )
        else:
            builder = builder.add_extension(
                x509.SubjectAlternativeName([x509.DNSName("nvr.example.org")]), False
            )
        return builder.sign(ca_key, hashes.SHA256())

    pem = serialization.Encoding.PEM
    ca_file = tmp_path / "ca.crt"
    ca_file.write_bytes(certificate(ca_key, ca_name, ca=True).public_bytes(pem))
    monkeypatch.setenv("SSL_CERT_FILE", str(ca_file))

    def issue(*, expired=False):
        key = ec.generate_private_key(ec.SECP256R1())
        leaf = certificate(
            key,
            x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "nvr.example.org")]),
            expired=expired,
        )
        path = tmp_path / "server.pem"
        path.write_bytes(
            leaf.public_bytes(pem)
            + key.private_bytes(
                pem, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
            )
        )
        return path, leaf

    return issue


async def test_reconnect_on_ip_accepts_renewal_and_rejects_invalid_leaves(
    tmp_path, issuer, monkeypatch
):
    path, original = issuer()
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server.load_cert_chain(path)
    requests = []

    async def respond(request):
        requests.append(request.path)
        return web.Response(text="ok")

    async def cameras(request):
        assert request.headers["X-API-KEY"] == "test"
        return web.json_response([{"name": "demo"}])

    app = web.Application()
    app.router.add_get("/proxy/protect/integration/v1/cameras", cameras)
    app.router.add_get("/", respond)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0, ssl_context=server)
    await site.start()
    port = runner.addresses[0][1]
    url = f"https://127.0.0.1:{port}/"
    identity = ensure_device_certificate(tmp_path, "020000000001", "127.0.0.1")
    ctx = build_client_ssl_context(*identity, verify_ca=True)

    def session(name, *, context=ctx, pin=None):
        return aiohttp.ClientSession(
            connector=ControllerTCPConnector(
                ssl_context=context, expected_fingerprint=pin, ca_hostname=name, force_close=True
            )
        )

    try:
        async with session("nvr.example.org") as client:
            async with client.get(url) as response:
                assert await response.text() == "ok"
            path, renewed = issuer()
            server.load_cert_chain(path)
            async with client.get(url) as response:
                assert await response.text() == "ok"
            der = await asyncio.to_thread(
                fetch_peer_certificate_der, "127.0.0.1", port, ca_hostname="nvr.example.org"
            )
            assert der == renewed.public_bytes(serialization.Encoding.DER)

            # A previous first-use pin must survive a switch to CA mode unchanged.
            pin_file = tmp_path / "controller-control.sha256"
            old = original.fingerprint(hashes.SHA256()).hex()
            pin_file.write_text(old)
            config = tmp_path / "config.yaml"
            config.write_text(
                f"controller:\n  host: 127.0.0.1\n  control_port: {port}\n"
                "  tls_ca_channels: [control]\n  tls_hostname: nvr.example.org\n"
                "embeddings:\n  enabled: false\n"
            )
            monkeypatch.setenv("KEYSTONE_STATE_DIR", str(tmp_path))
            assert await asyncio.to_thread(cli_main, ["trust", "-c", str(config), "--pin"]) == 0
            assert pin_file.read_text() == old

            cfg = load_config(config)
            cfg.controller.api_key = "test"
            cfg.controller.tls_ca_channels.append("api")
            monkeypatch.setattr(aiport, "PROTECT_API_PORT", port)
            result = asyncio.get_running_loop().create_future()
            poll = asyncio.create_task(aiport.poll_protect_camera_names(cfg, result.set_result))
            try:
                assert await asyncio.wait_for(result, 5) == [{"name": "demo"}]
                assert not (tmp_path / "controller-api.sha256").exists()
            finally:
                poll.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await poll

            async with session("wrong.example.org") as wrong:
                with pytest.raises(aiohttp.ClientConnectorCertificateError):
                    await wrong.get(url)
            async with session(
                None, context=build_client_ssl_context(*identity), pin=old
            ) as pinned:
                with pytest.raises(aiohttp.ClientError, match="pin mismatch"):
                    await pinned.get(url)
            path, _ = issuer(expired=True)
            server.load_cert_chain(path)
            with pytest.raises(aiohttp.ClientConnectorCertificateError):
                await client.get(url)
            server.load_cert_chain(*identity)
            with pytest.raises(aiohttp.ClientConnectorCertificateError):
                await client.get(url)
            assert requests == ["/", "/"]
    finally:
        await runner.cleanup()

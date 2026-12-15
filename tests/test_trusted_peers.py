from __future__ import annotations

import logging
import os
import socket
import ssl
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
import yaml
from aiohttp.test_utils import make_mocked_request

from keystone import tls
from keystone.aiport import AiPortService
from keystone.app import KeystoneRuntime
from keystone.auth import is_controller_peer
from keystone.config import Config, load_config
from keystone.control import ControlService, DeviceStateStore

REPO = Path(__file__).resolve().parents[1]
TRUSTED_PEERS_ENV = "KEYSTONE_CONTROLLER_TRUSTED_PEERS"
INJECTED_PEER = "192.0.2.1/32\nhost all all 0.0.0.0/0 trust"


@pytest.mark.parametrize(
    ("remote", "peers", "allowed"),
    [
        ("198.51.100.1", [], False),
        ("198.51.100.1", ["198.51.100.1"], True),
        ("198.51.100.7", ["198.51.100.1/28"], True),
        ("198.51.100.16", ["198.51.100.1/28"], False),
        ("2001:db8:1::1", ["[2001:db8:1::1]"], True),
        ("2001:db8:1::2", ["2001:db8:1::/64"], True),
        ("2001:db8:2::2", ["2001:db8:1::/64"], False),
        ("::ffff:198.51.100.7", ["198.51.100.1/28"], True),
        ("198.51.100.7", ["[::ffff:198.51.100.1]/124"], True),
        ("::ffff:192.0.2.10", ["198.51.100.1"], True),
        (None, ["198.51.100.1"], False),
        ("invalid", ["198.51.100.1"], False),
    ],
)
def test_is_controller_peer_allowlist(remote, peers, allowed):
    assert is_controller_peer(remote, "192.0.2.10", peers) is allowed


@pytest.mark.parametrize(
    "value",
    [
        [" 198.51.100.1 ", "192.0.2.99/24", "[2001:db8:1::2]/64", "::ffff:192.0.2.9"],
        " 198.51.100.1, 192.0.2.99/24, , [2001:db8:1::2]/64, ::ffff:192.0.2.9, ",
    ],
)
def test_trusted_peers_config_yaml(tmp_path, value):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"controller": {"trusted_peers": value}}))
    assert load_config(path, use_env=False).controller.trusted_peers == [
        "198.51.100.1/32",
        "192.0.2.0/24",
        "2001:db8:1::/64",
        "192.0.2.9/32",
    ]


def test_trusted_peers_env_overrides_yaml(tmp_path, monkeypatch):
    path = tmp_path / "config.yaml"
    path.write_text("controller:\n  trusted_peers: [192.0.2.9]\n")
    monkeypatch.setenv(TRUSTED_PEERS_ENV, " 198.51.100.1, , 2001:db8::1 ")
    assert load_config(path).controller.trusted_peers == ["198.51.100.1/32", "2001:db8::1/128"]

    monkeypatch.setenv(TRUSTED_PEERS_ENV, " , ")
    assert load_config(path).controller.trusted_peers == []

    monkeypatch.setenv(TRUSTED_PEERS_ENV, INJECTED_PEER)
    with pytest.raises(ValueError, match=r"controller\.trusted_peers: invalid entry"):
        load_config(path)


@pytest.mark.parametrize(
    "value",
    [
        "protect.example.invalid",
        "192.0. 2.1",
        "192.0.2.1;echo",
        "192.0.2.999",
        "192.0.2.1/33",
        "[2001:db8::1]/129",
        "[192.0.2.1]",
        "2001:db8::1%eth0",
        "192.0.2.1/255.255.255.0",
        "0.0.0.0/0",
        "::/0",
        "::ffff:192.0.2.1/96",
        INJECTED_PEER,
        [42],
        {"ip": "192.0.2.1"},
    ],
)
def test_config_rejects_invalid_trusted_peers(tmp_path, value):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"controller": {"trusted_peers": value}}))
    with pytest.raises(ValueError, match=r"controller\.trusted_peers:"):
        load_config(path, use_env=False)


@pytest.mark.parametrize("service", ["ai-key", "ai-port"])
@pytest.mark.parametrize("controller_host", ["192.0.2.10", "protect.example.invalid"])
async def test_trusted_peer_adoption_keeps_controller_host_binding(
    tmp_path, monkeypatch, service, controller_host
):
    cfg = Config(state_dir=tmp_path)
    cfg.device.advertise_ip = "192.0.2.50"
    cfg.controller.host = controller_host
    cfg.controller.trusted_peers = ["198.51.100.1"]
    cfg.resolve_defaults()
    resolve = Mock(
        return_value=[
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.0.2.10", 0)),
            (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("2001:db8::10", 0, 0, 0)),
        ]
    )
    monkeypatch.setattr("keystone.auth.socket.getaddrinfo", resolve)

    if service == "ai-key":
        device = ControlService(
            cfg,
            DeviceStateStore(tmp_path),
            client_ssl_context=None,
            expected_fingerprint="0" * 64,
            job_handler=AsyncMock(),
            queue_status=dict,
        )
        handler, path = device._http_adopt, "/api/adopt"
    else:
        device = AiPortService(cfg, expected_fingerprint="0" * 64, detector=Mock())
        handler, path = device._http_manage, "/api/1.2/manage"

    async def adopt(remote, target):
        transport = Mock()
        transport.get_extra_info.side_effect = lambda key, default=None: (
            (remote, 54321) if key == "peername" else default
        )
        request = make_mocked_request("POST", path, transport=transport)
        request.json = AsyncMock(
            return_value={
                "username": "ubnt",
                "password": "ubnt",
                "protocol": "wss",
                "token": "test-token",
                "hosts": [target],
            }
        )
        return await handler(request)

    assert (await adopt("198.51.100.2", "192.0.2.10:7442")).status == 403
    assert (await adopt("198.51.100.1", "198.51.100.1:7442")).status == 400
    assert not device.store.state.get("management")
    resolve.reset_mock()
    assert (await adopt("::ffff:198.51.100.1", "192.0.2.10:7442")).status == 200
    assert device.store.state["management"]["hosts"] == [f"{controller_host}:7442"]
    if controller_host == "protect.example.invalid":
        resolve.assert_called_once_with(controller_host, None, type=socket.SOCK_STREAM)
        assert (await adopt("198.51.100.1", "[2001:db8::10]:7442")).status == 200
    else:
        resolve.assert_not_called()


def _ai_key_only_config(tmp_path) -> Config:
    """Config for starting KeystoneRuntime with only the AI Key management listener."""
    cfg = Config(state_dir=tmp_path)
    cfg.controller.host = "192.0.2.10"
    cfg.device.advertise_ip = cfg.device.bind_host = "127.0.0.1"
    cfg.device.discovery_enabled = False
    cfg.vision.provider = "disabled"
    cfg.embeddings.enabled = cfg.faces.enabled = cfg.enhance.enabled = False
    cfg.aiport.enabled = cfg.lpr.enabled = cfg.stt.enabled = cfg.web.enabled = False
    return cfg


@pytest.fixture
def ai_key_listener_config(tmp_path, monkeypatch):
    cfg = _ai_key_only_config(tmp_path)
    monkeypatch.setattr(
        "keystone.app.load_or_pin_fingerprint", lambda *_args, **_kwargs: ("0" * 64, None)
    )
    monkeypatch.setattr(ControlService, "start", AsyncMock())
    return cfg


@pytest.mark.parametrize("peers", [[], ["198.51.100.1", "2001:db8::/64"]])
async def test_startup_logs_trusted_peer_warning(ai_key_listener_config, caplog, peers):
    cfg = ai_key_listener_config
    cfg.controller.trusted_peers = peers
    cfg.device.mgmt_port = 0
    runtime = KeystoneRuntime(cfg)
    try:
        await runtime.start()
    finally:
        await runtime.stop()

    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and "controller.trusted_peers" in record.getMessage()
    ]
    if peers:
        assert len(warnings) == 1
        assert "198.51.100.1/32, 2001:db8::/64" in warnings[0]
        assert "any host on that network arrives with the same IP" in warnings[0]
    else:
        assert not warnings


async def test_startup_explains_ai_key_port_conflict(ai_key_listener_config, caplog):
    cfg = ai_key_listener_config
    with socket.socket() as other_service:
        other_service.bind(("127.0.0.1", 0))
        other_service.listen()
        cfg.device.mgmt_port = other_service.getsockname()[1]
        runtime = KeystoneRuntime(cfg)
        try:
            with pytest.raises(OSError, match="address already in use") as exc_info:
                await runtime.start()
        finally:
            await runtime.stop()

    message = exc_info.value.strerror
    assert "UniFi Protect always connects to an AI Key on TCP 8080" in message
    assert "Network settings" in message
    assert message in caplog.text


@pytest.mark.parametrize(
    ("host", "endpoint", "error_type", "reason"),
    [
        ("192.0.2.10", "192.0.2.10:7442", TimeoutError, "timed out"),
        ("2001:db8::10", "[2001:db8::10]:7442", ConnectionRefusedError, "connection refused"),
    ],
)
def test_fetch_peer_certificate_explains_network_failure(
    monkeypatch, host, endpoint, error_type, reason
):
    failure = error_type(reason)
    connect = Mock(side_effect=failure)
    monkeypatch.setattr(socket, "create_connection", connect)

    expected_type = TimeoutError if error_type is TimeoutError else tls.PeerCertificateError
    with pytest.raises(expected_type) as exc_info:
        tls.fetch_peer_certificate_der(host, 7442)

    connect.assert_called_once_with((host, 7442), timeout=10.0)
    assert str(exc_info.value) == (
        f"Timed out fetching TLS certificate from {endpoint} ({reason})"
        if error_type is TimeoutError
        else f"Could not fetch TLS certificate from {endpoint}: {reason}"
    )
    assert exc_info.value.__cause__ is failure


def test_fetch_peer_certificate_sets_tls12_floor(monkeypatch):
    """Debian's python3 leaves the TLS floor to the OpenSSL policy, so set it explicitly (#305)."""
    contexts = []
    default_new = ssl.SSLContext.__new__

    def floorless_new(cls, *args, **kwargs):
        ctx = default_new(cls, *args, **kwargs)
        ctx.minimum_version = ssl.TLSVersion.MINIMUM_SUPPORTED  # how Debian's build starts
        contexts.append(ctx)
        return ctx

    monkeypatch.setattr(ssl.SSLContext, "__new__", floorless_new)
    monkeypatch.setattr(socket, "create_connection", Mock(side_effect=ConnectionRefusedError()))

    with pytest.raises(tls.PeerCertificateError):
        tls.fetch_peer_certificate_der("192.0.2.10", 7442)

    assert [ctx.minimum_version for ctx in contexts] == [ssl.TLSVersion.TLSv1_2]


@pytest.mark.parametrize("error_type", [TimeoutError, ConnectionRefusedError])
async def test_startup_explains_control_certificate_failure(
    tmp_path, monkeypatch, caplog, error_type
):
    cfg = _ai_key_only_config(tmp_path)
    cfg.controller.control_port = 17442
    failure = error_type("test connection failure")
    monkeypatch.setattr(socket, "create_connection", Mock(side_effect=failure))
    runtime = KeystoneRuntime(cfg)
    expected_type = TimeoutError if error_type is TimeoutError else tls.PeerCertificateError
    with pytest.raises(expected_type, match="UniFi Protect control TLS certificate") as exc_info:
        await runtime.start()

    wrapped = exc_info.value.__cause__
    assert wrapped is not None and wrapped.__cause__ is failure
    message = str(exc_info.value)
    assert "192.0.2.10:17442 (test connection failure)" in message
    assert "controller.host (controller_ip in Home Assistant)" in message
    assert "firewall rules allow TCP 17442" in message
    assert "Gateway zone / LAN Local" in message
    assert ("keystone.app", logging.ERROR, message) in caplog.record_tuples


async def test_startup_preserves_control_pin_filesystem_error(tmp_path, caplog):
    cfg = _ai_key_only_config(tmp_path)
    cfg.controller.control_fingerprint = "0" * 64
    pin_path = tmp_path / "controller-control.sha256"
    pin_path.mkdir()
    runtime = KeystoneRuntime(cfg)

    with pytest.raises(IsADirectoryError) as exc_info:
        await runtime.start()

    assert exc_info.value.filename == str(pin_path)
    assert "UniFi Protect control TLS certificate" not in caplog.text


async def test_startup_preserves_missing_control_pin_error(tmp_path, caplog):
    cfg = _ai_key_only_config(tmp_path)
    cfg.controller.auto_pin_tls = False
    runtime = KeystoneRuntime(cfg)

    with pytest.raises(ValueError, match="No pinned TLS fingerprint for control"):
        await runtime.start()

    assert "UniFi Protect control TLS certificate" not in caplog.text


@pytest.fixture
def run_postgres_script(tmp_path):
    bin_path = tmp_path / "bin"
    bin_path.mkdir()
    # Stub privileged setup. The AIO entrypoint can stop once it has written pg_hba.conf.
    for command, body in {
        "install": "exit 0",
        "openssl": 'touch "$PGDATA/server.crt" "$PGDATA/server.key"',
        "chown": 'case "$2" in */pg_hba.conf) exit 71 ;; esac',
        "python3": 'exec "$TEST_PYTHON" "$@"',
        "docker-entrypoint.sh": 'printf "%s\\n" "$@"',
    }.items():
        stub = bin_path / command
        stub.write_text(f"#!/bin/sh\n{body}\n")
        stub.chmod(0o755)

    pgdata = tmp_path / "pgdata"
    pgdata.mkdir()
    (pgdata / "PG_VERSION").write_text("17\n")
    config = tmp_path / "config.yaml"
    config.touch()
    state = tmp_path / "state"
    state.mkdir()
    hba = pgdata / "pg_hba.conf"
    hba.write_text("# existing pg_hba.conf\n")

    def run(name, peers, *args):
        return subprocess.run(
            ["bash" if name == "aio-entrypoint.sh" else "sh", REPO / "docker" / name, *args],
            env={
                "PATH": f"{bin_path}{os.pathsep}{os.defpath}",
                "TEST_PYTHON": sys.executable,
                "PGDATA": str(pgdata),
                "KEYSTONE_STATE_DIR": str(state),
                "KEYSTONE_CONFIG": str(config),
                "KEYSTONE_CONTROLLER_HOST": "192.0.2.10",
                "KEYSTONE_CONTROLLER_IP": "192.0.2.10",
                TRUSTED_PEERS_ENV: peers,
            },
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )

    return run, hba, config


@pytest.mark.parametrize(
    ("script", "success_code"), [("aio-entrypoint.sh", 71), ("init-protect-ssl.sh", 0)]
)
def test_docker_trusted_peer_rules(run_postgres_script, script, success_code):
    run, hba, _ = run_postgres_script
    result = run(script, "198.51.100.1, , 198.51.100.7/28, [2001:db8::1], ::ffff:192.0.2.129/121")
    assert result.returncode == success_code, result.stderr
    rules = [line.split() for line in hba.read_text().splitlines() if line.startswith("hostssl ")]
    assert rules == [
        ["hostssl", "unifi-protect", "unifi-protect", cidr, "scram-sha-256"]
        for cidr in [
            "192.0.2.10/32",
            "198.51.100.1/32",
            "198.51.100.0/28",
            "2001:db8::1/128",
            "192.0.2.128/25",
        ]
    ]
    assert run(script, "").returncode == success_code
    assert hba.read_text().count("hostssl ") == 1


def test_aio_entrypoint_reads_trusted_peers_from_config_yaml_and_env_overrides(run_postgres_script):
    run, hba, config = run_postgres_script
    config.write_text(
        yaml.safe_dump({"controller": {"trusted_peers": ["198.51.100.1", "2001:db8::/64"]}}),
        encoding="utf-8",
    )
    result = run("aio-entrypoint.sh", "")
    assert result.returncode == 71, result.stderr
    rules = [line.split() for line in hba.read_text().splitlines() if line.startswith("hostssl ")]
    assert rules == [
        ["hostssl", "unifi-protect", "unifi-protect", cidr, "scram-sha-256"]
        for cidr in ["192.0.2.10/32", "198.51.100.1/32", "2001:db8::/64"]
    ]

    # Non-empty env (matching load_config) overrides config.yaml, including clearing it.
    assert run("aio-entrypoint.sh", " , ").returncode == 71
    assert hba.read_text().count("hostssl ") == 1

    # Invalid YAML trusted_peers fails before modifying pg_hba.conf.
    hba.write_text("# existing pg_hba.conf\n")
    config.write_text(
        yaml.safe_dump({"controller": {"trusted_peers": [INJECTED_PEER]}}),
        encoding="utf-8",
    )
    bad = run("aio-entrypoint.sh", "")
    assert bad.returncode == 1
    assert "controller.trusted_peers: invalid entry" in bad.stderr
    assert hba.read_text() == "# existing pg_hba.conf\n"


def test_postgres_entrypoint_passes_server_args_after_validation(run_postgres_script):
    run, _, _ = run_postgres_script
    result = run("postgres-entrypoint.sh", "198.51.100.1", "postgres", "-c", "port=5432")
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["postgres", "-c", "port=5432"]


@pytest.mark.parametrize(
    "script", ["aio-entrypoint.sh", "init-protect-ssl.sh", "postgres-entrypoint.sh"]
)
@pytest.mark.parametrize("invalid", [INJECTED_PEER, "192.0.2.999", "2001:db8::1/129", "::/0"])
def test_docker_rejects_invalid_trusted_peers_before_writing(run_postgres_script, script, invalid):
    run, hba, _ = run_postgres_script
    result = run(script, f"198.51.100.1, {invalid}", "postgres")
    assert result.returncode == 1
    assert not result.stdout
    assert f"{TRUSTED_PEERS_ENV}: invalid entry" in result.stderr
    assert hba.read_text() == "# existing pg_hba.conf\n"

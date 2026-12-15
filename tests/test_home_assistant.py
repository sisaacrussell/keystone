import http.client
import json
import os
import pwd
import runpy
import socketserver
import stat
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from keystone.config import load_config
from keystone.ort_runtime import forces_cpu

APP_DIR = Path(__file__).resolve().parents[1] / "home-assistant" / "keystone"
launcher = runpy.run_path(str(APP_DIR / "run.py"))
app_environment = launcher["app_environment"]
dashboard_environment = launcher["dashboard_environment"]
write_runtime_env = launcher["write_runtime_env"]
load_cli_environment = launcher["load_cli_environment"]
run_cli = launcher["run_cli"]
CONSOLE_IP = "192.0.2.10"
FEATURE_ENV = {
    "speech_to_text": "KEYSTONE_STT_ENABLED",
    "license_plate_recognition": "KEYSTONE_LPR_ENABLED",
    "enhance_face": "KEYSTONE_ENHANCE_ENABLED",
    "face_recognition": "KEYSTONE_FACES_ENABLED",
    "ai_port": "KEYSTONE_AIPORT_ENABLED",
}
ENABLED_FEATURES = dict.fromkeys(FEATURE_ENV.values(), "true")
BACKFILL_OFF = {"KEYSTONE_EMBEDDINGS_RETROACTIVE": "false"}
BALANCED_MEMORY_ENV = {
    "KEYSTONE_EMBEDDINGS_QUANTIZATION": "int8",
    "KEYSTONE_EMBEDDINGS_THREADS": "2",
}
LITE_MEMORY_OVERRIDES = {
    "KEYSTONE_EMBEDDINGS_LAZY_TEXT_MODEL": "true",
    "KEYSTONE_EMBEDDINGS_TEXT_MODEL_IDLE_UNLOAD_SECONDS": "300",
    "KEYSTONE_AIPORT_ANALYZE_MAX_WIDTH": "640",
    "KEYSTONE_AIPORT_SNAPSHOT_MAX_WIDTH": "0",
    "KEYSTONE_AIPORT_DETECTOR_VARIANT": "yolox_tiny",
}
BALANCED_TUNING = ("int8", 2, 0, 960, 1920, "yolox_m")
LITE_TUNING = ("int8", 2, 300, 640, 0, "yolox_tiny")
INGRESS_ENV = {
    "KEYSTONE_WEB_BIND_HOST": "172.30.32.1",
    "KEYSTONE_WEB_ALLOWED_CLIENTS": "172.30.32.2",
}
INGRESS_PORT = 62123


class SupervisorInfo(BaseHTTPRequestHandler):
    """Answers /addons/self/info like Supervisor, recording each request."""

    def do_GET(self):
        self.server.requests.append((self.path, self.headers.get("Authorization")))
        body = json.dumps({"result": "ok", "data": {"ingress_port": INGRESS_PORT}}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def address_string(self):
        return "client"  # Unix socket clients have no address

    def log_message(self, *args):
        pass


def serve(server):
    server.requests = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.mark.parametrize("address", ["", "192.0.2.300", "192.0.2.10/24", "protect.example.com"])
def test_console_address_must_be_one_ipv4_address(address):
    with pytest.raises(ValueError, match="controller_ip"):
        app_environment({"controller_ip": address})


@pytest.mark.parametrize(
    ("profile_options", "overrides", "tuning"),
    [
        pytest.param({}, {}, BALANCED_TUNING, id="missing"),
        pytest.param({"memory_profile": " "}, {}, BALANCED_TUNING, id="blank"),
        pytest.param({"memory_profile": "balanced"}, {}, BALANCED_TUNING, id="balanced"),
        pytest.param(
            {"memory_profile": "full"},
            {"KEYSTONE_EMBEDDINGS_QUANTIZATION": "fp32"},
            ("fp32", *BALANCED_TUNING[1:]),
            id="full",
        ),
        pytest.param(
            {"memory_profile": "lite"},
            LITE_MEMORY_OVERRIDES,
            LITE_TUNING,
            id="lite",
        ),
        pytest.param(
            {"memory_profile": "lite", "embeddings_model": "laion-vit-l-14"},
            LITE_MEMORY_OVERRIDES | {
                "KEYSTONE_EMBEDDINGS_MODEL": "laion-vit-l-14",
                "KEYSTONE_EMBEDDINGS_QUANTIZATION": "fp32",
            },
            ("fp32", *LITE_TUNING[1:]),
            id="laion-lite",
        ),
    ],
)
def test_memory_profile_environment_and_effective_config(profile_options, overrides, tuning, monkeypatch):
    env = app_environment({"controller_ip": CONSOLE_IP, "vision_base_url": None, **profile_options})
    assert env == {
        **ENABLED_FEATURES,
        **BACKFILL_OFF,
        **INGRESS_ENV,
        **BALANCED_MEMORY_ENV,
        "KEYSTONE_EMBEDDINGS_MODEL": "openai-vit-l-14",
        **overrides,
        "KEYSTONE_CONTROLLER_HOST": CONSOLE_IP,
        "KEYSTONE_VISION_PROVIDER": "disabled",
    }

    for key in LITE_MEMORY_OVERRIDES:
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    config = load_config(APP_DIR.parents[1] / "config.example.yaml")
    assert config.embeddings.model == profile_options.get("embeddings_model", "openai-vit-l-14")
    assert (
        config.embeddings.quantization,
        config.embeddings.threads,
        config.embeddings.text_model_idle_unload_seconds,
        config.aiport.analyze_max_width,
        config.aiport.snapshot_max_width,
        config.aiport.detector_variant,
    ) == tuning


def test_unknown_memory_profile_reports_the_option():
    with pytest.raises(ValueError, match="memory_profile"):
        app_environment({"controller_ip": CONSOLE_IP, "memory_profile": "tiny"})


def test_manifest_defaults_memory_profile_to_balanced():
    manifest = yaml.safe_load((APP_DIR / "config.yaml").read_text(encoding="utf-8"))
    translations = yaml.safe_load((APP_DIR / "translations" / "en.yaml").read_text(encoding="utf-8"))
    assert manifest["options"]["memory_profile"] == "balanced"
    assert manifest["schema"]["memory_profile"] == "list(full|balanced|lite)"
    assert manifest["options"]["embeddings_model"] == "openai-vit-l-14"
    assert manifest["schema"]["embeddings_model"] == "list(openai-vit-l-14|laion-vit-l-14)"
    assert "acceleration" not in manifest["options"]
    assert manifest["schema"]["acceleration"] == "list(auto|cpu|disabled)?"
    assert set(manifest["schema"]) <= set(translations["configuration"])


@pytest.mark.parametrize(
    ("accel_options", "expected_env", "expected_enabled", "expected_provider", "expected_cpu"),
    [
        pytest.param(
            {},
            {},
            False,
            "cpu",
            True,
            id="missing-preserves-yaml",
        ),
        pytest.param(
            {"acceleration": " "},
            {},
            False,
            "cpu",
            True,
            id="blank-preserves-yaml",
        ),
        pytest.param(
            {"acceleration": "auto"},
            {"KEYSTONE_ACCEL_ENABLED": "true", "KEYSTONE_ACCEL_PROVIDER": "auto"},
            True,
            "auto",
            False,
            id="auto",
        ),
        pytest.param(
            {"acceleration": "cpu"},
            {"KEYSTONE_ACCEL_ENABLED": "true", "KEYSTONE_ACCEL_PROVIDER": "cpu"},
            True,
            "cpu",
            True,
            id="cpu",
        ),
        pytest.param(
            {"acceleration": "disabled"},
            {"KEYSTONE_ACCEL_ENABLED": "false"},
            False,
            "openvino",
            True,
            id="disabled",
        ),
    ],
)
def test_acceleration_option_environment_and_effective_config(
    accel_options, expected_env, expected_enabled, expected_provider, expected_cpu, tmp_path, monkeypatch
):
    env = app_environment({"controller_ip": CONSOLE_IP, **accel_options})
    accel_keys = {k: v for k, v in env.items() if k.startswith("KEYSTONE_ACCEL_")}
    assert accel_keys == expected_env

    # Unset/blank preserves saved /data/config.yaml settings on upgrade; explicit choices override them.
    saved_enabled = expected_enabled if not expected_env else not expected_enabled
    saved_provider = "cpu" if not expected_env or expected_provider == "auto" else "openvino"
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        "acceleration:\n"
        f"  enabled: {'true' if saved_enabled else 'false'}\n"
        f"  provider: {saved_provider}\n",
        encoding="utf-8",
    )
    for key in ("KEYSTONE_ACCEL_ENABLED", "KEYSTONE_ACCEL_PROVIDER"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    config = load_config(cfg_path)
    assert config.acceleration.enabled is expected_enabled
    assert config.acceleration.provider == expected_provider
    assert forces_cpu(config.acceleration, "clip:vision") is expected_cpu


@pytest.mark.parametrize("value", ["gpu", "openvino", "cuda", "off"])
def test_unknown_acceleration_reports_the_option(value):
    with pytest.raises(ValueError, match="acceleration"):
        app_environment({"controller_ip": CONSOLE_IP, "acceleration": value})


def test_app_requests_gpu_access():
    # Supervisor mounts the host's /dev in every app, but its device cgroup
    # blocks /dev/dri unless the app requests video access.
    manifest = yaml.safe_load((APP_DIR / "config.yaml").read_text(encoding="utf-8"))
    assert manifest["video"] is True


def test_dashboard_uses_the_ingress_port_supervisor_assigned(monkeypatch):
    manifest = yaml.safe_load((APP_DIR / "config.yaml").read_text(encoding="utf-8"))
    assert manifest["host_network"] and manifest["ingress"] and manifest["ingress_port"] == 0
    with tempfile.TemporaryDirectory(prefix="ks-") as directory:
        path = f"{directory}/api.sock"
        with serve(socketserver.ThreadingUnixStreamServer(path, SupervisorInfo)) as server:
            monkeypatch.setenv("SUPERVISOR_SOCKET", path)
            monkeypatch.delenv("SUPERVISOR_TOKEN", raising=False)
            env = app_environment({"controller_ip": CONSOLE_IP}) | dashboard_environment()
            server.shutdown()
    assert server.requests == [("/addons/self/info", None)]

    for name, value in env.items():
        monkeypatch.setenv(name, value)
    web = load_config().web
    assert (web.enabled, web.port, web.bind_host) == (True, INGRESS_PORT, "172.30.32.1")
    assert web.allowed_clients == ["172.30.32.2/32"]


def test_dashboard_port_comes_from_the_supervisor_tcp_api_without_a_socket(monkeypatch):
    connect = http.client.HTTPConnection
    hosts = []
    with serve(ThreadingHTTPServer(("127.0.0.1", 0), SupervisorInfo)) as server:
        def supervisor(host, timeout):
            hosts.append(host)
            return connect("127.0.0.1", server.server_port, timeout=timeout)

        monkeypatch.setattr(http.client, "HTTPConnection", supervisor)
        monkeypatch.delenv("SUPERVISOR_SOCKET", raising=False)
        monkeypatch.setenv("SUPERVISOR_TOKEN", "example-token")
        assert dashboard_environment() == {"KEYSTONE_WEB_PORT": str(INGRESS_PORT)}
        server.shutdown()
    assert hosts == ["supervisor"]
    assert server.requests == [("/addons/self/info", "Bearer example-token")]


def test_dashboard_turns_off_when_supervisor_is_unreachable(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("SUPERVISOR_SOCKET", str(tmp_path / "missing.sock"))
    assert dashboard_environment() == {"KEYSTONE_WEB_ENABLED": "false"}
    assert "Dashboard off" in capsys.readouterr().err


@pytest.mark.parametrize(("option", "variable"), FEATURE_ENV.items())
def test_each_feature_defaults_on_and_can_be_disabled(option, variable):
    manifest = yaml.safe_load((APP_DIR / "config.yaml").read_text(encoding="utf-8"))
    assert manifest["schema"][option] == "bool"
    assert manifest["options"][option] is True

    options = {**manifest["options"], "controller_ip": CONSOLE_IP, option: False}
    env = app_environment(options)
    assert {key: env[key] for key in FEATURE_ENV.values()} == ENABLED_FEATURES | {variable: "false"}


@pytest.mark.parametrize("enabled", [False, True])
def test_backfill_defaults_off_and_sets_retroactive_processing(enabled, monkeypatch):
    manifest = yaml.safe_load((APP_DIR / "config.yaml").read_text(encoding="utf-8"))
    assert manifest["schema"]["backfill_older_events"] == "bool"
    assert manifest["options"]["backfill_older_events"] is False

    options = {**manifest["options"], "controller_ip": CONSOLE_IP, "backfill_older_events": enabled}
    for key, value in app_environment(options).items():
        monkeypatch.setenv(key, value)
    config = load_config(APP_DIR.parents[1] / "config.example.yaml")
    assert config.embeddings.retroactive_processing is enabled


@pytest.mark.parametrize(
    ("provider", "url", "model", "key"),
    [
        ("ollama", "http://192.0.2.20:11434", "", ""),
        ("openai-compatible", "http://192.0.2.20:1234/v1", "my-model", ""),
        ("openai", "", "gpt-4o", "example-key"),
        ("anthropic", "", "my-model", "example-key"),
        ("disabled", "http://192.0.2.20:11434", "my-model", "example-key"),
        ("openvino", "", "qwen3-vl-2b", ""),
    ],
)
def test_options_map_to_aio_environment(provider, url, model, key):
    env = app_environment(
        {
            "controller_ip": CONSOLE_IP,
            "vision_provider": provider,
            "vision_base_url": url,
            "vision_model": model,
            "vision_api_key": key,
        }
    )
    expected = {
        **ENABLED_FEATURES,
        **BACKFILL_OFF,
        **INGRESS_ENV,
        **BALANCED_MEMORY_ENV,
        "KEYSTONE_EMBEDDINGS_MODEL": "openai-vit-l-14",
        "KEYSTONE_CONTROLLER_HOST": CONSOLE_IP,
        "KEYSTONE_VISION_PROVIDER": provider,
    }
    if provider != "disabled":
        if url:
            expected["KEYSTONE_VISION_BASE_URL"] = url
        if model:
            expected["KEYSTONE_VISION_MODEL"] = model
        if key:
            expected["KEYSTONE_VISION_API_KEY"] = key
    assert env == expected


def test_openvino_vision_needs_no_endpoint_model_or_key():
    env = app_environment(
        {
            "controller_ip": CONSOLE_IP,
            "vision_provider": "openvino",
            "vision_base_url": "http://192.0.2.20:11434",
            "vision_api_key": "example-key",
        }
    )
    assert env["KEYSTONE_VISION_PROVIDER"] == "openvino"
    assert not {"KEYSTONE_VISION_BASE_URL", "KEYSTONE_VISION_MODEL", "KEYSTONE_VISION_API_KEY"} & env.keys()


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"vision_base_url": "gopher://192.0.2.20"}, "vision_base_url"),
        ({"vision_base_url": "https://user:example-key@192.0.2.20"}, "vision_base_url"),
        ({"vision_provider": "openai-compatible"}, "vision_base_url"),
        ({"vision_provider": "openai", "vision_api_key": "example-key"}, "vision_model"),
        ({"vision_provider": "anthropic", "vision_model": "my-model"}, "vision_api_key"),
    ],
)
def test_invalid_vision_options_report_the_field_without_secrets(options, error):
    with pytest.raises(ValueError, match=error) as caught:
        app_environment({"controller_ip": CONSOLE_IP, **options})
    assert "example-key" not in str(caught.value)


def test_trusted_peers_option_maps_and_validates(monkeypatch):
    manifest = yaml.safe_load((APP_DIR / "config.yaml").read_text(encoding="utf-8"))
    assert manifest["schema"]["trusted_peers"] == "str?"
    assert "trusted_peers" not in manifest["options"]

    env = app_environment({
        "controller_ip": CONSOLE_IP,
        "trusted_peers": " 198.51.100.1, , [2001:db8::1]/64 ",
    })
    assert env["KEYSTONE_CONTROLLER_TRUSTED_PEERS"] == "198.51.100.1/32,2001:db8::/64"

    for key, value in env.items():
        monkeypatch.setenv(key, value)
    cfg = load_config(APP_DIR.parents[1] / "config.example.yaml")
    assert cfg.controller.trusted_peers == ["198.51.100.1/32", "2001:db8::/64"]

    # Blank or comma-only values omit the env override so /data/config.yaml still works.
    assert "KEYSTONE_CONTROLLER_TRUSTED_PEERS" not in app_environment({
        "controller_ip": CONSOLE_IP,
        "trusted_peers": " , ",
    })
    with pytest.raises(ValueError, match="trusted_peers"):
        app_environment({"controller_ip": CONSOLE_IP, "trusted_peers": "0.0.0.0/0"})


def test_cli_wrapper_loads_runtime_env_or_options_and_preserves_overrides(tmp_path, monkeypatch):
    runtime_env = tmp_path / "keystone-ha-env.json"
    options_file = tmp_path / "options.json"
    options_file.write_text(
        json.dumps({"controller_ip": CONSOLE_IP, "ai_port": True}),
        encoding="utf-8",
    )

    # Without a runtime env file, CLI falls back to /data/options.json.
    loaded = load_cli_environment(runtime_env_path=runtime_env, options_path=options_file)
    assert loaded["KEYSTONE_CONTROLLER_HOST"] == CONSOLE_IP
    assert loaded["KEYSTONE_AIPORT_ENABLED"] == "true"

    # Once written at boot, the runtime env file takes precedence (and includes Ingress port).
    write_runtime_env(
        loaded | {"KEYSTONE_WEB_PORT": str(INGRESS_PORT)},
        path=runtime_env,
    )
    assert stat.S_IMODE(runtime_env.stat().st_mode) in (0o600, 0o640)
    assert load_cli_environment(runtime_env_path=runtime_env, options_path=options_file)[
        "KEYSTONE_WEB_PORT"
    ] == str(INGRESS_PORT)

    # Explicit base_env overrides take precedence, and /app/ha-bin is stripped from PATH.
    calls = []
    run_cli(
        ["announce", "--port", "54321"],
        runtime_env_path=runtime_env,
        options_path=options_file,
        base_env={
            "PATH": "/app/ha-bin:/usr/local/bin:/usr/bin",
            "KEYSTONE_CONTROLLER_HOST": "198.51.100.10",
            "KEYSTONE_STATE_DIR": "/data/state",
        },
        execvpe=lambda exe, argv, env: calls.append((exe, argv, env)),
        euid=10001,
    )
    assert len(calls) == 1
    exe, argv, merged = calls[0]
    assert exe.endswith("keystone")
    assert argv[1:] == ["announce", "--port", "54321"]
    assert merged["KEYSTONE_CONTROLLER_HOST"] == "198.51.100.10"
    assert merged["KEYSTONE_AIPORT_ENABLED"] == "true"
    assert merged["KEYSTONE_WEB_PORT"] == str(INGRESS_PORT)
    assert merged["PATH"] == "/usr/local/bin:/usr/bin"

    # Running as root drops privileges to the keystone user via setpriv.
    monkeypatch.setattr(
        pwd,
        "getpwnam",
        lambda name: SimpleNamespace(pw_name="keystone", pw_gid=10001, pw_dir="/data/state")
        if name == "keystone"
        else None,
    )
    root_calls = []
    run_cli(
        ["announce", "--port", "54321"],
        runtime_env_path=runtime_env,
        options_path=options_file,
        base_env={"PATH": "/app/ha-bin:/usr/local/bin", "HOME": "/root", "KEYSTONE_STATE_DIR": "/data/state"},
        execvpe=lambda exe, argv, env: root_calls.append((exe, argv, env)),
        euid=0,
        device_patterns=(str(tmp_path / "no-dri" / "renderD*"),),
    )
    assert len(root_calls) == 1
    exe, argv, merged = root_calls[0]
    assert exe == "setpriv"
    assert argv[:5] == ["setpriv", "--reuid=keystone", "--regid=keystone", "--init-groups", "--"]
    assert argv[5:] == ["/usr/local/bin/keystone", "announce", "--port", "54321"]
    assert merged["HOME"] == "/data/state"
    assert merged["KEYSTONE_CONTROLLER_HOST"] == CONSOLE_IP
    assert merged["PATH"] == "/usr/local/bin"

    # When GPU character devices exist, root privilege drop preserves their numeric GIDs.
    dri = tmp_path / "dri"
    dri.mkdir()
    (dri / "renderD129").touch()  # Regular files are ignored.
    (dri / "renderD128").symlink_to("/dev/null")
    dev_gid = os.stat("/dev/null").st_gid
    monkeypatch.setattr(os, "getgrouplist", lambda user, gid: [10001, 44])
    gpu_calls = []
    run_cli(
        ["doctor"],
        runtime_env_path=runtime_env,
        options_path=options_file,
        base_env={"PATH": "/app/ha-bin:/usr/local/bin", "KEYSTONE_STATE_DIR": "/data/state"},
        execvpe=lambda exe, argv, env: gpu_calls.append((exe, argv, env)),
        euid=0,
        device_patterns=(str(dri / "renderD*"),),
    )
    expected_groups = ",".join(str(g) for g in sorted({10001, 44, dev_gid}))
    assert gpu_calls[0][1][:5] == [
        "setpriv",
        "--reuid=keystone",
        "--regid=keystone",
        f"--groups={expected_groups}",
        "--",
    ]


def test_cli_wrapper_handles_missing_files(tmp_path):
    missing_env = tmp_path / "missing-env.json"
    missing_opts = tmp_path / "missing-options.json"
    assert load_cli_environment(runtime_env_path=missing_env, options_path=missing_opts) == {}

    # Unreadable options.json produces a clear error instead of a traceback.
    locked = tmp_path / "locked.json"
    locked.write_text("{}", encoding="utf-8")
    os.chmod(locked, 0o000)
    try:
        if os.geteuid() != 0:
            with pytest.raises(SystemExit, match="start Keystone first"):
                load_cli_environment(runtime_env_path=missing_env, options_path=locked)
    finally:
        os.chmod(locked, 0o600)

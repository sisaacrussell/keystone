import importlib.util
import os
import shlex
import shutil
import subprocess
import sys
import tomllib
import venv as python_venv
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from keystone.config import load_config
from keystone.vlm import VisionClient

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
CONTROLLER = "192.0.2.10"
PLACEHOLDER_URL = "http://192.0.2.20:11434"
VISION_URL = 'https://192.0.2.30:8080/v1?a=b&c=d|e # "📷"\\'
VISION_ENV_CASES = [
    pytest.param(
        {"KEYSTONE_VISION_BASE_URL": VISION_URL, "KEYSTONE_OLLAMA_URL": PLACEHOLDER_URL},
        "ollama",
        VISION_URL,
        id="primary",
    ),
    pytest.param({"KEYSTONE_OLLAMA_URL": VISION_URL}, "ollama", VISION_URL, id="legacy"),
    pytest.param(
        {"KEYSTONE_VISION_BASE_URL": "", "KEYSTONE_OLLAMA_URL": VISION_URL},
        "disabled",
        PLACEHOLDER_URL,
        id="primary-empty",
    ),
    pytest.param({"KEYSTONE_OLLAMA_URL": ""}, "disabled", PLACEHOLDER_URL, id="legacy-empty"),
]


@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    for name in (
        "KEYSTONE_CONTROLLER_IP",
        "KEYSTONE_CONTROLLER_HOST",
        "KEYSTONE_VISION_BASE_URL",
        "KEYSTONE_VISION_PROVIDER",
        "KEYSTONE_VISION_MODEL",
        "KEYSTONE_VISION_API_KEY",
        "KEYSTONE_OLLAMA_URL",
        "KEYSTONE_STT_ENABLED",
        "KEYSTONE_LPR_ENABLED",
        "KEYSTONE_ENHANCE_ENABLED",
        "KEYSTONE_FACES_ENABLED",
        "KEYSTONE_AIPORT_ENABLED",
        "KEYSTONE_WEB_BIND_HOST",
        "KEYSTONE_ACCEL",
        "KEYSTONE_ACCEL_FFMPEG_DEVICE",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def setup_compose(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("setup_compose", SCRIPTS / "setup-compose.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path / "config.example.yaml").write_bytes((REPO / "config.example.yaml").read_bytes())
    (tmp_path / "docker-compose.yml").write_bytes((REPO / "docker-compose.yml").read_bytes())
    monkeypatch.setattr(module, "REPO", tmp_path)
    monkeypatch.setattr(module, "subprocess", SimpleNamespace(run=Mock()))
    monkeypatch.setattr(
        "builtins.input", Mock(side_effect=AssertionError("Unexpected setup prompt"))
    )
    return module


def test_compose_setup_interactive_ollama_and_defaults(setup_compose, tmp_path, monkeypatch, capsys):
    # Controller, provider=1 (Ollama), URL, default model, Enter x5 for feature defaults + Enter for LAN dashboard (N).
    prompt = Mock(side_effect=[CONTROLLER, "1", VISION_URL, "", "", "", "", "", "", ""])
    monkeypatch.setattr("builtins.input", prompt)

    setup_compose.main()

    config = load_config(tmp_path / "config.yaml")
    assert config.controller.host == CONTROLLER
    assert config.vision.provider == "ollama"
    assert config.vision.base_url == VISION_URL
    assert config.vision.model == "qwen3.5:9b"
    assert config.stt.enabled is True
    assert config.lpr.enabled is True
    assert config.enhance.enabled is True
    assert config.faces.enabled is False
    assert config.aiport.enabled is False
    assert config.web.bind_host == "127.0.0.1"

    output = capsys.readouterr().out
    assert "✓ Find Anything search" in output
    assert "✓ Event descriptions" in output
    assert "✓ Speech-to-Text transcripts" in output
    assert "✓ License plate recognition" in output
    assert "✓ Enhance Face" in output
    assert "✗ Face recognition" in output
    assert "✗ Virtual AI Port" in output
    assert "Basic Object Recognition, AI Summary, Speech-to-Text" in output
    assert "Legacy Camera Enhancement → License Plate Recognition" in output
    assert "docker compose up -d" in output
    assert "http://127.0.0.1:8088" in output


def test_compose_setup_interactive_openai_compatible_and_opt_ins(
    setup_compose, tmp_path, monkeypatch, capsys
):
    # Controller, provider=2 (openai-compatible), URL, model, API key,
    # features: stt=n, lpr=n, enhance=y, faces=y, aiport=y, expose dashboard=y.
    answers = [
        CONTROLLER,
        "2",
        "http://192.0.2.30:1234/v1",
        "qwen3-vl-8b",
        "sk-local-test",
        "n",
        "n",
        "y",
        "y",
        "y",
        "y",
    ]
    monkeypatch.setattr("builtins.input", Mock(side_effect=answers))
    monkeypatch.setattr(setup_compose, "tcp_port_in_use", lambda port: port == 443)
    monkeypatch.setattr(setup_compose, "docker_compose_cmd", lambda _env: "sudo docker compose")

    setup_compose.main()

    config = load_config(tmp_path / "config.yaml")
    assert config.vision.provider == "openai-compatible"
    assert config.vision.base_url == "http://192.0.2.30:1234/v1"
    assert config.vision.model == "qwen3-vl-8b"
    assert config.vision.api_key == "sk-local-test"
    assert config.stt.enabled is False
    assert config.lpr.enabled is False
    assert config.enhance.enabled is True
    assert config.faces.enabled is True
    assert config.aiport.enabled is True
    assert config.web.bind_host == "0.0.0.0"

    output = capsys.readouterr().out
    assert "✓ Face recognition" in output
    assert "✓ Virtual AI Port" in output
    assert "✗ Speech-to-Text transcripts" in output
    assert "Warning: TCP port 443 is already in use" in output
    assert "sudo docker compose up -d" in output
    assert "adopt the AI Port" in output
    assert "Legacy Camera Enhancement → Face Recognition" in output
    assert "http://<host-ip>:8088 (exposed on LAN without login)" in output


@pytest.mark.parametrize(
    ("choice", "provider", "expected_url", "expected_model"),
    [
        ("3", "openai", "https://api.openai.com/v1", "gpt-4o-mini"),
        ("4", "anthropic", "https://api.anthropic.com/v1", "claude-haiku-4-5"),
    ],
)
def test_compose_setup_interactive_cloud_providers(
    setup_compose, tmp_path, monkeypatch, choice, provider, expected_url, expected_model
):
    answers = [CONTROLLER, choice, "test-api-key", "", "", "", "", "", "", ""]
    monkeypatch.setattr("builtins.input", Mock(side_effect=answers))

    setup_compose.main()

    config = load_config(tmp_path / "config.yaml")
    assert config.vision.provider == provider
    assert config.vision.base_url == expected_url
    assert config.vision.model == expected_model
    assert config.vision.api_key == "test-api-key"


@pytest.mark.parametrize(
    "answers",
    [
        [CONTROLLER, "5", "", "", "", "", "", ""],
        [CONTROLLER, "1", "", "", "", "", "", "", ""],
        [CONTROLLER, EOFError],
    ],
    ids=["menu-skip", "ollama-enter", "eof"],
)
def test_compose_setup_without_vision(setup_compose, tmp_path, monkeypatch, capsys, answers):
    monkeypatch.setattr("builtins.input", Mock(side_effect=answers))

    setup_compose.main()

    config = load_config(tmp_path / "config.yaml")
    assert config.controller.host == CONTROLLER
    assert config.vision.provider == "disabled"
    assert not VisionClient(config.vision).enabled
    output = capsys.readouterr().out
    assert "✗ Event descriptions" in output
    assert "Find Anything" in output
    assert "docker compose up -d" in output


def test_compose_setup_rejects_invalid_vision_inputs(setup_compose, tmp_path, monkeypatch):
    monkeypatch.setattr("builtins.input", Mock(side_effect=[CONTROLLER, "1", "ftp://192.0.2.30"]))
    with pytest.raises(SystemExit, match=r"vision server URL must start with http:// or https://"):
        setup_compose.main()
    assert not (tmp_path / "config.yaml").exists()

    monkeypatch.setattr("builtins.input", Mock(side_effect=[CONTROLLER, "9"]))
    with pytest.raises(SystemExit, match=r"Enter 1-5"):
        setup_compose.main()
    assert not (tmp_path / "config.yaml").exists()


def test_compose_setup_builtin_openvino_model(setup_compose, tmp_path, monkeypatch, capsys):
    fetched: list[str] = []
    monkeypatch.setattr(
        setup_compose, "fetch_repo_file", lambda rel: fetched.append(rel) or (REPO / rel).read_text(encoding="utf-8")
    )
    monkeypatch.setattr(setup_compose, "docker_compose_cmd", lambda environ: "sudo docker compose")
    monkeypatch.setattr(setup_compose, "render_device_gid", lambda: 109)  # a host with an Intel render node
    monkeypatch.setattr("builtins.input", Mock(side_effect=[CONTROLLER, "openvino", "2B", "", "", "", "", "", ""]))
    setup_compose.main()
    config = load_config(tmp_path / "config.yaml")
    assert (config.vision.provider, config.vision.model) == ("openvino", "qwen3-vl-2b")
    # Standalone setup fetches the Intel override, and the start step uses the chosen compose command.
    assert fetched == ["docker-compose.intel.yml"]
    assert (tmp_path / "docker-compose.intel.yml").read_text(encoding="utf-8") == (
        REPO / "docker-compose.intel.yml"
    ).read_text(encoding="utf-8")
    start = "sudo docker compose -f docker-compose.yml -f docker-compose.intel.yml up -d"
    assert f"Start Keystone: {start}" in capsys.readouterr().out

    setup_compose.main()  # rerun with the config kept: same start command, nothing fetched again
    assert f"Run {start} to start Keystone." in capsys.readouterr().out
    assert fetched == ["docker-compose.intel.yml"]
    (tmp_path / "docker-compose.intel.yml").unlink()

    # A kept provider counts in any case (Config lowercases it), and the command names the compose file present.
    config_text = (tmp_path / "config.yaml").read_text(encoding="utf-8")
    assert "provider: openvino" in config_text
    (tmp_path / "config.yaml").write_text(config_text.replace("provider: openvino", "provider: OpenVINO"), encoding="utf-8")
    (tmp_path / "docker-compose.yml").rename(tmp_path / "compose.yaml")
    setup_compose.main()
    out = capsys.readouterr().out
    assert "Run sudo docker compose -f compose.yaml -f docker-compose.intel.yml up -d to start Keystone." in out
    assert fetched == ["docker-compose.intel.yml"] * 2
    assert not (tmp_path / "docker-compose.yml").exists()
    (tmp_path / "compose.yaml").rename(tmp_path / "docker-compose.yml")
    (tmp_path / "docker-compose.intel.yml").unlink()

    # Without a render node, Docker would refuse the Intel override's /dev/dri: use the -intel image alone.
    monkeypatch.setattr(setup_compose, "render_device_gid", lambda: None)
    setup_compose.main()
    out = capsys.readouterr().out
    assert "Run sudo docker compose -f docker-compose.yml -f docker-compose.openvino-cpu.yml up -d to start" in out
    assert fetched[-1] == "docker-compose.openvino-cpu.yml" and not (tmp_path / "docker-compose.intel.yml").exists()
    cpu_override = (tmp_path / "docker-compose.openvino-cpu.yml").read_text(encoding="utf-8")
    assert "/dev/dri:" not in cpu_override and "keystone:${KEYSTONE_IMAGE_TAG:-latest}-intel" in cpu_override
    (tmp_path / "docker-compose.openvino-cpu.yml").unlink()

    (tmp_path / "config.yaml").unlink()
    with monkeypatch.context() as setup_vars:
        setup_vars.setenv("KEYSTONE_CONTROLLER_IP", CONTROLLER)
        setup_vars.setenv("KEYSTONE_VISION_PROVIDER", "openvino")
        setup_compose.main()
    assert load_config(tmp_path / "config.yaml").vision.model == "qwen3-vl-4b"

    (tmp_path / "config.yaml").unlink()
    (tmp_path / ".env").unlink()
    monkeypatch.setattr("builtins.input", Mock(side_effect=[CONTROLLER, "openvino", "70b"]))
    with pytest.raises(SystemExit, match="2b, 4b or 8b"):
        setup_compose.main()


def test_compose_rerun_preserves_existing_files(setup_compose, tmp_path):
    files = {
        tmp_path / ".env": f"KEYSTONE_CONTROLLER_IP={CONTROLLER}\nKEYSTONE_CONFIG_GID=10001\n",
        tmp_path / "config.yaml": "# Operator settings\nvision:\n  provider: disabled\n",
    }
    for path, contents in files.items():
        path.write_text(contents, encoding="utf-8")

    setup_compose.main()

    for path, contents in files.items():
        assert path.read_text(encoding="utf-8") == contents


@pytest.mark.parametrize(("vision_env", "provider", "base_url"), VISION_ENV_CASES)
def test_compose_setup_from_env(
    setup_compose, tmp_path, monkeypatch, capsys, vision_env, provider, base_url
):
    with monkeypatch.context() as setup_vars:
        setup_vars.setenv("KEYSTONE_CONTROLLER_IP", CONTROLLER)
        for name, value in vision_env.items():
            setup_vars.setenv(name, value)
        setup_compose.main()

    output = capsys.readouterr().out
    if provider == "disabled":
        assert "Basic Understanding → Object Indexing" in output
    else:
        assert "Basic Understanding — toggle it Off then On" in output

    # Read the generated YAML without load_config's runtime environment override.
    config = load_config(tmp_path / "config.yaml")
    assert config.controller.host == CONTROLLER
    assert config.vision.provider == provider
    assert config.vision.base_url == base_url
    assert config.stt.enabled is False
    assert config.lpr.enabled is False
    assert config.enhance.enabled is False
    assert config.faces.enabled is False
    assert config.aiport.enabled is False
    env_lines = (tmp_path / ".env").read_text(encoding="utf-8").splitlines()
    assert f"KEYSTONE_CONTROLLER_IP={CONTROLLER}" in env_lines


def test_compose_setup_from_env_with_features_and_cloud_provider(
    setup_compose, tmp_path, monkeypatch
):
    with monkeypatch.context() as setup_vars:
        setup_vars.setenv("KEYSTONE_CONTROLLER_IP", CONTROLLER)
        setup_vars.setenv("KEYSTONE_VISION_PROVIDER", "anthropic")
        setup_vars.setenv("KEYSTONE_VISION_API_KEY", "sk-ant-test")
        setup_vars.setenv("KEYSTONE_STT_ENABLED", "true")
        setup_vars.setenv("KEYSTONE_LPR_ENABLED", "true")
        setup_vars.setenv("KEYSTONE_ENHANCE_ENABLED", "true")
        setup_vars.setenv("KEYSTONE_FACES_ENABLED", "true")
        setup_vars.setenv("KEYSTONE_AIPORT_ENABLED", "true")
        setup_vars.setenv("KEYSTONE_WEB_BIND_HOST", "0.0.0.0")
        setup_compose.main()

    config = load_config(tmp_path / "config.yaml")
    assert config.vision.provider == "anthropic"
    assert config.vision.base_url == "https://api.anthropic.com/v1"
    assert config.vision.model == "claude-haiku-4-5"
    assert config.vision.api_key == "sk-ant-test"
    assert config.stt.enabled is True
    assert config.lpr.enabled is True
    assert config.enhance.enabled is True
    assert config.faces.enabled is True
    assert config.aiport.enabled is True
    assert config.web.bind_host == "0.0.0.0"


def test_compose_setup_web_bind_host_ipv6_and_validation(
    setup_compose, tmp_path, monkeypatch, capsys
):
    with monkeypatch.context() as setup_vars:
        setup_vars.setenv("KEYSTONE_CONTROLLER_IP", CONTROLLER)
        setup_vars.setenv("KEYSTONE_VISION_PROVIDER", "disabled")
        setup_vars.setenv("KEYSTONE_WEB_BIND_HOST", "::")
        setup_compose.main()
    assert load_config(tmp_path / "config.yaml").web.bind_host == "::"

    # Custom web.port in local template is reflected in summary URL.
    (tmp_path / "config.yaml").unlink()
    template = (tmp_path / "config.example.yaml").read_text(encoding="utf-8")
    (tmp_path / "config.example.yaml").write_text(
        template.replace("  port: 8088", "  port: 9000", 1), encoding="utf-8"
    )
    capsys.readouterr()
    with monkeypatch.context() as setup_vars:
        setup_vars.setenv("KEYSTONE_CONTROLLER_IP", CONTROLLER)
        setup_vars.setenv("KEYSTONE_VISION_PROVIDER", "disabled")
        setup_vars.setenv("KEYSTONE_WEB_BIND_HOST", "0.0.0.0")
        setup_compose.main()
    assert "http://<host-ip>:9000 (exposed on LAN without login)" in capsys.readouterr().out

    # Local template omitting optional web: section still succeeds for default and LAN binds.
    (tmp_path / "config.yaml").unlink()
    no_web_template = template.partition("\nweb:\n")[0] + "\n"
    (tmp_path / "config.example.yaml").write_text(no_web_template, encoding="utf-8")
    with monkeypatch.context() as setup_vars:
        setup_vars.setenv("KEYSTONE_CONTROLLER_IP", CONTROLLER)
        setup_vars.setenv("KEYSTONE_VISION_PROVIDER", "disabled")
        setup_compose.main()
    assert load_config(tmp_path / "config.yaml").web.bind_host == "127.0.0.1"

    (tmp_path / "config.yaml").unlink()
    with monkeypatch.context() as setup_vars:
        setup_vars.setenv("KEYSTONE_CONTROLLER_IP", CONTROLLER)
        setup_vars.setenv("KEYSTONE_VISION_PROVIDER", "disabled")
        setup_vars.setenv("KEYSTONE_WEB_BIND_HOST", "0.0.0.0")
        setup_compose.main()
    assert load_config(tmp_path / "config.yaml").web.bind_host == "0.0.0.0"

    (tmp_path / "config.yaml").unlink()
    with monkeypatch.context() as setup_vars:
        setup_vars.setenv("KEYSTONE_CONTROLLER_IP", CONTROLLER)
        setup_vars.setenv("KEYSTONE_VISION_PROVIDER", "disabled")
        setup_vars.setenv("KEYSTONE_WEB_BIND_HOST", "not-an-ip")
        with pytest.raises(SystemExit, match="Invalid KEYSTONE_WEB_BIND_HOST"):
            setup_compose.main()


def test_compose_setup_cloud_ignores_legacy_ollama_url_and_requires_api_key(
    setup_compose, tmp_path, monkeypatch
):
    # C1: legacy KEYSTONE_OLLAMA_URL must not receive cloud credentials.
    with monkeypatch.context() as setup_vars:
        setup_vars.setenv("KEYSTONE_CONTROLLER_IP", CONTROLLER)
        setup_vars.setenv("KEYSTONE_VISION_PROVIDER", "openai")
        setup_vars.setenv("KEYSTONE_VISION_API_KEY", "sk-cloud-secret")
        setup_vars.setenv("KEYSTONE_OLLAMA_URL", "http://192.0.2.99:11434")
        setup_compose.main()

    config = load_config(tmp_path / "config.yaml")
    assert config.vision.provider == "openai"
    assert config.vision.base_url == "https://api.openai.com/v1"
    assert config.vision.api_key == "sk-cloud-secret"

    # C4: non-interactive cloud provider without an API key fails fast.
    (tmp_path / "config.yaml").unlink()
    with monkeypatch.context() as setup_vars:
        setup_vars.setenv("KEYSTONE_CONTROLLER_IP", CONTROLLER)
        setup_vars.setenv("KEYSTONE_VISION_PROVIDER", "openai")
        with pytest.raises(SystemExit, match="KEYSTONE_VISION_API_KEY is required"):
            setup_compose.main()
    assert not (tmp_path / "config.yaml").exists()


def test_compose_setup_inserts_api_key_when_template_lacks_it_and_reports_template_model(
    setup_compose, tmp_path, monkeypatch, capsys
):
    # C3 + C7: older template (like v0.1.1) with no api_key comment and a custom default model.
    template = (tmp_path / "config.example.yaml").read_text(encoding="utf-8")
    template = "\n".join(line for line in template.splitlines() if "api_key:" not in line) + "\n"
    template = template.replace("  model: qwen3.5:9b", "  model: qwen3.5:4b", 1)
    (tmp_path / "config.example.yaml").write_text(template, encoding="utf-8")

    with monkeypatch.context() as setup_vars:
        setup_vars.setenv("KEYSTONE_CONTROLLER_IP", CONTROLLER)
        setup_vars.setenv("KEYSTONE_VISION_PROVIDER", "ollama")
        setup_vars.setenv("KEYSTONE_VISION_BASE_URL", "http://192.0.2.30:11434")
        setup_vars.setenv("KEYSTONE_VISION_API_KEY", "sk-inserted")
        setup_compose.main()

    config = load_config(tmp_path / "config.yaml")
    assert config.vision.model == "qwen3.5:4b"
    assert config.vision.api_key == "sk-inserted"
    output = capsys.readouterr().out
    assert "(ollama / qwen3.5:4b)" in output


@pytest.mark.parametrize("script", ["install.sh", "proxmox-lxc.sh"])
def test_shell_setup_syntax(script):
    subprocess.run(["bash", "-n", SCRIPTS / script], check=True)


def _make_fake_venv(tmp_path: Path) -> Path:
    fake_venv = tmp_path / "venv"
    bin_dir = fake_venv / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    wrapper = bin_dir / "python"
    wrapper.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} \"$@\"\n", encoding="utf-8")
    wrapper.chmod(0o755)
    return fake_venv


def _source_install_lib() -> str:
    return (
        f"KEYSTONE_INSTALL_LIB_ONLY=1\n"
        f"source {shlex.quote(str(SCRIPTS / 'install.sh'))}\n"
        f"unset KEYSTONE_INSTALL_LIB_ONLY\n"
    )


def _fake_intel_gpu(tmp_path):
    dri = tmp_path / "dev/dri"
    drm = tmp_path / "sys/class/drm"
    dri.mkdir(parents=True)
    for node in ("renderD128", "renderD129", "card1"):
        (dri / node).touch()
    for node, vendor in (("renderD128", "0x1002"), ("renderD129", "0x8086")):
        device = drm / node / "device"
        device.mkdir(parents=True)
        (device / "vendor").write_text(vendor + "\n", encoding="utf-8")
    (drm / "renderD129/device/drm/card1").mkdir(parents=True)
    return dri, drm


@pytest.mark.parametrize(("architecture", "found"), [("x86_64", True), ("aarch64", False)])
def test_detect_intel_render_node(tmp_path, architecture, found):
    dri, drm = _fake_intel_gpu(tmp_path)
    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", _source_install_lib() + r'''
uname() { printf 'Linux %s\n' "$ARCH"; }
keystone_intel_render_node "$1" "$2"
''', "bash", str(dri), str(drm)],
        env={**os.environ, "ARCH": architecture},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == (0 if found else 1)
    assert result.stdout.strip() == (str(dri / "renderD129") if found else "")


def _resolve_accel(script: str, *, platform: str, mode: str) -> subprocess.CompletedProcess[str]:
    """Run install.sh's accel selection with ``uname -sm`` faked; stdout is the chosen accel_mode."""
    return subprocess.run(
        ["bash", "-euo", "pipefail", "-c", _source_install_lib() + r'''
uname() { printf '%s\n' "$PLATFORM"; }
''' + script + r'''
printf '%s\n' "$accel_mode"
'''],
        env={**os.environ, "PLATFORM": platform, "KEYSTONE_ACCEL": mode},
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    ("platform", "mode", "expected"), [
        ("Linux aarch64", "cuda", "cuda"),
        ("Linux x86_64", "auto", "intel"),
        ("Darwin arm64", "auto", "cpu"),
        ("Darwin arm64", "cuda", ""),
    ],
)
def test_native_accel_selection_by_platform(platform, mode, expected):
    result = _resolve_accel(
        'keystone_intel_render_node() { [ "$PLATFORM" = "Linux x86_64" ] && echo /dev/dri/renderD128; }\n'
        "keystone_resolve_accel 0 false false",
        platform=platform, mode=mode,
    )
    assert result.returncode == (0 if expected else 1)
    assert result.stdout.strip() == expected
    if not expected:
        assert "CUDA installation requires Linux" in result.stderr


@pytest.mark.parametrize(
    ("mode", "expected", "error"), [
        ("", "intel", ""),
        ("auto", "intel", ""),
        ("openvino", "intel", ""),
        ("cpu", "", "vision.provider openvino needs the OpenVINO packages, which KEYSTONE_ACCEL=cpu would remove"),
        ("cuda", "", "vision.provider openvino needs the OpenVINO packages, which KEYSTONE_ACCEL=cuda would remove"),
        ("rocm", "", "Invalid KEYSTONE_ACCEL: 'rocm'"),
    ],
)
def test_native_accel_for_the_builtin_caption_model(mode, expected, error):
    result = _resolve_accel(
        "keystone_intel_render_node() { return 1; }\nvision_provider=openvino\nkeystone_resolve_accel 0 false true",
        platform="Linux x86_64", mode=mode,
    )
    assert result.returncode == (0 if expected else 1)
    assert result.stdout.strip() == expected
    assert error in result.stderr


def _trace_native_pip(venv):
    pip = venv / "bin/pip"
    pip.write_text(
        '#!/bin/sh\n'
        'if [ "$1" = show ]; then\n'
        '  shift\n'
        '  for pkg do\n'
        '    case " ${PREINSTALLED:-} " in *" $pkg "*) exit 0;; esac\n'
        '  done\n'
        '  exit 1\n'
        'fi\n'
        'printf "pip %s\\n" "$*" >>"$TRACE"\n'
        'if [ "$1" = "${FAILING_COMMAND:-}" ]; then exit 1; fi\n'
        'if [ "$1" = wheel ]; then\n'
        '  case " $* " in\n'
        '    *" --no-deps $SRC_DIR "*|*" $SRC_DIR[mqtt] "*) mkdir -p "$5" && touch "$5/keystone-test.whl";;\n'
        '  esac\n'
        'fi\n',
        encoding="utf-8",
    )
    pip.chmod(0o755)


@pytest.mark.parametrize(
    ("mode", "preinstalled", "expected"), [
        ("", "", "cpu"),
        ("auto", "", "cpu"),
        ("intel", "", "intel"),
        ("openvino", "", "intel"),
        ("", "onnxruntime-openvino", "intel"),
        ("auto", "onnxruntime-openvino", "intel"),
        ("cpu", "onnxruntime-openvino", "cpu"),
        ("cuda", "", "cuda"),
        ("", "onnxruntime-gpu", "cuda"),
        ("auto", "onnxruntime-gpu onnxruntime", "cuda"),
        ("cuda", "onnxruntime-openvino", "cuda"),
        ("cpu", "onnxruntime-gpu onnxruntime", "cpu"),
        ("intel", "onnxruntime-gpu", "intel"),
        ("", "onnxruntime-gpu onnxruntime-openvino", "intel"),
    ],
)
def test_native_install_selects_onnx_runtime_and_device_groups(tmp_path, mode, preinstalled, expected):
    installer = (SCRIPTS / "install.sh").read_text(encoding="utf-8")
    marker = '\n[ -x "$VENV/bin/python" ]'
    _, start, tail = installer.partition(marker)
    body, end, _ = tail.partition("\n# Read settings back through Keystone's own loader")
    assert start and end
    cuda_lib_dirs = []
    if expected == "cuda":
        venv = tmp_path / "venv"
        python_venv.EnvBuilder().create(venv)
        site_packages = Path(subprocess.check_output(
            [venv / "bin/python", "-I", "-c", 'import sysconfig; print(sysconfig.get_path("purelib"))'],
            text=True,
        ).strip())
        if preinstalled != "onnxruntime-gpu":  # Also cover system-wide CUDA libraries.
            for package in ("cu13", "cudnn"):
                lib_dir = site_packages / "nvidia" / package / "lib"
                lib_dir.mkdir(parents=True)
                cuda_lib_dirs.append(str(lib_dir))
        if "onnxruntime-gpu" in preinstalled:
            metadata_dir = site_packages / "onnxruntime_gpu-1.26.0.dist-info"
            metadata_dir.mkdir()
            (metadata_dir / "METADATA").write_text(
                "Name: onnxruntime-gpu\nVersion: 1.26.0\n", encoding="utf-8",
            )
    else:
        venv = _make_fake_venv(tmp_path)
    _trace_native_pip(venv)
    config_path = tmp_path / "config.yaml"
    original = f'controller:\n  host: "{CONTROLLER}"\n# Keep existing settings verbatim.\n'
    if preinstalled:
        config_path.write_text(original, encoding="utf-8")

    trace = tmp_path / "trace"
    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", _source_install_lib() + r'''
uname() { echo "Linux x86_64"; }
ask() { die "Unexpected prompt"; }
keystone_intel_render_node() { return 1; }
apt-cache() {
    if [ "$2" = libze-intel-gpu1 ]; then echo "  Candidate: (none)"
    else echo "  Candidate: 1"; fi
}
apt-get() { printf 'apt-get %s\n' "$*" >>"$TRACE"; }
getent() { [ "$1" = group ]; }
install() { mkdir -p "${@: -1}"; }
runuser() { shift 3; "$@"; }
usermod() { printf 'usermod %s\n' "$*" >>"$TRACE"; }
write_if_changed() { cat >"$1"; }
''' + start + body + "\nwrite_unit\n"],
        env={
            **os.environ,
            **({"KEYSTONE_ACCEL": mode} if mode else {}),
            "PREINSTALLED": preinstalled,
            "PYTHONPATH": str(Path(yaml.__file__).parent.parent),
            "TRACE": str(trace),
            "VENV": str(venv),
            "SRC_DIR": str(REPO),
            "CONFIG": str(config_path),
            "STATE_DIR": str(tmp_path / "state"),
            "UNIT": str(tmp_path / "keystone.service"),
            "ADMIN_URL": "postgresql:///postgres",
            "device_enabled": "1",
            "KEYSTONE_CONTROLLER_IP": CONTROLLER,
            "KEYSTONE_VISION_PROVIDER": "disabled",
        },
        capture_output=True,
        text=True,
        check=True,
    )

    base_install = f"pip install --quiet --disable-pip-version-check --upgrade {REPO}[mqtt]"
    actions = trace.read_text(encoding="utf-8").splitlines()
    unit = (tmp_path / "keystone.service").read_text(encoding="utf-8")
    assert "User=keystone\n" in unit
    assert "NoNewPrivileges=true\n" in unit
    assert ('Environment="LD_LIBRARY_PATH=' in unit) == bool(cuda_lib_dirs)
    with (REPO / "pyproject.toml").open("rb") as file:
        project = tomllib.load(file)["project"]
    app_deps = " ".join(
        req for req in project["dependencies"] + project["optional-dependencies"]["mqtt"]
        if not req.startswith("onnxruntime")
    )
    if expected == "intel":
        driver_install, *actions = actions
        assert driver_install == (
            "apt-get install -y -qq --no-install-recommends "
            "intel-media-va-driver intel-opencl-icd ocl-icd-libopencl1 libva-drm2 libze1"
        )
    if expected == "cpu" and "onnxruntime-gpu" in preinstalled:
        prep, uninstall, *actions = actions
        assert prep.startswith("pip wheel --quiet --disable-pip-version-check --wheel-dir ")
        assert prep.endswith(f" {REPO}[mqtt]")
        wheel_dir = prep.split("--wheel-dir ", 1)[1].split(" ", 1)[0]
        assert not Path(wheel_dir).exists()
        assert uninstall == "pip uninstall -y keystone onnxruntime onnxruntime-gpu"
        base_install = (
            "pip install --quiet --disable-pip-version-check --upgrade --no-index "
            f"--find-links {wheel_dir} {wheel_dir}/keystone-test.whl[mqtt]"
        )
    if expected == "intel":
        openvino_deps = " ".join(project["optional-dependencies"]["openvino"])
        stage, *actions = actions
        assert stage.startswith("pip wheel --quiet --disable-pip-version-check --wheel-dir ")
        wheel_dir = stage.split("--wheel-dir ", 1)[1].split(" ", 1)[0]
        assert stage.endswith(f" {openvino_deps} {app_deps}")
        cleanup = [
            pkg for pkg in ("onnxruntime-gpu", "onnxruntime-openvino")
            if "onnxruntime-gpu" in preinstalled and pkg in preinstalled.split()
        ]
        assert actions == [
            f"pip wheel --quiet --disable-pip-version-check --wheel-dir {wheel_dir} --no-deps {REPO}",
            *([f"pip uninstall -y --quiet {' '.join(cleanup)}"] if cleanup else []),
            f"pip install --quiet --disable-pip-version-check --no-index --find-links {wheel_dir} {app_deps} {openvino_deps}",
            f"pip install --quiet --disable-pip-version-check --no-index --no-deps {wheel_dir}/keystone-test.whl",
            "usermod -aG render keystone",
            "usermod -aG video keystone",
        ]
        assert not Path(wheel_dir).exists()
        assert "libze-intel-gpu1 is unavailable" in result.stderr
        assert "SupplementaryGroups=render video\n" in unit
        assert (tmp_path / "state/intel/openvino_telemetry").read_text(encoding="ascii") == "0\n"
    elif expected == "cuda":
        cleanup = []
        cuda_install = []
        if mode == "cuda" or "onnxruntime" in preinstalled.split():
            download, *actions = actions
            assert download.startswith("pip download --quiet --disable-pip-version-check --only-binary=:all: --dest ")
            reqs = (
                f"-r {REPO / 'docker/cuda-requirements.txt'}" if mode == "cuda"
                else "--no-deps onnxruntime-gpu==1.26.0"
            )
            assert download.endswith(f" {reqs}")
            cuda_dir = Path(download.split("--dest ", 1)[1].split(" ", 1)[0])
            cleanup = [
                pkg for pkg in ("onnxruntime", "onnxruntime-gpu", "onnxruntime-openvino")
                if pkg in preinstalled.split()
            ]
            cuda_install = [f"pip install --quiet --disable-pip-version-check --no-index --find-links {cuda_dir} {reqs}"]
        stage = actions[0]
        assert stage.startswith("pip wheel --quiet --disable-pip-version-check --wheel-dir ")
        app_dir = Path(stage.split("--wheel-dir ", 1)[1].split(" ", 1)[0])
        if cuda_install:
            assert cuda_dir == app_dir.parent / "cuda"
        assert actions == [
            f"pip wheel --quiet --disable-pip-version-check --wheel-dir {app_dir} {app_deps}",
            f"pip wheel --quiet --disable-pip-version-check --wheel-dir {app_dir} --no-deps {REPO}",
            *([f"pip uninstall -y --quiet {' '.join(cleanup)}"] if cleanup else []),
            f"pip install --quiet --disable-pip-version-check --no-index --find-links {app_dir} {app_deps}",
            *cuda_install,
            f"pip install --quiet --disable-pip-version-check --no-index --no-deps {app_dir}/keystone-test.whl",
        ]
        assert not app_dir.parent.exists()
        if cuda_lib_dirs:
            assert f'Environment="LD_LIBRARY_PATH={":".join(cuda_lib_dirs)}"\n' in unit
    else:
        cleanup_openvino = (
            ["pip uninstall -y onnxruntime onnxruntime-openvino openvino openvino-telemetry openvino-genai openvino-tokenizers"]
            if preinstalled == "onnxruntime-openvino" else []
        )
        assert actions == [*cleanup_openvino, base_install]
        assert "SupplementaryGroups=" not in unit
        assert not (tmp_path / "state/intel/openvino_telemetry").exists()
    if preinstalled:
        assert config_path.read_text(encoding="utf-8") == original
    else:
        acceleration = load_config(config_path).acceleration
        assert acceleration.ffmpeg_hwaccel == "auto"
        assert acceleration.provider == ("cuda" if expected == "cuda" else "auto")


@pytest.mark.parametrize(
    ("installed_pkgs", "supports_drivers_only", "driver_script_rc"),
    [
        pytest.param("", True, 0, id="trixie-fresh"),
        pytest.param("intel-opencl-icd libze-intel-gpu1", True, 0, id="trixie-already-installed"),
        pytest.param("", False, 0, id="trixie-older-ref"),
        pytest.param("", True, 1, id="trixie-driver-script-fails"),
    ],
)
def test_install_intel_drivers_uses_release_debs_when_apt_lacks_opencl(
    tmp_path, installed_pkgs, supports_drivers_only, driver_script_rc
):
    src_dir = tmp_path / "src"
    driver_script = src_dir / "docker/install-intel.sh"
    driver_script.parent.mkdir(parents=True)
    driver_script.write_text(
        "#!/bin/sh\n# --drivers-only\n" if supports_drivers_only else "#!/bin/sh\necho old\n",
        encoding="utf-8",
    )
    trace = tmp_path / "trace"
    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", _source_install_lib() + r'''
uname() { echo "Linux x86_64"; }
apt-cache() {
    case "$2" in
        intel-opencl-icd | libze-intel-gpu1) echo "  Candidate: (none)" ;;
        *) echo "  Candidate: 1" ;;
    esac
}
dpkg-query() {
    local pkg=${@: -1}
    case " $INSTALLED_PKGS " in
        *" $pkg "*) echo "install ok installed" ;;
        *) return 1 ;;
    esac
}
sh() {
    printf 'sh %s\n' "$*" >>"$TRACE"
    return "$DRIVER_SCRIPT_RC"
}
apt-get() { printf 'apt-get %s\n' "$*" >>"$TRACE"; }
install_intel_drivers
'''],
        env={
            **os.environ,
            "SRC_DIR": str(src_dir),
            "TRACE": str(trace),
            "INSTALLED_PKGS": installed_pkgs,
            "DRIVER_SCRIPT_RC": str(driver_script_rc),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    actions = trace.read_text(encoding="utf-8").splitlines() if trace.exists() else []
    if driver_script_rc != 0:
        assert result.returncode != 0
        assert actions == [f"sh {driver_script} --drivers-only"]
        assert "Could not install Intel GPU compute drivers" in result.stderr
    elif installed_pkgs:
        assert result.returncode == 0, result.stderr
        assert actions == [
            "apt-get install -y -qq --no-install-recommends "
            "intel-media-va-driver ocl-icd-libopencl1 libva-drm2 libze1"
        ]
        assert "is unavailable" not in result.stderr
    elif supports_drivers_only:
        assert result.returncode == 0, result.stderr
        assert actions == [f"sh {driver_script} --drivers-only"]
    else:
        assert result.returncode == 0, result.stderr
        assert actions == [
            "apt-get install -y -qq --no-install-recommends "
            "intel-media-va-driver ocl-icd-libopencl1 libva-drm2 libze1"
        ]
        assert "does not support --drivers-only" in result.stderr
        assert "KEYSTONE_REF=main" in result.stderr


def test_native_install_cpu_cleans_up_lingering_openvino_packages(tmp_path):
    venv = _make_fake_venv(tmp_path)
    pip = venv / "bin/pip"
    pip.write_text(
        '#!/bin/sh\n'
        'if [ "$1" = show ]; then\n'
        '  shift\n'
        '  for pkg in "$@"; do [ "$pkg" = openvino ] && exit 0; done\n'
        '  exit 1\n'
        'fi\n'
        'printf "pip %s\\n" "$*" >>"$TRACE"\n',
        encoding="utf-8",
    )
    pip.chmod(0o755)
    trace = tmp_path / "trace"
    subprocess.run(
        ["bash", "-euo", "pipefail", "-c", _source_install_lib() + "\ninstall_keystone_packages\n"],
        env={
            **os.environ,
            "TRACE": str(trace),
            "VENV": str(venv),
            "SRC_DIR": str(REPO),
            "accel_mode": "cpu",
            "has_openvino": "false",
            "has_cuda": "false",
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert trace.read_text(encoding="utf-8").splitlines() == [
        "pip uninstall -y openvino openvino-telemetry openvino-genai openvino-tokenizers",
        f"pip install --quiet --disable-pip-version-check --upgrade {REPO}[mqtt]",
    ]


@pytest.mark.parametrize("mode", ["", "cpu"])
def test_native_upgrade_keeps_openvino_for_the_builtin_caption_model(tmp_path, mode):
    """An upgrade keeps config.yaml, so its vision.provider must still pull in the OpenVINO packages."""
    installer = (SCRIPTS / "install.sh").read_text(encoding="utf-8")
    _, start, tail = installer.partition('\n[ -x "$VENV/bin/python" ]')
    body, end, _ = tail.partition("\n# Read settings back through Keystone's own loader")
    assert start and end
    venv = _make_fake_venv(tmp_path)
    _trace_native_pip(venv)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(f'controller:\n  host: "{CONTROLLER}"\nvision:\n  provider: openvino\n', encoding="utf-8")
    trace = tmp_path / "trace"
    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", _source_install_lib() + r'''
uname() { echo "Linux x86_64"; }
ask() { die "Unexpected prompt"; }
keystone_intel_render_node() { return 1; }
apt-cache() {
    if [ "$2" = libze-intel-gpu1 ]; then echo "  Candidate: (none)"
    else echo "  Candidate: 1"; fi
}
apt-get() { printf 'apt-get %s\n' "$*" >>"$TRACE"; }
getent() { [ "$1" = group ]; }
install() { mkdir -p "${@: -1}"; }
runuser() { shift 3; "$@"; }
usermod() { printf 'usermod %s\n' "$*" >>"$TRACE"; }
''' + start + body],
        env={
            **os.environ,
            **({"KEYSTONE_ACCEL": mode} if mode else {}),
            "TRACE": str(trace),
            "VENV": str(venv),
            "SRC_DIR": str(REPO),
            "CONFIG": str(config_path),
            "STATE_DIR": str(tmp_path / "state"),
        },
        capture_output=True,
        text=True,
    )
    if mode == "cpu":
        assert result.returncode != 0
        assert "vision.provider openvino needs the OpenVINO packages" in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        installs = [line for line in trace.read_text(encoding="utf-8").splitlines() if line.startswith("pip install ")]
        assert len(installs) == 2
        assert "--no-index --find-links " in installs[0]
        assert "openvino-genai" in installs[0]


def test_disable_openvino_telemetry_ignores_symlinks(tmp_path):
    state_dir = tmp_path / "state"
    outside = tmp_path / "outside"
    state_dir.mkdir()
    outside.mkdir()
    (state_dir / "intel").symlink_to(outside)
    subprocess.run(
        [
            "bash",
            "-euo",
            "pipefail",
            "-c",
            _source_install_lib()
            + '\ninstall() { mkdir -p "${@: -1}"; }\nrunuser() { shift 3; "$@"; }\ndisable_openvino_telemetry\n',
        ],
        env={**os.environ, "STATE_DIR": str(state_dir)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert not (outside / "openvino_telemetry").exists()


def test_install_startup_failure_reports_signal_crash(tmp_path):
    installer = (SCRIPTS / "install.sh").read_text(encoding="utf-8")
    _, start, tail = installer.partition("\nif ! $healthy; then\n")
    block, end, _ = tail.partition("\nfi\n")
    assert start and end
    snippet = _source_install_lib() + r'''
journalctl() { echo "keystone[123]: free(): invalid next size (fast)"; }
systemctl() {
    case "$*" in
        *"-p Result"*) echo "signal" ;;
        *"-p ExecMainStatus"*) echo "6" ;;
    esac
}
healthy=false
version="Keystone 0.1.6"
CONFIG="/etc/keystone/config.yaml"
''' + start + block + end
    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", snippet],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "crashed during startup (systemd Result=signal, status=6)" in result.stderr
    assert "KEYSTONE_ACCEL=cpu" in result.stderr
    assert "Check controller.host" not in result.stderr


@pytest.mark.parametrize(
    ("mode", "runtime", "failing_command"), [
        ("intel", "onnxruntime", "wheel"),
        ("intel", "onnxruntime-openvino", "wheel"),
        ("intel", "onnxruntime-gpu", "wheel"),
        ("cuda", "onnxruntime-gpu", "download"),
        ("cpu", "onnxruntime-gpu", "wheel"),
    ],
)
def test_native_install_keeps_runtime_when_backend_download_fails(tmp_path, mode, runtime, failing_command):
    result, actions = _native_package_actions(tmp_path, mode, f"keystone {runtime}", key_accel=mode, fail=failing_command)
    assert result.returncode != 0
    assert "keeping the installed runtime" in result.stderr
    assert len(actions) == 1
    assert actions[0].startswith(f"pip {failing_command} ")


def _native_package_actions(tmp_path, mode, preinstalled, *, key_accel="", fail=""):
    venv = _make_fake_venv(tmp_path)
    _trace_native_pip(venv)
    trace = tmp_path / "trace"
    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", _source_install_lib() + "\ninstall_keystone_packages\n"],
        env={
            **os.environ,
            "TRACE": str(trace),
            "VENV": str(venv),
            "SRC_DIR": str(REPO),
            "accel_mode": mode,
            "KEYSTONE_ACCEL": key_accel,
            "FAILING_COMMAND": fail,
            "PREINSTALLED": preinstalled,
            "has_openvino": str("onnxruntime-openvino" in preinstalled.split()).lower(),
            "has_cuda": str("onnxruntime-gpu" in preinstalled.split()).lower(),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    actions = trace.read_text(encoding="utf-8").splitlines()
    return result, actions


@pytest.mark.parametrize(
    ("mode", "preinstalled", "uninstall"), [
        ("intel", "keystone onnxruntime-openvino", "keystone"),
        ("intel", "keystone onnxruntime-openvino onnxruntime", "keystone onnxruntime onnxruntime-openvino"),
        ("cuda", "keystone onnxruntime-gpu", "keystone"),
    ],
    ids=["openvino", "openvino-with-cpu-overlay", "cuda"],
)
def test_native_gpu_upgrade_stages_wheels_before_replacing_packages(tmp_path, mode, preinstalled, uninstall):
    result, actions = _native_package_actions(tmp_path, mode, preinstalled)
    assert result.returncode == 0, result.stderr
    assert len(actions) == 5
    stage, app_wheel, cleanup, dependencies, app = (line.split() for line in actions)
    assert stage[1] == app_wheel[1] == "wheel"
    assert app_wheel[-2:] == ["--no-deps", str(REPO)]
    assert cleanup == ["pip", "uninstall", "-y", "--quiet", *uninstall.split()]
    assert dependencies[1:7] == [
        "install", "--quiet", "--disable-pip-version-check", "--no-index", "--find-links", stage[5],
    ]
    assert "onnxruntime>=1.19,<2" not in stage[6:]
    assert sorted(dependencies[7:]) == sorted(stage[6:])
    if mode == "intel":
        assert any(req.startswith("onnxruntime-openvino") for req in dependencies[7:])
    assert app[1:] == [
        "install", "--quiet", "--disable-pip-version-check", "--no-index", "--no-deps",
        str(Path(app_wheel[5]) / "keystone-test.whl"),
    ]


@pytest.mark.parametrize(("answer", "device"), [("", "/dev/dri/renderD129"), ("n", "/dev/dri/renderD128")])
def test_interactive_installer_offers_intel_gpu(tmp_path, answer, device):
    config_path = tmp_path / "config.yaml"
    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", _source_install_lib() + r'''
ask() {
    case "$1" in
        *IPv4*) printf '192.0.2.10' ;;
        *'Intel GPU'*) printf '%s\n' "$1" >&2; printf '%s' "$ANSWER" ;;
        *) printf '' ;;
    esac
}
keystone_intel_render_node() { printf '/dev/dri/renderD129\n'; }
write_if_changed() { cat >"$1"; }
keystone_collect_setup "$VENV/bin/python"
write_config
'''],
        env={
            **os.environ,
            "VENV": str(_make_fake_venv(tmp_path)),
            "SRC_DIR": str(REPO),
            "CONFIG": str(config_path),
            "KEYSTONE_VISION_PROVIDER": "disabled",
            "ANSWER": answer,
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Enable Intel GPU acceleration (OpenVINO + VA-API) [Y/n]" in result.stderr
    accel = load_config(config_path).acceleration
    assert accel.ffmpeg_hwaccel == "auto"
    assert accel.ffmpeg_device == device


@pytest.mark.parametrize(("vision_env", "provider", "base_url"), VISION_ENV_CASES)
def test_install_config_generation(tmp_path, vision_env, provider, base_url):
    # Exercise the real writer against the repo template without running the system installer.
    config_path = tmp_path / "etc" / "keystone" / "config.yaml"
    harness = (
        f"{_source_install_lib()}"
        'ask() { die "Unexpected setup prompt"; }\n'
        'ask_secret() { die "Unexpected secret prompt"; }\n'
        'write_if_changed() { cat > "$1"; }\n'
        'keystone_collect_setup "$VENV/bin/python"\n'
        "write_config\n"
    )
    fake_venv = _make_fake_venv(tmp_path)
    subprocess.run(
        ["bash", "-euo", "pipefail", "-c", harness],
        env={
            **os.environ,
            **vision_env,
            "VENV": str(fake_venv),
            "SRC_DIR": str(REPO),
            "CONFIG": str(config_path),
            "KEYSTONE_CONTROLLER_IP": CONTROLLER,
        },
        check=True,
    )

    config = load_config(config_path)
    assert config.controller.host == CONTROLLER
    assert config.vision.provider == provider
    assert config.vision.base_url == base_url
    assert config.stt.enabled is False
    assert config.lpr.enabled is False
    assert config.enhance.enabled is False
    assert config.faces.enabled is False
    assert config.aiport.enabled is False


def test_install_config_generation_with_feature_env_and_api_key(tmp_path):
    config_path = tmp_path / "etc" / "keystone" / "config.yaml"
    harness = (
        f"{_source_install_lib()}"
        'ask() { die "Unexpected setup prompt"; }\n'
        'ask_secret() { die "Unexpected secret prompt"; }\n'
        'write_if_changed() { cat > "$1"; }\n'
        'keystone_collect_setup "$VENV/bin/python"\n'
        "write_config\n"
    )
    fake_venv = _make_fake_venv(tmp_path)
    subprocess.run(
        ["bash", "-euo", "pipefail", "-c", harness],
        env={
            **os.environ,
            "VENV": str(fake_venv),
            "SRC_DIR": str(REPO),
            "CONFIG": str(config_path),
            "KEYSTONE_CONTROLLER_IP": CONTROLLER,
            "KEYSTONE_VISION_PROVIDER": "openai-compatible",
            "KEYSTONE_VISION_BASE_URL": VISION_URL,
            "KEYSTONE_VISION_MODEL": "qwen3-vl-8b",
            "KEYSTONE_VISION_API_KEY": 'sk-test-\'\'\'-"quote"',
            "KEYSTONE_STT_ENABLED": "true",
            "KEYSTONE_LPR_ENABLED": "true",
            "KEYSTONE_ENHANCE_ENABLED": "true",
            "KEYSTONE_FACES_ENABLED": "true",
            "KEYSTONE_AIPORT_ENABLED": "true",
            "KEYSTONE_WEB_BIND_HOST": "0.0.0.0",
        },
        check=True,
    )

    config = load_config(config_path)
    assert config.controller.host == CONTROLLER
    assert config.vision.provider == "openai-compatible"
    assert config.vision.base_url == VISION_URL
    assert config.vision.model == "qwen3-vl-8b"
    assert config.vision.api_key == 'sk-test-\'\'\'-"quote"'
    assert config.stt.enabled is True
    assert config.lpr.enabled is True
    assert config.enhance.enabled is True
    assert config.faces.enabled is True
    assert config.aiport.enabled is True
    assert config.web.bind_host == "0.0.0.0"


def test_install_config_generation_cloud_guards_and_missing_api_key_line(tmp_path):
    # C1 + C3 + C4 in install.sh: ignore legacy KEYSTONE_OLLAMA_URL for cloud providers,
    # insert api_key when template lacks it, and reject cloud provider without API key.
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    template = (REPO / "config.example.yaml").read_text(encoding="utf-8")
    template = "\n".join(line for line in template.splitlines() if "api_key:" not in line) + "\n"
    (src_dir / "config.example.yaml").write_text(template, encoding="utf-8")

    config_path = tmp_path / "etc" / "keystone" / "config.yaml"
    harness = (
        f"{_source_install_lib()}"
        'ask() { die "Unexpected setup prompt"; }\n'
        'ask_secret() { die "Unexpected secret prompt"; }\n'
        'write_if_changed() { cat > "$1"; }\n'
        'keystone_collect_setup "$VENV/bin/python"\n'
        "write_config\n"
    )
    fake_venv = _make_fake_venv(tmp_path)
    subprocess.run(
        ["bash", "-euo", "pipefail", "-c", harness],
        env={
            **os.environ,
            "VENV": str(fake_venv),
            "SRC_DIR": str(src_dir),
            "CONFIG": str(config_path),
            "KEYSTONE_CONTROLLER_IP": CONTROLLER,
            "KEYSTONE_VISION_PROVIDER": "anthropic",
            "KEYSTONE_VISION_API_KEY": "sk-ant-key",
            "KEYSTONE_OLLAMA_URL": "http://192.0.2.99:11434",
        },
        check=True,
    )

    config = load_config(config_path)
    assert config.vision.provider == "anthropic"
    assert config.vision.base_url == "https://api.anthropic.com/v1"
    assert config.vision.api_key == "sk-ant-key"

    missing_key = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", harness],
        env={
            **os.environ,
            "VENV": str(fake_venv),
            "SRC_DIR": str(src_dir),
            "CONFIG": str(tmp_path / "etc" / "keystone" / "missing-key.yaml"),
            "KEYSTONE_CONTROLLER_IP": CONTROLLER,
            "KEYSTONE_VISION_PROVIDER": "openai",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing_key.returncode != 0
    assert "KEYSTONE_VISION_API_KEY is required" in missing_key.stderr


def test_install_config_generation_interactive_defaults(tmp_path):
    config_path = tmp_path / "etc" / "keystone" / "config.yaml"
    answers_file = tmp_path / "answers.txt"
    answers_file.write_text(
        f"{CONTROLLER}\n1\nhttp://192.0.2.30:11434\n\n\n\n\n\n\n\n",
        encoding="utf-8",
    )
    harness = (
        f"{_source_install_lib()}"
        'exec 3<"$ANSWERS_FILE"\n'
        'ask() { local line=""; IFS= read -r line <&3 || true; printf "%s" "$line"; }\n'
        'ask_secret() { ask "$1"; }\n'
        'write_if_changed() { cat > "$1"; }\n'
        'keystone_collect_setup "$VENV/bin/python"\n'
        "write_config\n"
    )
    fake_venv = _make_fake_venv(tmp_path)
    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", harness],
        env={
            **os.environ,
            "VENV": str(fake_venv),
            "SRC_DIR": str(REPO),
            "CONFIG": str(config_path),
            "ANSWERS_FILE": str(answers_file),
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stderr.count("Optional features") == 1

    config = load_config(config_path)
    assert config.controller.host == CONTROLLER
    assert config.vision.provider == "ollama"
    assert config.vision.base_url == "http://192.0.2.30:11434"
    assert config.vision.model == "qwen3.5:9b"
    assert config.stt.enabled is True
    assert config.lpr.enabled is True
    assert config.enhance.enabled is True
    assert config.faces.enabled is False
    assert config.aiport.enabled is False
    assert config.web.bind_host == "127.0.0.1"


def test_install_config_generation_interactive_lan_dashboard(tmp_path):
    config_path = tmp_path / "etc" / "keystone" / "config.yaml"
    answers_file = tmp_path / "answers.txt"
    answers_file.write_text(
        f"{CONTROLLER}\n5\n\n\n\n\n\ny\n",
        encoding="utf-8",
    )
    harness = (
        f"{_source_install_lib()}"
        'exec 3<"$ANSWERS_FILE"\n'
        'ask() { local line=""; IFS= read -r line <&3 || true; printf "%s" "$line"; }\n'
        'ask_secret() { ask "$1"; }\n'
        'write_if_changed() { cat > "$1"; }\n'
        'keystone_collect_setup "$VENV/bin/python"\n'
        "write_config\n"
    )
    fake_venv = _make_fake_venv(tmp_path)
    subprocess.run(
        ["bash", "-euo", "pipefail", "-c", harness],
        env={
            **os.environ,
            "VENV": str(fake_venv),
            "SRC_DIR": str(REPO),
            "CONFIG": str(config_path),
            "ANSWERS_FILE": str(answers_file),
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert load_config(config_path).web.bind_host == "0.0.0.0"


@pytest.mark.parametrize(
    ("bind_host", "expected_probe"),
    [
        ("0.0.0.0", "127.0.0.1"),
        ("127.0.0.1", "127.0.0.1"),
        ("::", "[::1]"),
        ("::1", "[::1]"),
        ("fd00::1", "[fd00::1]"),
    ],
)
def test_install_health_probe_brackets_ipv6(bind_host, expected_probe):
    installer = (SCRIPTS / "install.sh").read_text(encoding="utf-8")
    _, start, tail = installer.partition('\ncase "$web_host" in\n')
    body, end, _ = tail.partition("\nesac\n")
    assert start and end
    snippet = f'web_host={shlex.quote(bind_host)}\n{start}{body}{end}printf "%s\\n" "$web_probe_host"\n'
    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", snippet],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == expected_probe


def test_install_template_without_web_section(tmp_path):
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    template = (REPO / "config.example.yaml").read_text(encoding="utf-8")
    (src_dir / "config.example.yaml").write_text(
        template.partition("\nweb:\n")[0] + "\n", encoding="utf-8"
    )
    config_path = tmp_path / "etc" / "keystone" / "config.yaml"
    harness = (
        f"{_source_install_lib()}"
        'ask() { die "Unexpected setup prompt"; }\n'
        'ask_secret() { die "Unexpected secret prompt"; }\n'
        'write_if_changed() { cat > "$1"; }\n'
        'keystone_collect_setup "$VENV/bin/python"\n'
        "write_config\n"
    )
    fake_venv = _make_fake_venv(tmp_path)
    subprocess.run(
        ["bash", "-euo", "pipefail", "-c", harness],
        env={
            **os.environ,
            "VENV": str(fake_venv),
            "SRC_DIR": str(src_dir),
            "CONFIG": str(config_path),
            "KEYSTONE_CONTROLLER_IP": CONTROLLER,
            "KEYSTONE_VISION_PROVIDER": "disabled",
        },
        check=True,
    )
    assert load_config(config_path).web.bind_host == "127.0.0.1"


def test_proxmox_lxc_export_tolerates_unset_web_bind_host():
    script = (SCRIPTS / "proxmox-lxc.sh").read_text(encoding="utf-8")
    _, start, tail = script.partition('  if [ -n "${web_bind_host:-}" ]; then\n')
    assert start
    line_end = tail.find("  fi\n")
    assert line_end != -1
    snippet = f"{start}{tail[: line_end + 5]}"
    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", snippet],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout == ""


PROXMOX_COMMANDS = r'''
id() { echo 0; }
dpkg() { echo amd64; }
pvesm() { printf 'Name Type Status\nlocal dir active\n'; }
pveam() {
    case "$1" in
        available) echo 'system debian-13-standard_13.0-1_amd64.tar.zst' ;;
        list) echo 'local:vztmpl/debian-13-standard_13.0-1_amd64.tar.zst' ;;
    esac
}
python3() { "$PYTHON" "$@"; }
'''


LATEST_RELEASE_URL = "https://github.com/seeARMS/keystone/releases/latest"
RELEASE_TAG_URL = "https://github.com/seeARMS/keystone/releases/tag/"


@pytest.mark.parametrize(
    ("overrides", "lookup", "download", "guest_ref", "error"),
    [
        pytest.param({"KEYSTONE_REF": "v0.1.8"}, None, "v0.1.8", "v0.1.8", "", id="explicit-tag"),
        pytest.param(
            {"KEYSTONE_REF": "release/0.2"}, None, "release/0.2", "release/0.2", "", id="explicit-branch",
        ),
        pytest.param({}, RELEASE_TAG_URL + "v0.1.10", "v0.1.10", "v0.1.10", "", id="latest-release-without-git"),
        pytest.param(
            {"KEYSTONE_INSTALL_URL": "https://installer.example.invalid/install.sh"},
            None, "https://installer.example.invalid/install.sh", None, "", id="url-override",
        ),
        pytest.param(
            {"KEYSTONE_INSTALL_SCRIPT": "installer.sh", "KEYSTONE_INSTALL_URL": "ignored", "KEYSTONE_REF": "v0.1.8"},
            None, None, "v0.1.8", "", id="local-override",
        ),
        pytest.param({}, "failed", None, None, "Could not look up the latest Keystone release", id="lookup-failed"),
        pytest.param({}, "", None, None, "GitHub did not return a Keystone release tag", id="no-redirect"),
        pytest.param(
            {}, "https://example.invalid/seeARMS/keystone/releases/tag/v0.1.10", None, None,
            "GitHub did not return a Keystone release tag", id="unexpected-redirect",
        ),
        pytest.param(
            {}, RELEASE_TAG_URL + "v0.1.10-rc.1", None, None,
            "GitHub did not return a Keystone release tag", id="prerelease-tag",
        ),
        pytest.param(
            {}, RELEASE_TAG_URL + "v0.01.10", None, None,
            "GitHub did not return a Keystone release tag", id="invalid-semver",
        ),
        pytest.param(
            {}, RELEASE_TAG_URL + "v0.1.10?x=1", None, None,
            "GitHub did not return a Keystone release tag", id="noncanonical-release-url",
        ),
        pytest.param(
            {"KEYSTONE_REF": "main/../../other"}, None, None, None,
            "KEYSTONE_REF cannot be used in the installer download URL", id="unsafe-explicit-ref",
        ),
        pytest.param(
            {"KEYSTONE_REF": "v0.1.8"}, None, "v0.1.8", None,
            "Could not download install.sh", id="download-failed",
        ),
    ],
)
def test_proxmox_installer_release_selection(tmp_path, overrides, lookup, download, guest_ref, error):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("awk", "cp", "grep", "head", "mktemp", "rm", "seq", "sort", "tail", "tr"):
        utility = shutil.which(name)
        assert utility is not None
        (bin_dir / name).symlink_to(utility)
    bash = shutil.which("bash")
    assert bash is not None

    installer = tmp_path / "installer.sh"
    installer.write_text(
        'echo sourced >>"$TRACE"\n' + (SCRIPTS / "install.sh").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    result = subprocess.run(
        [bash, "-euo", "pipefail", "-c", PROXMOX_COMMANDS + r'''
! command -v git || exit 99
curl() {
    printf '%s\n' "${!#}" >>curl.log
    if [ "${!#}" = "$LATEST_RELEASE_URL" ]; then
        [ "$LOOKUP" != failed ] || return 28
        printf '%s' "$LOOKUP"
        return
    fi
    cp installer.sh "$4"
    [ "$DOWNLOAD_FAILS" = 0 ]
}
pct() {
    printf 'pct %s\n' "$1" >>"$TRACE"
    case "$*" in
        'push 100 '*'/root/keystone-install.sh --perms 0755') cp "$3" guest-installer.sh ;;
        'push 100 '*'/root/.keystone-setup.env --perms 0600') cp "$3" guest.env ;;
    esac
}
source "$1"
''', "bash", str(SCRIPTS / "proxmox-lxc.sh")],
        cwd=tmp_path,
        env={
            "PATH": str(bin_dir),
            "TMPDIR": str(tmp_path),
            "KEYSTONE_CTID": "100",
            "KEYSTONE_STORAGE": "local-lvm",
            "KEYSTONE_CONTROLLER_IP": CONTROLLER,
            "KEYSTONE_VISION_PROVIDER": "disabled",
            "KEYSTONE_ACCEL": "cpu",
            "PYTHON": sys.executable,
            "TRACE": "wrapper.log",
            "LATEST_RELEASE_URL": LATEST_RELEASE_URL,
            "LOOKUP": lookup if lookup is not None else "failed",
            "DOWNLOAD_FAILS": "1" if error == "Could not download install.sh" else "0",
            **overrides,
        },
        capture_output=True,
        text=True,
        timeout=15,
    )

    requested_urls = [] if lookup is None else [LATEST_RELEASE_URL]
    if download is not None:
        requested_urls.append(download if download.startswith("https:") else (
            f"https://raw.githubusercontent.com/seeARMS/keystone/{download}/scripts/install.sh"
        ))
    curl_log = tmp_path / "curl.log"
    assert (curl_log.read_text().splitlines() if curl_log.exists() else []) == requested_urls

    if error:
        assert result.returncode != 0
        assert error in result.stderr
        if lookup is not None:
            assert "KEYSTONE_REF=vX.Y.Z" in result.stderr
        assert not (tmp_path / "wrapper.log").exists()
    else:
        assert result.returncode == 0, result.stderr
        assert (tmp_path / "guest-installer.sh").read_bytes() == installer.read_bytes()
        exports = (tmp_path / "guest.env").read_text().splitlines()
        refs = [line for line in exports if line.startswith("export KEYSTONE_REF=")]
        assert refs == ([] if guest_ref is None else [f"export KEYSTONE_REF={guest_ref}"])


@pytest.mark.parametrize(
    ("mode", "legacy", "forwarded"),
    [("intel", False, "intel"), ("auto", False, "intel"),
     ("openvino", True, "intel"), ("cpu", False, "cpu")],
)
def test_proxmox_forwards_accel_and_maps_guest_device_groups(tmp_path, mode, legacy, forwarded):
    dri, drm = _fake_intel_gpu(tmp_path)
    for name in ("install.sh", "proxmox-lxc.sh"):
        original = (SCRIPTS / name).read_text(encoding="utf-8")
        (tmp_path / name).write_text(
            original.replace("/sys/class/drm", str(drm)).replace("/dev/dri", str(dri)),
            encoding="utf-8",
        )
    trace = tmp_path / "pct.log"
    forwarded_env = tmp_path / "container.env"
    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", PROXMOX_COMMANDS + r'''
uname() { echo 'Linux x86_64'; }
pct() {
    printf '%s\n' "$*" >>"$TRACE"
    case "$*" in
        'exec 100 -- getent group render') echo 'render:x:993:' ;;
        'exec 100 -- getent group video') echo 'video:x:44:' ;;
        'set 100 --dev0 '*)
            if [ "$LEGACY" = true ]; then echo 'Unknown option: dev0' >&2; return 1; fi
            ;;
        'push 100 '*'/root/.keystone-setup.env --perms 0600') cp "$3" "$FORWARDED_ENV" ;;
    esac
}
source "$1"
''', "bash", str(tmp_path / "proxmox-lxc.sh")],
        env={
            **os.environ,
            "KEYSTONE_CTID": "100",
            "KEYSTONE_STORAGE": "local-lvm",
            "KEYSTONE_CONTROLLER_IP": CONTROLLER,
            "KEYSTONE_VISION_PROVIDER": "disabled",
            "KEYSTONE_INSTALL_SCRIPT": str(tmp_path / "install.sh"),
            "KEYSTONE_ACCEL": mode,
            "PYTHON": sys.executable,
            "TRACE": str(trace),
            "LEGACY": str(legacy).lower(),
            "FORWARDED_ENV": str(forwarded_env),
        },
        capture_output=True,
        text=True,
        check=True,
    )
    environment = forwarded_env.read_text(encoding="utf-8")
    calls = trace.read_text(encoding="utf-8").splitlines()
    assert f"export KEYSTONE_ACCEL={forwarded}\n" in environment
    assert any("--unprivileged 1" in call for call in calls)
    assert "exec 100 -- env KEYSTONE_SETUP_ENV=/root/.keystone-setup.env bash /root/keystone-install.sh" in calls
    if forwarded == "intel":
        render = dri / "renderD129"
        assert f"export KEYSTONE_ACCEL_FFMPEG_DEVICE={render}\n" in environment
        mapping = calls.index(f"set 100 --dev0 {render},gid=993,mode=0660")
        assert calls.index("exec 100 -- getent group render") < calls.index("shutdown 100 --timeout 30") < mapping
        assert "start 100" in calls[mapping + 1:]
        if legacy:
            assert "Unknown option: dev0" in result.stderr
            assert "configure an unprivileged LXC device mapping" in result.stderr
        else:
            assert f"set 100 --dev1 {dri / 'card1'},gid=44,mode=0660" in calls
    else:
        assert all("--dev0" not in call for call in calls)
        assert "KEYSTONE_ACCEL_FFMPEG_DEVICE=" not in environment


@pytest.mark.parametrize(
    ("peers", "expected_peers"), [([], ""), (["192.0.2.1", "2001:db8::/64"], "192.0.2.1/32,2001:db8::/64")]
)
@pytest.mark.parametrize("device_enabled", [False, True])
def test_install_config_readback_ignores_shell_env_and_reads_trusted_peers(
    tmp_path, peers, expected_peers, device_enabled
):
    installer = (SCRIPTS / "install.sh").read_text(encoding="utf-8")
    _, start, tail = installer.partition(
        "\nread -r device_enabled controller web_host web_port web_enabled vision_provider trusted_peers < <("
    )
    line_end = tail.find('|| die "Could not read $CONFIG."')
    assert start and line_end != -1
    snippet = (
        f"{start}{tail[:line_end]}|| exit 1\n"
        """printf '%s|%s|%s\\n' "$vision_provider" "$device_enabled" "$trusted_peers"\n"""
    )

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"state_dir: {tmp_path / 'state'}\n"
        f'controller:\n  host: "{CONTROLLER}"\n  trusted_peers: {peers!r}\n'
        f'device:\n  advertise_ip: "192.0.2.11"\n  enabled: {str(device_enabled).lower()}\n'
        f"aiport:\n  enabled: {str(not device_enabled).lower()}\n"
        "vision:\n  provider: ollama\n  base_url: http://192.0.2.30:11434\n",
        encoding="utf-8",
    )
    fake_venv = _make_fake_venv(tmp_path)

    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", snippet],
        env={
            **os.environ,
            "VENV": str(fake_venv),
            "CONFIG": str(config_path),
            "KEYSTONE_VISION_PROVIDER": "disabled",
            "KEYSTONE_DEVICE_ENABLED": str(not device_enabled).lower(),
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == f"ollama|{int(device_enabled)}|{expected_peers}"


@pytest.mark.parametrize(("device_enabled", "dependency"), [(0, ""), (1, " postgresql.service")])
def test_install_unit_wants_postgres_only_with_ai_key(device_enabled, dependency):
    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", _source_install_lib() + r'''
write_if_changed() { cat; }
write_unit
'''],
        env={
            **os.environ,
            "accel_mode": "cpu",
            "device_enabled": str(device_enabled),
            "UNIT": "/etc/systemd/system/keystone.service",
            "CONFIG": "/etc/keystone/config.yaml",
            "VENV": "/opt/keystone/venv",
            "ADMIN_URL": "postgresql:///postgres?host=/var/run/postgresql",
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert [line for line in result.stdout.splitlines() if line.startswith(("After=", "Wants="))] == [
        f"After=network-online.target{dependency}",
        f"Wants=network-online.target{dependency}",
    ]


def _run_install_postgres(tmp_path, *, device_enabled, pg_state, files_changed=False, src_dir=REPO):
    installer = (SCRIPTS / "install.sh").read_text(encoding="utf-8")
    _, start, tail = installer.partition('\nsay "Installing packages"\n')
    packages, packages_end, _ = tail.partition('\nsay "Installing Keystone"\n')
    _, readback_end, tail = installer.partition('|| die "Could not read $CONFIG."\n')
    setup, setup_end, _ = tail.partition('\nsay "Starting Keystone')
    assert start and packages_end and readback_end and setup_end
    pg_conf = tmp_path / "etc/postgresql/17/main"
    pg_conf.mkdir(parents=True)
    (pg_conf / "pg_hba.conf").touch()
    trace = tmp_path / "trace"
    body = (start + packages + setup).replace("/etc/postgresql", "$TEST_ETC/postgresql")
    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", _source_install_lib() + r'''
apt-get() { printf 'apt-get %s\n' "$*" >>"$TRACE"; }
pg_lsclusters() {
    printf 'pg_lsclusters %s\n' "$*" >>"$TRACE"
    printf '17 main 5432 down postgres\n'
}
write_unit() { :; }
write_if_changed() {
    printf 'write_if_changed %s\n' "$*" >>"$TRACE"
    cat >/dev/null
    [ "$FILES_CHANGED" = true ]
}
systemctl() {
    printf 'systemctl %s\n' "$*" >>"$TRACE"
    if [ "$1" = is-enabled ]; then
        [ "$PG_STATE" = enabled ]
    else
        [ "$PG_STATE" != masked ]
    fi
}
pg() {
    printf 'pg %s\n' "$*" >>"$TRACE"
    [ "$PG_STATE" != offline ] || return 1
    if [ "${2:-}" = "SELECT 1 FROM pg_database WHERE datname = 'unifi-protect'" ] && [ "$PG_STATE" = existing-db ]; then
        printf '1\n'
    elif [ "${2:-}" = 'SHOW server_encoding' ]; then
        if [ "$PG_STATE" = utf8-new ]; then printf 'UTF8\n'; else printf 'SQL_ASCII\n'; fi
    fi
}
''' + body],
        env={
            **os.environ,
            "TEST_ETC": str(tmp_path / "etc"),
            "TRACE": str(trace),
            "device_enabled": str(device_enabled),
            "PG_STATE": pg_state,
            "FILES_CHANGED": str(files_changed).lower(),
            "controller": CONTROLLER,
            "trusted_peers": "",
            "VENV": str(_make_fake_venv(tmp_path)),
            "SRC_DIR": str(src_dir),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    return result, trace.read_text(encoding="utf-8").splitlines()


@pytest.mark.parametrize("pg_state", ["disabled", "enabled"])
def test_install_ai_port_only_skips_postgres(tmp_path, pg_state):
    result, actions = _run_install_postgres(tmp_path, device_enabled=0, pg_state=pg_state)
    assert result.returncode == 0, result.stderr
    assert actions == [
        "apt-get update -qq",
        "apt-get install -y -qq --no-install-recommends ca-certificates curl ffmpeg git python3 python3-venv",
        "systemctl is-enabled --quiet postgresql",
    ]
    assert not (tmp_path / "etc/postgresql-common").exists()
    assert "Skipping PostgreSQL setup" in result.stdout
    assert "device.enabled: false" in result.stdout
    assert ("systemctl disable --now postgresql" in result.stdout) == (pg_state == "enabled")


@pytest.mark.parametrize("pg_state", ["offline", "wrong-encoding"])
def test_install_postgres_distinguishes_connection_and_encoding_failures(tmp_path, pg_state):
    result, actions = _run_install_postgres(tmp_path, device_enabled=1, pg_state=pg_state)
    assert result.returncode == 1
    start = "systemctl start postgresql@17-main"
    if pg_state == "offline":
        assert actions[actions.index(start):] == [
            start,
            "pg -c SELECT 1 FROM pg_database WHERE datname = 'unifi-protect'",
        ]
        assert "PostgreSQL cluster 17/main isn't accepting connections" in result.stderr
        assert "systemctl status postgresql@17-main" in result.stderr
        assert "isn't UTF-8" not in result.stderr
    else:
        assert actions[actions.index(start):] == [
            start,
            "pg -c SELECT 1 FROM pg_database WHERE datname = 'unifi-protect'",
            "pg -c SHOW server_encoding",
        ]
        assert "PostgreSQL cluster 17/main isn't UTF-8" in result.stderr


@pytest.mark.parametrize(
    ("pg_state", "expected_pg_calls"),
    [
        (
            "utf8-new",
            [
                "pg -c SELECT 1 FROM pg_database WHERE datname = 'unifi-protect'",
                "pg -c SHOW server_encoding",
                f"pg -f {REPO}/docker/init-protect-db.sql",
            ],
        ),
        (
            "existing-db",
            [
                "pg -c SELECT 1 FROM pg_database WHERE datname = 'unifi-protect'",
                f"pg -v keystone_roles_only=1 -f {REPO}/docker/init-protect-db.sql",
            ],
        ),
    ],
)
def test_install_postgres_uses_shared_init_sql_for_fresh_and_existing_db(
    tmp_path, pg_state, expected_pg_calls
):
    result, actions = _run_install_postgres(tmp_path, device_enabled=1, pg_state=pg_state)
    assert result.returncode == 0, result.stderr
    start = "systemctl start postgresql@17-main"
    assert actions[actions.index(start) + 1 :] == expected_pg_calls


def test_install_postgres_provisions_legacy_role_for_older_pinned_release(tmp_path):
    legacy_src = tmp_path / "legacy-src"
    (legacy_src / "docker").mkdir(parents=True)
    (legacy_src / "docker/init-protect-db.sql").write_text(
        'SELECT \'CREATE ROLE "unifi-protect" WITH LOGIN\'\n', encoding="utf-8"
    )
    result, actions = _run_install_postgres(
        tmp_path, device_enabled=1, pg_state="utf8-new", src_dir=legacy_src
    )
    assert result.returncode == 0, result.stderr
    start = "systemctl start postgresql@17-main"
    assert actions[actions.index(start) + 1 :] == [
        "pg -c SELECT 1 FROM pg_database WHERE datname = 'unifi-protect'",
        "pg -c SHOW server_encoding",
        f"pg -f {legacy_src}/docker/init-protect-db.sql",
        "pg ",
    ]


@pytest.mark.parametrize(("files_changed", "action"), [(False, "start"), (True, "restart")])
def test_install_postgres_reports_cluster_start_failure(tmp_path, files_changed, action):
    result, actions = _run_install_postgres(
        tmp_path, device_enabled=1, pg_state="masked", files_changed=files_changed
    )
    assert result.returncode == 1
    assert actions[-1] == f"systemctl {action} postgresql@17-main"
    assert "PostgreSQL couldn't be started" in result.stderr
    assert "postgresql@17-main" in result.stderr
    assert "AI Key needs it for Find Anything" in result.stderr
    assert "device.enabled: false" in result.stderr


@pytest.mark.parametrize("provider", ["disabled", "openai-compatible"])
def test_install_post_start_summary_reflects_config(tmp_path, provider):
    installer = (SCRIPTS / "install.sh").read_text(encoding="utf-8")
    marker = '\nenv -i PATH="$PATH" KEYSTONE_CONFIG="$CONFIG" "$VENV/bin/python" - "$CONFIG" "$ip" <<\'PY\'\n'
    _, start, tail = installer.partition(marker)
    assert start
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"state_dir: {tmp_path / 'state'}\n"
        f'controller:\n  host: "{CONTROLLER}"\n'
        'device:\n  advertise_ip: "192.0.2.11"\n'
        f"vision:\n  provider: {provider}\n"
        "  api_key: ${SERVICE_ONLY_KEY}\n"
        "stt:\n  enabled: true\n"
        "lpr:\n  enabled: true\n"
        "enhance:\n  enabled: true\n"
        "faces:\n  enabled: false\n"
        "aiport:\n  enabled: false\n",
        encoding="utf-8",
    )
    fake_venv = _make_fake_venv(tmp_path)
    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", f"{start}{tail}"],
        env={
            **os.environ,
            "PYTHONPATH": str(REPO / "src"),
            "VENV": str(fake_venv),
            "CONFIG": str(config_path),
            "ip": "192.0.2.50",
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert "✓ Find Anything search" in result.stdout
    mark = "✗" if provider == "disabled" else "✓"
    assert f"{mark} Event descriptions" in result.stdout
    assert "✓ Speech-to-Text transcripts" in result.stdout
    assert "✓ License plate recognition" in result.stdout
    assert "✓ Enhance Face" in result.stdout
    assert "✗ Face recognition" in result.stdout
    assert "✗ Virtual AI Port" in result.stdout
    summary = ", AI Summary" if provider != "disabled" else ""
    assert f"Basic Object Recognition{summary}, Speech-to-Text" in result.stdout
    assert "Basic Understanding — toggle it Off then On" in result.stdout
    assert "Legacy Camera Enhancement → License Plate Recognition" in result.stdout
    assert "ssh -L 8088:127.0.0.1:8088 root@192.0.2.50" in result.stdout

    # Find Anything-only install still surfaces the Protect 7.4 Basic Understanding path.
    config_path.write_text(
        f"state_dir: {tmp_path / 'state'}\n"
        f'controller:\n  host: "{CONTROLLER}"\n'
        'device:\n  advertise_ip: "192.0.2.11"\n'
        "vision:\n  provider: disabled\n"
        "stt:\n  enabled: false\n",
        encoding="utf-8",
    )
    result_fa = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", f"{start}{tail}"],
        env={
            **os.environ,
            "PYTHONPATH": str(REPO / "src"),
            "VENV": str(fake_venv),
            "CONFIG": str(config_path),
            "ip": "192.0.2.50",
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Basic Understanding → Object Indexing" in result_fa.stdout

    # C6: existing install with embeddings disabled, native_protect disabled, and LAN dashboard.
    config_path.write_text(
        f"state_dir: {tmp_path / 'state'}\n"
        f'controller:\n  host: "{CONTROLLER}"\n'
        'device:\n  advertise_ip: "192.0.2.11"\n'
        "embeddings:\n  enabled: false\n"
        "vision:\n  provider: disabled\n"
        "lpr:\n  enabled: true\n  native_protect: false\n"
        "faces:\n  enabled: true\n  native_protect: false\n"
        "web:\n  bind_host: 0.0.0.0\n",
        encoding="utf-8",
    )
    result_custom = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", f"{start}{tail}"],
        env={
            **os.environ,
            "PYTHONPATH": str(REPO / "src"),
            "VENV": str(fake_venv),
            "CONFIG": str(config_path),
            "ip": "192.0.2.50",
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert "✗ Find Anything search" in result_custom.stdout
    assert "captions only — native_protect is off" in result_custom.stdout
    assert "Legacy Camera Enhancement" not in result_custom.stdout
    assert "Basic Object Recognition" not in result_custom.stdout
    assert "http://192.0.2.50:8088 (exposed on LAN without login)" in result_custom.stdout


@pytest.mark.parametrize(
    ("devices", "expected_label"),
    [
        ((("CPU", "Intel Core i3-12100"), ("GPU", "Intel UHD Graphics 730")), "OpenVINO: available (CPU, GPU)"),
        ((("CPU", "Intel Core i3-12100"),), "OpenVINO: available (CPU)"),
        (None, "OpenVINO: available,"),
    ],
)
def test_install_post_start_summary_reports_openvino_devices(tmp_path, devices, expected_label):
    installer = (SCRIPTS / "install.sh").read_text(encoding="utf-8")
    marker = '\nenv -i PATH="$PATH" KEYSTONE_CONFIG="$CONFIG" "$VENV/bin/python" - "$CONFIG" "$ip" <<\'PY\'\n'
    _, start, tail = installer.partition(marker)
    assert start
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"state_dir: {tmp_path / 'state'}\n"
        f'controller:\n  host: "{CONTROLLER}"\n'
        'device:\n  advertise_ip: "192.0.2.11"\n'
        "vision:\n  provider: disabled\n",
        encoding="utf-8",
    )
    stub_pkg = tmp_path / "stub_site"
    stub_pkg.mkdir()
    (stub_pkg / "sitecustomize.py").write_text(
        "from keystone import ort_runtime\n"
        "ort_runtime.openvino_available = lambda: True\n"
        f"ort_runtime.probe_openvino_devices = lambda: {devices!r}\n",
        encoding="utf-8",
    )
    fake_venv = tmp_path / "venv"
    wrapper = fake_venv / "bin/python"
    wrapper.parent.mkdir(parents=True)
    python_path = os.pathsep.join((str(stub_pkg), str(REPO / "src")))
    wrapper.write_text(
        f"#!/bin/sh\nPYTHONPATH={shlex.quote(python_path)} exec {shlex.quote(sys.executable)} \"$@\"\n",
        encoding="utf-8",
    )
    wrapper.chmod(0o755)
    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", f"{start}{tail}"],
        env={
            **os.environ,
            "VENV": str(fake_venv),
            "CONFIG": str(config_path),
            "ip": "192.0.2.50",
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert expected_label in result.stdout


@pytest.mark.parametrize(
    ("extra_env", "expected_memory"),
    [
        ({}, "4096"),
        ({"KEYSTONE_FACES_ENABLED": "true"}, "6144"),
        ({"KEYSTONE_AIPORT_ENABLED": "true"}, "6144"),
        ({"KEYSTONE_FACES_ENABLED": "true", "KEYSTONE_MEMORY": "8192"}, "8192"),
    ],
)
def test_proxmox_lxc_memory_sizing(extra_env, expected_memory):
    script = (SCRIPTS / "proxmox-lxc.sh").read_text(encoding="utf-8")
    _, start, tail = script.partition("\ndefault_memory=4096\n")
    body, end, _ = tail.partition("\nsay \"Downloading")
    assert start and end
    snippet = (
        'die() { echo "$*" >&2; exit 1; }\n'
        'faces_enabled=${KEYSTONE_FACES_ENABLED:-false}\n'
        'aiport_enabled=${KEYSTONE_AIPORT_ENABLED:-false}\n'
        f"{start}{body}\n"
        'printf "%s\\n" "$memory"\n'
    )
    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", snippet],
        env={**os.environ, **extra_env},
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == expected_memory


@pytest.mark.parametrize(
    ("host", "peers", "expected"),
    [
        (CONTROLLER, "", [f"{CONTROLLER}/32"]),
        # A console that routes Keystone's VLAN connects from its address on that VLAN.
        (CONTROLLER, "192.0.2.1/32,2001:db8::/64", [f"{CONTROLLER}/32", "192.0.2.1/32", "2001:db8::/64"]),
        ("2001:db8::10", "", ["2001:db8::10/128"]),
        ("protect.example", "", ["protect.example"]),
    ],
)
def test_install_pg_hba_block_allows_controller_and_trusted_peers(tmp_path, host, peers, expected):
    snippet = _source_install_lib() + f"keystone_pg_hba_block {shlex.quote(host)} {shlex.quote(peers)}\n"
    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", snippet],
        env={**os.environ, "VENV": str(_make_fake_venv(tmp_path))},
        capture_output=True,
        text=True,
        check=True,
    )
    lines = result.stdout.splitlines()
    assert lines[0].startswith("# BEGIN keystone") and lines[-1] == "# END keystone"
    assert lines[1:-1] == [
        f"hostssl unifi-protect   unifi-protect   {source}   scram-sha-256" for source in expected
    ]

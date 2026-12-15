"""Pass Supervisor options to the Keystone all-in-one entrypoint."""

import glob
import grp
import http.client
import json
import os
import pwd
import socket
import stat
import sys
import tempfile
from collections.abc import Mapping
from contextlib import suppress
from ipaddress import AddressValueError, IPv4Address
from pathlib import Path
from urllib.parse import urlsplit

from keystone.peer_networks import normalize_trusted_peers

OPTIONS_PATH = Path("/data/options.json")
RUNTIME_ENV_PATH = Path("/run/keystone-ha-env.json")
HA_BIN_DIR = "/app/ha-bin"
REAL_KEYSTONE = "/usr/local/bin/keystone"
_GPU_DEVICE_PATTERNS = ("/dev/dri/renderD*", "/dev/dri/card*", "/dev/kfd")
BALANCED_MEMORY_ENV = {
    "KEYSTONE_EMBEDDINGS_QUANTIZATION": "int8",
    "KEYSTONE_EMBEDDINGS_THREADS": "2",
}
# The "Tuning for 2–4 GB hosts" profiles: https://keystone.armstr.ng/docs/hardware/sizing/#low-memory-tuning
MEMORY_PROFILE_ENV = {
    "full": BALANCED_MEMORY_ENV | {"KEYSTONE_EMBEDDINGS_QUANTIZATION": "fp32"},
    "balanced": BALANCED_MEMORY_ENV,
    "lite": BALANCED_MEMORY_ENV
    | {
        "KEYSTONE_EMBEDDINGS_LAZY_TEXT_MODEL": "true",
        "KEYSTONE_EMBEDDINGS_TEXT_MODEL_IDLE_UNLOAD_SECONDS": "300",
        "KEYSTONE_AIPORT_ANALYZE_MAX_WIDTH": "640",
        "KEYSTONE_AIPORT_SNAPSHOT_MAX_WIDTH": "0",
        "KEYSTONE_AIPORT_DETECTOR_VARIANT": "yolox_tiny",
    },
}
ACCELERATION_ENV = {
    "auto": {
        "KEYSTONE_ACCEL_ENABLED": "true",
        "KEYSTONE_ACCEL_PROVIDER": "auto",
    },
    "cpu": {
        "KEYSTONE_ACCEL_ENABLED": "true",
        "KEYSTONE_ACCEL_PROVIDER": "cpu",
    },
    "disabled": {
        "KEYSTONE_ACCEL_ENABLED": "false",
    },
}
FEATURE_ENV = {
    "speech_to_text": "KEYSTONE_STT_ENABLED",
    "license_plate_recognition": "KEYSTONE_LPR_ENABLED",
    "enhance_face": "KEYSTONE_ENHANCE_ENABLED",
    "face_recognition": "KEYSTONE_FACES_ENABLED",
    "ai_port": "KEYSTONE_AIPORT_ENABLED",
}
# Supervisor proxies Ingress from 172.30.32.2 to a host-network app at the
# hassio gateway address. Keep the dashboard off the LAN.
INGRESS_ENV = {
    "KEYSTONE_WEB_BIND_HOST": "172.30.32.1",
    "KEYSTONE_WEB_ALLOWED_CLIENTS": "172.30.32.2",
}


class _UnixHTTPConnection(http.client.HTTPConnection):
    """HTTP over the per-app API socket that newer Supervisor versions provide."""

    def __init__(self, path: str) -> None:
        super().__init__("supervisor", timeout=10)
        self.socket_path = path

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.socket_path)


def ingress_port() -> int:
    """Return the free port Supervisor assigned for Ingress (``ingress_port: 0``)."""
    if socket_path := os.environ.get("SUPERVISOR_SOCKET"):
        connection = _UnixHTTPConnection(socket_path)
    else:
        connection = http.client.HTTPConnection("supervisor", timeout=10)
    token = os.environ.get("SUPERVISOR_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        connection.request("GET", "/addons/self/info", headers=headers)
        response = connection.getresponse()
        if response.status != 200:
            raise OSError(f"HTTP {response.status}")
        return int(json.loads(response.read())["data"]["ingress_port"])
    finally:
        connection.close()


def dashboard_environment() -> dict[str, str]:
    try:
        return {"KEYSTONE_WEB_PORT": str(ingress_port())}
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError) as exc:
        # Keep the AI Key and AI Port running without the dashboard.
        print(f"Dashboard off: could not read the Ingress port from Supervisor ({exc}).", file=sys.stderr)
        return {"KEYSTONE_WEB_ENABLED": "false"}


def app_environment(options: dict[str, str | bool | None]) -> dict[str, str]:
    def option(name: str) -> str:
        return str(options.get(name) or "").strip()

    try:
        address = IPv4Address(option("controller_ip"))
    except AddressValueError:
        raise ValueError("Set controller_ip to your Protect console's LAN IPv4 address.") from None

    profile_env = MEMORY_PROFILE_ENV.get(option("memory_profile") or "balanced")
    if profile_env is None:
        raise ValueError("Set memory_profile to full, balanced, or lite.")

    accel_env: dict[str, str] = {}
    if acceleration := option("acceleration"):
        mapped = ACCELERATION_ENV.get(acceleration)
        if mapped is None:
            raise ValueError("Set acceleration to auto, cpu, or disabled.")
        accel_env = mapped

    env = {variable: str(options.get(name, True)).lower() for name, variable in FEATURE_ENV.items()}
    # Off by default, as in standalone installs: the first backfill can take hours.
    env["KEYSTONE_EMBEDDINGS_RETROACTIVE"] = str(options.get("backfill_older_events", False)).lower()
    env |= INGRESS_ENV | profile_env | accel_env
    embeddings_model = option("embeddings_model") or "openai-vit-l-14"
    env["KEYSTONE_EMBEDDINGS_MODEL"] = embeddings_model
    if embeddings_model == "laion-vit-l-14":
        env["KEYSTONE_EMBEDDINGS_QUANTIZATION"] = "fp32"
    env["KEYSTONE_CONTROLLER_HOST"] = str(address)
    raw_trusted = option("trusted_peers")
    if raw_trusted:
        try:
            trusted_peers = normalize_trusted_peers(raw_trusted)
        except ValueError as exc:
            raise ValueError(f"trusted_peers: {exc}") from None
        if trusted_peers:
            env["KEYSTONE_CONTROLLER_TRUSTED_PEERS"] = ",".join(trusted_peers)
    provider = option("vision_provider") or "ollama"
    url = option("vision_base_url")
    model = option("vision_model")
    api_key = option("vision_api_key")
    if provider == "disabled" or (provider == "ollama" and not url):
        env["KEYSTONE_VISION_PROVIDER"] = "disabled"
        return env

    if provider == "openvino":
        # Built-in model (amd64/Intel image): no endpoint or key; Keystone validates the model.
        env["KEYSTONE_VISION_PROVIDER"] = provider
        if model:
            env["KEYSTONE_VISION_MODEL"] = model
        return env
    if provider not in {"ollama", "openai-compatible", "openai", "anthropic"}:
        raise ValueError("Select a supported vision_provider.")
    if provider == "openai-compatible" and not url:
        raise ValueError("Set vision_base_url for the OpenAI-compatible endpoint.")
    if url:
        try:
            parsed = urlsplit(url)
            valid = (
                parsed.scheme in {"http", "https"}
                and parsed.hostname
                and parsed.username is None
                and not any(char.isspace() for char in url)
            )
        except ValueError:
            valid = False
        if not valid:
            raise ValueError("Set vision_base_url to an HTTP(S) URL without credentials.")
    if provider != "ollama" and not model:
        raise ValueError("Set vision_model to the model ID served by the vision provider.")
    if provider in {"openai", "anthropic"} and not api_key:
        raise ValueError("Set vision_api_key for the hosted vision provider.")

    env["KEYSTONE_VISION_PROVIDER"] = provider
    for key, value in (("BASE_URL", url), ("MODEL", model), ("API_KEY", api_key)):
        if value:
            env[f"KEYSTONE_VISION_{key}"] = value
    return env


def _strip_ha_bin(path_value: str) -> str:
    return os.pathsep.join(
        entry for entry in path_value.split(os.pathsep) if entry.rstrip("/") != HA_BIN_DIR
    )


def write_runtime_env(env: Mapping[str, str], path: Path = RUNTIME_ENV_PATH) -> None:
    """Persist the resolved Supervisor options on /run for keystone CLI invocations."""
    temp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", prefix=f".{path.name}.", dir=path.parent, delete=False
        ) as handle:
            temp = Path(handle.name)
            if os.geteuid() == 0:
                with suppress(KeyError, OSError):
                    os.fchown(handle.fileno(), 0, grp.getgrnam("keystone").gr_gid)
                    os.fchmod(handle.fileno(), 0o640)
            json.dump(dict(env), handle)
        temp.replace(path)
    except OSError as exc:
        if temp is not None:
            with suppress(OSError):
                temp.unlink(missing_ok=True)
        print(f"Could not write Home Assistant CLI environment to {path}: {exc}", file=sys.stderr)


def _load_options_env(options_path: Path, *, allow_missing: bool) -> dict[str, str]:
    try:
        options = json.loads(options_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        if allow_missing:
            return {}
        raise SystemExit(f"Could not read Supervisor app options from {options_path}.") from None
    except PermissionError:
        if allow_missing:
            raise SystemExit(
                f"Could not read {options_path}; start Keystone first or run docker exec without -u."
            ) from None
        raise SystemExit(f"Could not read Supervisor app options from {options_path}.") from None
    except (OSError, ValueError):
        raise SystemExit(f"Could not read Supervisor app options from {options_path}.") from None
    if not isinstance(options, dict):
        raise SystemExit(f"Could not read Supervisor app options from {options_path}.")
    try:
        return app_environment(options)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None


def load_cli_environment(
    runtime_env_path: Path = RUNTIME_ENV_PATH,
    options_path: Path = OPTIONS_PATH,
) -> dict[str, str]:
    """Load the app's Supervisor environment for CLI subcommands run via docker exec."""
    try:
        raw = json.loads(runtime_env_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        pass
    except (OSError, ValueError) as exc:
        print(f"Warning: ignoring unreadable {runtime_env_path} ({exc}).", file=sys.stderr)
    else:
        if isinstance(raw, dict) and all(
            isinstance(key, str) and isinstance(value, str) for key, value in raw.items()
        ):
            return raw
    return _load_options_env(options_path, allow_missing=True)


def _keystone_setpriv_group_arg(
    pw: pwd.struct_passwd,
    *,
    device_patterns: tuple[str, ...] = _GPU_DEVICE_PATTERNS,
) -> str:
    """Mirror aio-entrypoint.sh's GPU device group discovery for the keystone user."""
    gpu_gids: set[int] = set()
    for pattern in device_patterns:
        for path in glob.glob(pattern):
            try:
                st = os.stat(path)
            except OSError:
                continue
            if stat.S_ISCHR(st.st_mode):
                gpu_gids.add(st.st_gid)
    if not gpu_gids:
        return "--init-groups"
    gids = gpu_gids | set(os.getgrouplist(pw.pw_name, pw.pw_gid))
    return f"--groups={','.join(str(gid) for gid in sorted(gids))}"


def run_cli(
    args: list[str],
    *,
    runtime_env_path: Path = RUNTIME_ENV_PATH,
    options_path: Path = OPTIONS_PATH,
    base_env: Mapping[str, str] | None = None,
    execvpe=os.execvpe,
    euid: int | None = None,
    device_patterns: tuple[str, ...] = _GPU_DEVICE_PATTERNS,
) -> None:
    """Run the real keystone CLI with Home Assistant options and as the keystone user."""
    ha_env = load_cli_environment(runtime_env_path=runtime_env_path, options_path=options_path)
    merged = ha_env | dict(os.environ if base_env is None else base_env)
    if "PATH" in merged:
        merged["PATH"] = _strip_ha_bin(merged["PATH"])
    effective_uid = os.geteuid() if euid is None else euid
    if effective_uid == 0:
        try:
            pw = pwd.getpwnam("keystone")
        except KeyError:
            pw = None
        if pw is not None:
            merged["HOME"] = merged.get("KEYSTONE_STATE_DIR") or pw.pw_dir
            group_arg = _keystone_setpriv_group_arg(pw, device_patterns=device_patterns)
            execvpe(
                "setpriv",
                [
                    "setpriv",
                    "--reuid=keystone",
                    "--regid=keystone",
                    group_arg,
                    "--",
                    REAL_KEYSTONE,
                    *args,
                ],
                merged,
            )
            return
    execvpe(REAL_KEYSTONE, [REAL_KEYSTONE, *args], merged)


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else list(argv)
    if args and args[0] == "--cli":
        run_cli(args[1:])
        return

    with suppress(OSError):
        RUNTIME_ENV_PATH.unlink()
    runtime_env = _load_options_env(OPTIONS_PATH, allow_missing=False) | dashboard_environment()
    write_runtime_env(runtime_env)
    launch_env = dict(os.environ) | runtime_env
    if "PATH" in launch_env:
        launch_env["PATH"] = _strip_ha_bin(launch_env["PATH"])
    os.execvpe("tini", ["tini", "--", "/app/docker/aio-entrypoint.sh"], launch_env)


if __name__ == "__main__":
    main()

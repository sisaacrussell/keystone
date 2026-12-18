"""Command-line interface for Keystone."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hmac
import json
import logging
import os
import shlex
import signal
import sys
from pathlib import Path

import yaml

from . import doctor, macos_cli
from .app import KeystoneRuntime
from .brand import APP_NAME, APP_SLUG, APP_VERSION, env_var
from .config import (
    PROTECT_API_PORT,
    AiPortConfig,
    Config,
    DeviceConfig,
    is_ubiquiti_mac,
    load_config,
)
from .discovery import DiscoveryTarget, send_discovery_announce
from .macos_power import prevent_idle_sleep
from .ort_runtime import GPU_WATCHDOG, exit_for_restart
from .tls import (
    cert_fingerprint_sha256,
    fetch_peer_certificate_der,
    load_or_pin_fingerprint,
    normalize_fingerprint,
)


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def _load_cli_config(
    path: str | Path | None, *, log_level: str | None = None, report_env: bool = False,
) -> Config:
    yaml_warnings: list[str] = []
    env_messages: list[tuple[int, str]] = []
    cfg = load_config(path, yaml_warnings=yaml_warnings, env_messages=env_messages if report_env else None)
    _setup_logging(log_level or cfg.log_level)
    config_log = logging.getLogger("keystone.config")
    for message in yaml_warnings:
        config_log.warning("%s", message)
    for level, message in env_messages:
        config_log.log(level, "%s", message)
    return cfg


async def _run_daemon(config: Config) -> None:
    runtime = KeystoneRuntime(config)
    # Only the daemon exits on GPU loss (its supervisor restarts it); tools and tests don't.
    GPU_WATCHDOG.handler = exit_for_restart
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    with prevent_idle_sleep():
        await runtime.start()
        try:
            await stop_event.wait()
            # A deliberate stop/restart (SIGTERM/SIGINT) means "try the GPU again" next time;
            # automatic GPU-loss restarts exit via os._exit and keep their history.
            GPU_WATCHDOG.clear_history()
        finally:
            await runtime.stop()


def _cmd_trust(args: argparse.Namespace) -> int:
    cfg = _load_cli_config(args.config)
    channels = [
        ("control", cfg.controller.control_port, args.control_fingerprint or cfg.controller.control_fingerprint),
    ]
    if (cfg.device.enabled and cfg.embeddings.enabled) or args.search_fingerprint:
        search_pin = args.search_fingerprint or cfg.controller.search_fingerprint
        channels.append(("search", cfg.controller.search_port, search_pin))
    api_pin = args.api_fingerprint or cfg.controller.api_fingerprint
    if cfg.controller.api_key or api_pin:
        channels.append(("api", PROTECT_API_PORT, api_pin))
    for channel, port, explicit in channels:
        name = cfg.controller.ca_hostname(channel)
        if name and not explicit:
            der = fetch_peer_certificate_der(cfg.controller.host, port, ca_hostname=name)
            print(f"{channel} ({cfg.controller.host}:{port}) CA verified for {name} SHA-256: {cert_fingerprint_sha256(der)}")
            continue
        der = fetch_peer_certificate_der(cfg.controller.host, port)
        fp = cert_fingerprint_sha256(der)
        print(f"{channel} ({cfg.controller.host}:{port}) SHA-256: {fp}")
        if explicit:
            expected = normalize_fingerprint(explicit)
            if not hmac.compare_digest(fp, expected):
                print(
                    f"ERROR: {channel} fingerprint mismatch! Expected {expected}, got {fp}",
                    file=sys.stderr,
                )
                return 1
        if args.pin:
            load_or_pin_fingerprint(
                cfg.state_dir,
                channel,
                cfg.controller.host,
                port,
                configured_fingerprint=fp,
                auto_pin=True,
            )
            print(f"  -> pinned to {cfg.state_dir}/controller-{channel}.sha256")
    return 0


def _cmd_init(args: argparse.Namespace) -> int:
    out_path = Path(args.output)
    if out_path.exists() and not args.force:
        print(f"Refusing to overwrite existing {out_path} (pass --force to overwrite)", file=sys.stderr)
        return 1
    template = {
        "state_dir": "./state",
        "log_level": "INFO",
        "controller": {
            "host": args.controller,
            "control_port": 7442,
            "search_port": 7443,
            "media_port": 7444,
            "control_profile": "device-service",
            "auto_pin_tls": True,
        },
        "device": {
            "hostname": APP_SLUG,
            "mgmt_port": 8080,
            "discovery_enabled": True,
            "username": "ubnt",
            "password": "ubnt",
        },
        "vision": {
            "provider": "ollama",
            "base_url": args.ollama,
            "model": args.model,
            "keep_alive": "30m",
            "max_frames": 3,
            "max_image_side": 960,
        },
        "embeddings": {
            "enabled": True,
            "backend": "clip",
            "auto_download": True,
            "threads": 4,
            "retroactive_processing": False,
        },
        "notifier": {
            "webhook_url": "",
        },
        "web": {
            "enabled": True,
            "port": 8088,
        },
    }
    out_path.write_text(yaml.safe_dump(template, sort_keys=False), encoding="utf-8")
    print(f"Wrote starter config to {out_path}")
    return 0


_VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".ts"}


def _video_frames(path: Path, ffmpeg: str, fps: float, max_frames: int) -> list[tuple[float, bytes]]:
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory(prefix="keystone-faces-") as tmp:
        pattern = str(Path(tmp) / "f%05d.jpg")
        subprocess.run(
            [
                ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(path),
                "-vf", f"fps={fps}", "-frames:v", str(max_frames), "-q:v", "3", pattern,
            ],
            check=True,
        )
        files = sorted(Path(tmp).glob("f*.jpg"))
        return [(i / fps, f.read_bytes()) for i, f in enumerate(files)]


def _gallery_report(recognizer) -> dict:
    """Template stats plus intra/inter-person similarity to spot mislabeled references."""
    import numpy as np

    people = recognizer.gallery.people
    report: dict = {"people": {}, "closestPairs": []}
    for name, person in sorted(people.items()):
        t = person.templates
        to_centroid = t @ person.centroid
        report["people"][name] = {
            "templates": len(t),
            "minToCentroid": round(float(to_centroid.min()), 3),
            "meanToCentroid": round(float(to_centroid.mean()), 3),
            "weakest": person.sources[int(np.argmin(to_centroid))],
        }
    names = sorted(people)
    pairs = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            sims = people[a].templates @ people[b].templates.T
            pairs.append(
                {
                    "a": a,
                    "b": b,
                    "maxTemplate": round(float(sims.max()), 3),
                    "centroid": round(float(people[a].centroid @ people[b].centroid), 3),
                }
            )
    report["closestPairs"] = sorted(pairs, key=lambda p: -p["maxTemplate"])[:10]
    return report


def _cmd_faces(args: argparse.Namespace) -> int:
    import json as _json

    from .face import FaceRecognizer, load_image

    cfg = _load_cli_config(args.config, log_level="WARNING" if args.faces_cmd == "test" and args.json else None)
    recognizer = FaceRecognizer(cfg.faces, acceleration=cfg.acceleration)
    recognizer.analyzer.prepare_sync()
    if args.faces_cmd in ("list", "sync"):
        recognizer.gallery.sync(force=bool(getattr(args, "force", False)))
        stats = recognizer.gallery.stats()
        out = {"galleryDir": cfg.faces.gallery_dir, "model": recognizer.analyzer.model_id, **stats}
        out["analysis"] = _gallery_report(recognizer)
        if args.json:
            print(_json.dumps(out, indent=2))
        else:
            print(f"Gallery {out['galleryDir']} ({out['model']})")
            for name, info in out["analysis"]["people"].items():
                print(
                    f"  {name:<20} refs={info['templates']:<3} "
                    f"to-centroid mean={info['meanToCentroid']:.3f} min={info['minToCentroid']:.3f} "
                    f"(weakest: {info['weakest']})"
                )
            for rel, why in out["rejected"].items():
                print(f"  rejected {rel}: {why}")
            if out["analysis"]["closestPairs"]:
                print("  Closest identity pairs (max template / centroid cosine):")
                for p in out["analysis"]["closestPairs"][:5]:
                    print(f"    {p['a']} ~ {p['b']}: {p['maxTemplate']:.3f} / {p['centroid']:.3f}")
        return 0

    # test
    recognizer.gallery.sync()
    results = []
    for raw in args.paths:
        path = Path(raw)
        if path.suffix.lower() in _VIDEO_SUFFIXES:
            frames = _video_frames(path, cfg.ffmpeg_path, args.fps, args.max_frames)
        else:
            frames = [(0.0, path.read_bytes())]
        for t, data in frames:
            img = load_image(data)
            dets = recognizer.analyzer.detect_and_embed(img, quality_only=False)
            for det in dets:
                scores = recognizer.gallery.score(det.embedding) if det.embedding is not None else []
                match = recognizer.gallery.match(det)
                results.append(
                    {
                        "file": str(path),
                        "t": round(t, 2),
                        "imageSize": list(img.size),
                        "face": det.to_dict(),
                        "top": [
                            {"name": s.name, "score": round(s.score, 4), "best": round(s.best_template, 4)}
                            for s in scores[:3]
                        ],
                        "match": match.name if match else None,
                        "similarity": round(match.similarity, 4) if match else None,
                        "margin": round(match.margin, 4) if match else None,
                    }
                )
    if args.json:
        print(_json.dumps(results, indent=2))
    else:
        for r in results:
            top = ", ".join(f"{s['name']}={s['score']:.3f}" for s in r["top"])
            verdict = (
                f"MATCH {r['match']} ({r['similarity']:.3f}, margin {r['margin']:.3f})"
                if r["match"]
                else f"no match ({r['face']['rejectReason'] or 'below threshold'})"
            )
            print(
                f"{r['file']} t={r['t']}s face={r['face']['facePx']:.0f}px "
                f"det={r['face']['score']:.2f} sharp={r['face']['sharpness']:.0f} "
                f"yaw={r['face']['yaw']:+.2f} -> {verdict} [{top}]"
            )
        if not results:
            print("No faces detected.")
    return 0


_ADOPTION_FILES = ("device-state.json", "device-state.tmp", "device.crt", "device.key")
_CONTROLLER_PIN_FILES = (
    "controller-control.sha256",
    "controller-control.pem",
    "controller-search.sha256",
    "controller-search.pem",
    "controller-api.sha256",
    "controller-api.pem",
)
_RESET_TARGETS = ("all", "aikey", "aiport")


def _unresolved_state_dir(config_path: str | None) -> Path:
    """Return configured state_dir before symlink resolution (matching load_config precedence)."""
    env_state = os.environ.get(env_var("STATE_DIR"))
    if env_state:
        return Path(env_state).expanduser()
    path_str = config_path or os.environ.get(env_var("CONFIG"), "")
    if path_str:
        raw = yaml.safe_load(Path(path_str).expanduser().read_text(encoding="utf-8")) or {}
        if isinstance(raw, dict) and raw.get("state_dir") is not None:
            return Path(str(raw["state_dir"])).expanduser()
    return Path("./state")


def reset_adoption_state(
    state_dir: Path,
    *,
    target: str = "all",
    clear_tls_pins: bool | None = None,
    dry_run: bool = False,
) -> list[Path]:
    """Remove persisted adoption/identity files while preserving models, faces, and history."""
    if target not in _RESET_TARGETS:
        raise ValueError(f"Invalid reset target: {target!r} (expected one of {_RESET_TARGETS})")
    expanded = state_dir.expanduser()
    if expanded.is_symlink():
        raise ValueError(f"Refusing to modify symlinked state_dir: {state_dir}")

    resolved = expanded.resolve()
    if not resolved.exists():
        raise ValueError(
            f"state directory {resolved} does not exist; pass --state-dir with the directory "
            "Keystone runs with (/var/lib/keystone for the Linux installer)"
        )
    if clear_tls_pins is None:
        clear_tls_pins = target == "all"

    candidates: list[Path] = []
    if target in ("all", "aikey"):
        candidates.extend(resolved / name for name in _ADOPTION_FILES)
    aiport_dir = resolved / "aiport"
    if target in ("all", "aiport"):
        if aiport_dir.is_symlink():
            raise ValueError(f"Refusing to modify symlinked aiport state directory: {aiport_dir}")
        candidates.extend(aiport_dir / name for name in _ADOPTION_FILES)
    if clear_tls_pins:
        candidates.extend(resolved / name for name in _CONTROLLER_PIN_FILES)

    removed: list[Path] = []
    for path in candidates:
        if path.is_symlink():
            raise ValueError(f"Refusing to unlink symlinked state file: {path}")
        if path.is_file():
            removed.append(path)
    if not dry_run:
        for path in removed:
            path.unlink()
        if target in ("all", "aiport") and aiport_dir.is_dir() and not aiport_dir.is_symlink():
            with contextlib.suppress(OSError):
                aiport_dir.rmdir()
    return removed


def _uses_factory_creds(username: str, password: str) -> bool:
    return username in {"ui", "ubnt"} and password in {"ui", "ubnt"}


def _cmd_reset_adoption(args: argparse.Namespace) -> int:
    cfg: Config | None = None
    config_path = macos_cli.default_config_path(args.config)
    if config_path or not args.state_dir:
        try:
            cfg = load_config(config_path)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            print(f"reset-adoption: {exc}", file=sys.stderr)
            return 1

    raw_state = (
        Path(args.state_dir).expanduser()
        if args.state_dir
        else _unresolved_state_dir(config_path)
    )
    clear_tls_pins = (args.target == "all") and not args.keep_tls_pins
    try:
        planned = reset_adoption_state(
            raw_state,
            target=args.target,
            clear_tls_pins=clear_tls_pins,
            dry_run=True,
        )
    except ValueError as exc:
        print(f"reset-adoption: {exc}", file=sys.stderr)
        return 1
    state_dir = raw_state.resolve()

    def _warn_static_macs() -> None:
        if cfg is None:
            return
        for scope, key, mac in (
            ("aikey", "device.mac", cfg.device.mac),
            ("aiport", "aiport.mac", cfg.aiport.mac),
        ):
            if args.target not in ("all", scope) or not mac:
                continue
            label = "AI Key" if scope == "aikey" else "AI Port"
            extra = (
                " (Protect 7.4.118+ refuses non-Ubiquiti MAC prefixes)"
                if not is_ubiquiti_mac(mac)
                else ""
            )
            print(
                f"Warning: {key} is pinned to {mac} in config{extra}; "
                f"clear or change it if you need a fresh {label} MAC.",
                file=sys.stderr,
            )

    if not planned:
        print(f"No adoption state found in {state_dir} (already clean).")
        _warn_static_macs()
        return 0

    rel_paths = [str(p.relative_to(state_dir)) for p in planned]
    if args.dry_run:
        print(f"Would remove from {state_dir}:")
        for rel in rel_paths:
            print(f"  - {rel}")
        print("Models, face gallery, and activity history would be preserved.")
        _warn_static_macs()
        return 0

    if not args.yes:
        print(f"Will remove adoption state from {state_dir}:")
        for rel in rel_paths:
            print(f"  - {rel}")
        print("Make sure Keystone is stopped before resetting adoption state.")
        if not sys.stdin.isatty():
            print(
                "reset-adoption: pass --yes to confirm non-interactively (or --dry-run to preview).",
                file=sys.stderr,
            )
            return 1
        try:
            answer = input("Proceed? [y/N]: ").strip().lower()
        except EOFError:
            answer = ""
        if answer not in ("y", "yes"):
            print("Aborted.")
            return 1

    try:
        removed = reset_adoption_state(
            raw_state,
            target=args.target,
            clear_tls_pins=clear_tls_pins,
            dry_run=False,
        )
    except ValueError as exc:
        print(f"reset-adoption: {exc}", file=sys.stderr)
        return 1

    print(f"Reset adoption state in {state_dir} ({len(removed)} file(s) removed):")
    for path in removed:
        print(f"  - {path.relative_to(state_dir)}")
    print("Preserved models, face gallery, and activity history.")
    _warn_static_macs()
    if cfg is not None and clear_tls_pins and not cfg.controller.auto_pin_tls:
        controller = cfg.controller
        missing_control = not (controller.control_fingerprint or controller.ca_hostname("control"))
        missing_search = cfg.device.enabled and cfg.embeddings.enabled and not (
            controller.search_fingerprint or controller.ca_hostname("search")
        )
        missing_api = cfg.aiport.enabled and controller.api_key and not (
            controller.api_fingerprint or controller.ca_hostname("api")
        )
        if missing_control or missing_search or missing_api:
            trust_parts: list[str] = []
            if args.state_dir:
                trust_parts.append(f"KEYSTONE_STATE_DIR={shlex.quote(str(state_dir))}")
            trust_parts.extend([APP_SLUG, "trust"])
            if config_path:
                trust_parts.extend(["-c", shlex.quote(config_path)])
            trust_parts.append("--pin")
            print(
                f"Note: controller.auto_pin_tls is false; run `{' '.join(trust_parts)}` before starting Keystone."
            )

    if cfg is None:
        creds_hint = "using your configured enrollment credentials; default: ubnt / ubnt"
    else:
        checks: list[bool] = []
        if args.target in ("all", "aikey"):
            checks.append(_uses_factory_creds(cfg.device.username, cfg.device.password))
        if args.target in ("all", "aiport") and (args.target == "aiport" or cfg.aiport.enabled):
            checks.append(_uses_factory_creds(cfg.aiport.username, cfg.aiport.password))
        creds_hint = (
            "ubnt / ubnt"
            if all(checks)
            else "using your configured enrollment credentials"
        )
    print("\nNext steps:")
    print("  1. Start Keystone (if it was still running, stop and restart it now) to generate fresh MAC(s) and cert(s).")
    print(f"  2. Re-adopt the virtual device(s) in UniFi Protect -> UniFi Devices ({creds_hint}).")
    print(
        "  3. If Protect still shows the old cached MAC card, hard-refresh your browser and restart UniFi Protect."
    )
    return 0


def _read_persisted_device_state(state_dir: Path, configured_mac: str) -> tuple[str, bool] | None:
    """Read (MAC, adopted) from device-state.json without writing or mutating daemon state."""
    state_path = state_dir / "device-state.json"
    state: dict = {}
    if state_path.is_file():
        raw = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            state = raw
    persisted_mac = str(state.get("mac") or "").strip().upper()
    mac = persisted_mac or configured_mac.strip().upper()
    if not mac:
        return None
    return mac, bool(state.get("adopted", False))


def _cmd_announce(args: argparse.Namespace) -> int:
    config_path = macos_cli.default_config_path(args.config)
    try:
        cfg = _load_cli_config(config_path)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(f"announce: {exc}", file=sys.stderr)
        return 1

    host = (args.host or cfg.controller.host or "").strip()
    if not host:
        print("announce: no controller host configured (set controller.host or pass --host)", file=sys.stderr)
        return 1
    port = args.port if args.port is not None else cfg.device.discovery_controller_port
    if not 1 <= int(port) <= 65535:
        print(
            "announce: pass --port <UDP_PORT> (or set device.discovery_controller_port). "
            "On the Protect console, find unifi-protect's UDP discovery port with: "
            "ss -ulpn | grep unifi-protect",
            file=sys.stderr,
        )
        return 1

    if args.target == "aikey" and not cfg.device.enabled:
        print("announce: AI Key is disabled in config (device.enabled: false)", file=sys.stderr)
        return 1
    if args.target == "aiport" and not cfg.aiport.enabled:
        print("announce: AI Port is disabled in config (aiport.enabled: false)", file=sys.stderr)
        return 1

    specs: list[tuple[str, Path, DeviceConfig | AiPortConfig, str]] = []
    if args.target in ("all", "aikey") and cfg.device.enabled:
        specs.append(("AI Key", cfg.state_dir, cfg.device, cfg.device.advertise_ip))
    if args.target in ("all", "aiport") and cfg.aiport.enabled:
        specs.append(("AI Port", cfg.state_dir / "aiport", cfg.aiport, cfg.effective_aiport_advertise_ip))

    targets: list[tuple[str, DiscoveryTarget]] = []
    missing: list[str] = []
    try:
        for label, state_dir, dev_cfg, adv_ip in specs:
            persisted = _read_persisted_device_state(state_dir, dev_cfg.mac)
            if persisted is None:
                missing.append(f"{label} ({state_dir / 'device-state.json'})")
                continue
            mac, adopted = persisted
            info = {
                "mac": mac,
                "type": dev_cfg.model,
                "sysid": dev_cfg.sysid,
                "version": dev_cfg.firmware_version,
                "uptime": 1,
            }
            targets.append(
                (
                    dev_cfg.model,
                    DiscoveryTarget(
                        mac=mac,
                        advertise_ip=adv_ip,
                        hostname=dev_cfg.hostname,
                        info_provider=lambda info=info: info,
                        adopted_provider=lambda adopted=adopted: adopted,
                    ),
                )
            )
    except (OSError, ValueError) as exc:
        print(f"announce: failed to read persisted device state: {exc}", file=sys.stderr)
        return 1

    if not targets:
        joined = ", ".join(missing) or "configured devices"
        print(
            f"announce: no persisted device MAC found for {joined}. "
            "Start Keystone first so it generates its identity and listens for adoption.",
            file=sys.stderr,
        )
        return 1

    if missing:
        print(f"announce: skipping uninitialized target(s): {', '.join(missing)}", file=sys.stderr)

    failed = False
    for model, target in targets:
        try:
            dest_ip, dest_port = send_discovery_announce(target, host, int(port), source_port=cfg.device.discovery_port)
        except (OSError, ValueError) as exc:
            print(
                f"announce: failed to send discovery packet for {target.hostname} ({target.mac}): {exc}",
                file=sys.stderr,
            )
            failed = True
            continue
        print(
            f"Sent v1 discovery announce for {target.hostname} "
            f"({model}, MAC={target.mac}, IP={target.advertise_ip}, "
            f"adopted={target.adopted_provider()}) to {dest_ip}:{dest_port}"
        )
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog=APP_SLUG,
        description=f"{APP_NAME} v{APP_VERSION} — Open-source local AI Key for UniFi Protect",
    )
    parser.add_argument("--version", action="version", version=f"{APP_NAME} {APP_VERSION}")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_run = sub.add_parser("run", help="Start the local AI Key daemon")
    p_run.add_argument("-c", "--config", default=None, help="Path to YAML config file")

    p_trust = sub.add_parser("trust", help="Inspect and optionally pin UniFi Protect TLS certs")
    p_trust.add_argument("-c", "--config", default=None, help="Path to YAML config file")
    p_trust.add_argument("--pin", action="store_true", help="Save fetched fingerprints to state_dir")
    p_trust.add_argument("--control-fingerprint", default="", help="Expected control/media SHA-256")
    p_trust.add_argument("--search-fingerprint", default="", help="Expected search port SHA-256")
    p_trust.add_argument("--api-fingerprint", default="", help="Expected Protect integration API SHA-256")

    p_announce = sub.add_parser(
        "announce",
        help="Send a one-shot unicast v1 discovery packet to Protect (for cross-VLAN adoption)",
    )
    p_announce.add_argument("-c", "--config", default=None, help="Path to YAML config file")
    p_announce.add_argument("--host", default="", help="Override controller.host IP/hostname")
    p_announce.add_argument(
        "--port",
        type=int,
        default=None,
        help="Protect's UDP discovery port (on the console: ss -ulpn | grep unifi-protect)",
    )
    p_announce.add_argument(
        "--target",
        choices=_RESET_TARGETS,
        default="all",
        help="Which enabled device(s) to announce (default: all)",
    )

    p_init = sub.add_parser("init", help="Generate a starter YAML config file")
    p_init.add_argument("-o", "--output", default="config.yaml", help="Output path")
    p_init.add_argument("--controller", default="192.168.1.1", help="UniFi Protect IP/host")
    p_init.add_argument("--ollama", default="http://127.0.0.1:11434", help="Ollama base URL")
    p_init.add_argument("--model", default="qwen3.5:9b", help="Vision model name")
    p_init.add_argument("--force", action="store_true", help="Overwrite existing file")

    p_faces = sub.add_parser("faces", help="Inspect the known-faces gallery and test recognition")
    faces_sub = p_faces.add_subparsers(dest="faces_cmd", required=True)
    for name, help_text in (
        ("list", "Show gallery people, reference counts and similarity diagnostics"),
        ("sync", "Re-scan the gallery and refresh the embedding cache"),
    ):
        fp = faces_sub.add_parser(name, help=help_text)
        fp.add_argument("-c", "--config", default=None, help="Path to YAML config file")
        fp.add_argument("--json", action="store_true", help="Emit JSON")
        if name == "sync":
            fp.add_argument("--force", action="store_true", help="Ignore the cache and re-embed all")
    fp = faces_sub.add_parser("test", help="Detect and match faces in images or video files")
    fp.add_argument("paths", nargs="+", help="Image (.jpg/.png/.webp) or video (.mp4) files")
    fp.add_argument("-c", "--config", default=None, help="Path to YAML config file")
    fp.add_argument("--json", action="store_true", help="Emit JSON")
    fp.add_argument("--fps", type=float, default=2.0, help="Video sampling rate")
    fp.add_argument("--max-frames", type=int, default=60, help="Max frames per video")

    macos_cli.add_commands(sub)
    p_doctor = sub.add_parser("doctor", help="Check Keystone dependencies and network readiness")
    p_doctor.add_argument("-c", "--config", default=None, help="Path to YAML config file")

    p_reset = sub.add_parser(
        "reset-adoption",
        help="Clear adoption state, MACs, and device certs while keeping models and history",
    )
    p_reset.add_argument("-c", "--config", default=None, help="Path to YAML config file")
    p_reset.add_argument("--state-dir", default=None, help="Override state directory path")
    p_reset.add_argument(
        "--target",
        choices=_RESET_TARGETS,
        default="all",
        help="Which virtual device(s) to reset (default: all)",
    )
    p_reset.add_argument(
        "--keep-tls-pins",
        action="store_true",
        help="Keep pinned Protect controller TLS fingerprints (always kept for single-device resets)",
    )
    p_reset.add_argument(
        "--dry-run",
        action="store_true",
        help="List files that would be removed without modifying anything",
    )
    p_reset.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Skip interactive confirmation prompt",
    )

    args = parser.parse_args(argv)
    if args.subcommand == "macos":
        return macos_cli.command(args)
    if args.subcommand == "doctor":
        return doctor.command(args.config)
    if args.subcommand == "reset-adoption":
        return _cmd_reset_adoption(args)
    if args.subcommand == "init":
        return _cmd_init(args)
    if args.subcommand == "trust":
        return _cmd_trust(args)
    if args.subcommand == "announce":
        return _cmd_announce(args)
    if args.subcommand == "faces":
        return _cmd_faces(args)
    if args.subcommand == "run":
        cfg = _load_cli_config(args.config, report_env=True)
        asyncio.run(_run_daemon(cfg))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

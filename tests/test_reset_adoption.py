"""Tests for `keystone reset-adoption` and stale device certificate regeneration."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from cryptography import x509
from cryptography.x509.oid import NameOID

from keystone.cli import main as cli_main
from keystone.cli import reset_adoption_state
from keystone.tls import ensure_device_certificate


def test_standalone_trust_pins_api_without_contacting_search(tmp_path, monkeypatch):
    monkeypatch.setenv("KEYSTONE_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("KEYSTONE_CONTROLLER_HOST", "192.0.2.10")
    monkeypatch.setenv("KEYSTONE_DEVICE_ENABLED", "false")
    monkeypatch.setenv("KEYSTONE_AIPORT_ENABLED", "true")
    monkeypatch.setenv("KEYSTONE_CONTROLLER_API_KEY", "example-key")

    def fetch_certificate(host, port):
        assert host == "192.0.2.10" and port in (7442, 443)
        return b"test certificate"

    monkeypatch.setattr("keystone.cli.fetch_peer_certificate_der", fetch_certificate)
    assert cli_main(["trust", "--pin"]) == 0
    assert (tmp_path / "controller-control.sha256").is_file()
    assert (tmp_path / "controller-api.sha256").is_file()


def _seed_state(state_dir: Path) -> None:
    (state_dir / "aiport").mkdir(parents=True, exist_ok=True)
    (state_dir / "models" / "clip-vit-l-14").mkdir(parents=True, exist_ok=True)
    (state_dir / "faces" / "Alex").mkdir(parents=True, exist_ok=True)
    (state_dir / "ov_cache").mkdir(parents=True, exist_ok=True)

    # Adoption/identity files
    for name in ("device-state.json", "device-state.tmp", "device.crt", "device.key"):
        (state_dir / name).write_text("aikey", encoding="utf-8")
        (state_dir / "aiport" / name).write_text("aiport", encoding="utf-8")
    for name in (
        "controller-control.sha256",
        "controller-control.pem",
        "controller-search.sha256",
        "controller-search.pem",
        "controller-api.sha256",
        "controller-api.pem",
    ):
        (state_dir / name).write_text("pin", encoding="utf-8")

    # Data that must always be preserved
    (state_dir / "models" / "clip-vit-l-14" / "vision_model.onnx").write_bytes(b"weights")
    (state_dir / "faces" / "Alex" / "ref.jpg").write_bytes(b"jpg")
    (state_dir / "activity.sqlite3").write_bytes(b"sqlite")
    (state_dir / "ov_cache" / "blob.bin").write_bytes(b"blob")


def _assert_preserved(state_dir: Path) -> None:
    assert (state_dir / "models" / "clip-vit-l-14" / "vision_model.onnx").read_bytes() == b"weights"
    assert (state_dir / "faces" / "Alex" / "ref.jpg").read_bytes() == b"jpg"
    assert (state_dir / "activity.sqlite3").read_bytes() == b"sqlite"
    assert (state_dir / "ov_cache" / "blob.bin").read_bytes() == b"blob"


def test_reset_adoption_all_clears_identity_and_preserves_models_and_history(tmp_path: Path):
    state_dir = tmp_path / "state"
    _seed_state(state_dir)

    preview = reset_adoption_state(state_dir, dry_run=True)
    assert len(preview) == 14
    assert (state_dir / "device-state.json").is_file()

    removed = reset_adoption_state(state_dir, dry_run=False)
    assert len(removed) == 14
    assert not (state_dir / "device-state.json").exists()
    assert not (state_dir / "device.crt").exists()
    assert not (state_dir / "device.key").exists()
    assert not (state_dir / "controller-control.sha256").exists()
    assert not (state_dir / "controller-api.sha256").exists()
    assert not (state_dir / "aiport").exists()
    _assert_preserved(state_dir)


def test_reset_adoption_targets_single_device_and_keeps_pins(tmp_path: Path):
    state_dir = tmp_path / "state"
    _seed_state(state_dir)

    removed_aiport = reset_adoption_state(state_dir, target="aiport")
    assert len(removed_aiport) == 4
    assert not (state_dir / "aiport").exists()
    assert (state_dir / "device-state.json").is_file()
    assert (state_dir / "device.crt").is_file()
    assert (state_dir / "controller-control.sha256").is_file()
    _assert_preserved(state_dir)

    removed_aikey = reset_adoption_state(state_dir, target="aikey")
    assert len(removed_aikey) == 4
    assert not (state_dir / "device-state.json").exists()
    assert not (state_dir / "device.crt").exists()
    assert (state_dir / "controller-control.sha256").is_file()
    _assert_preserved(state_dir)


def test_reset_adoption_cli_confirm_dry_run_and_warnings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    state_dir = tmp_path / "state"
    _seed_state(state_dir)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "state_dir": str(state_dir),
                "controller": {"host": "192.0.2.10", "auto_pin_tls": False},
                "device": {"advertise_ip": "192.0.2.50", "mac": "021122334455"},
                "aiport": {"mac": "0266778899AA"},
            }
        ),
        encoding="utf-8",
    )

    # Dry run lists files without deleting anything.
    rc = cli_main(["reset-adoption", "-c", str(cfg_path), "--dry-run"])
    assert rc == 0
    out = capsys.readouterr()
    assert "Would remove" in out.out
    assert "device-state.json" in out.out
    assert "device.mac is pinned to 021122334455" in out.err
    assert "aiport.mac is pinned to 0266778899AA" in out.err
    assert "Protect 7.4.118+" in out.err
    assert (state_dir / "device-state.json").is_file()

    # Non-interactive without --yes refuses cleanly.
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    rc = cli_main(["reset-adoption", "-c", str(cfg_path)])
    assert rc == 1
    assert "pass --yes" in capsys.readouterr().err
    assert (state_dir / "device-state.json").is_file()

    # --yes executes reset and prints auto_pin_tls warning (with -c path) + Protect cache note.
    rc = cli_main(["reset-adoption", "-c", str(cfg_path), "--yes"])
    assert rc == 0
    out = capsys.readouterr()
    assert "Reset adoption state" in out.out
    assert f"keystone trust -c {cfg_path} --pin" in out.out
    assert "(ubnt / ubnt)" in out.out
    assert "hard-refresh your browser and restart UniFi Protect" in out.out
    assert not (state_dir / "device-state.json").exists()
    _assert_preserved(state_dir)

    # Second run is a clean no-op.
    rc = cli_main(["reset-adoption", "-c", str(cfg_path), "--yes"])
    assert rc == 0
    assert capsys.readouterr().out == f"No adoption state found in {state_dir.resolve()} (already clean).\n"


@pytest.mark.parametrize("flag", ["--yes", "--dry-run"])
def test_reset_adoption_cli_rejects_missing_state_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], flag: str
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("KEYSTONE_STATE_DIR", raising=False)
    config = tmp_path / "config.yaml"
    config.write_text("device:\n  advertise_ip: 192.0.2.50\n", encoding="utf-8")
    service_state = tmp_path / "service-state"
    _seed_state(service_state)
    files = {path: path.read_bytes() for path in service_state.rglob("*") if path.is_file()}

    assert cli_main(["reset-adoption", "-c", str(config), "--target", "aikey", flag]) == 1
    out = capsys.readouterr()
    assert out.out == ""
    assert out.err == (
        f"reset-adoption: state directory {tmp_path.resolve() / 'state'} does not exist; "
        "pass --state-dir with the directory Keystone runs with (/var/lib/keystone for the Linux installer)\n"
    )
    assert not (tmp_path / "state").exists()
    assert {path: path.read_bytes() for path in service_state.rglob("*") if path.is_file()} == files


def test_reset_adoption_cli_warns_for_search_pin_and_custom_creds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    state_dir = tmp_path / "state"
    _seed_state(state_dir)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "state_dir": str(state_dir),
                "controller": {
                    "host": "192.0.2.10",
                    "auto_pin_tls": False,
                    "control_fingerprint": "a" * 64,
                },
                "device": {
                    "advertise_ip": "192.0.2.50",
                    "username": "admin",
                    "password": "custom-secret-password",
                },
                "embeddings": {"enabled": True},
            }
        ),
        encoding="utf-8",
    )

    rc = cli_main(["reset-adoption", "-c", str(cfg_path), "--yes"])
    assert rc == 0
    out = capsys.readouterr().out
    assert f"keystone trust -c {cfg_path} --pin" in out
    assert "configured enrollment credentials" in out
    assert "(ubnt / ubnt)" not in out


def test_reset_adoption_cli_state_dir_override_and_keep_pins(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    state_dir = tmp_path / "state"
    _seed_state(state_dir)

    rc = cli_main(["reset-adoption", "--state-dir", str(state_dir), "--keep-tls-pins", "--yes"])
    assert rc == 0
    assert "8 file(s) removed" in capsys.readouterr().out
    assert not (state_dir / "device-state.json").exists()
    assert not (state_dir / "aiport").exists()
    assert (state_dir / "controller-control.sha256").is_file()
    _assert_preserved(state_dir)


def test_reset_adoption_rejects_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    real_dir = tmp_path / "real"
    _seed_state(real_dir)
    outside = tmp_path / "outside.json"
    outside.write_text("keep", encoding="utf-8")

    link_dir = tmp_path / "link_state"
    link_dir.symlink_to(real_dir)
    with pytest.raises(ValueError, match="symlinked state_dir"):
        reset_adoption_state(link_dir)

    # Configured YAML state_dir symlink is rejected before resolution.
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump({"state_dir": str(link_dir), "controller": {"host": "192.0.2.10"}}),
        encoding="utf-8",
    )
    assert cli_main(["reset-adoption", "-c", str(cfg_path), "--yes"]) == 1
    assert "symlinked state_dir" in capsys.readouterr().err
    assert (real_dir / "device-state.json").is_file()

    # KEYSTONE_STATE_DIR env symlink is also rejected before resolution.
    monkeypatch.setenv("KEYSTONE_STATE_DIR", str(link_dir))
    assert cli_main(["reset-adoption", "--yes"]) == 1
    assert "symlinked state_dir" in capsys.readouterr().err
    assert (real_dir / "device-state.json").is_file()
    monkeypatch.delenv("KEYSTONE_STATE_DIR")

    (real_dir / "device-state.json").unlink()
    (real_dir / "device-state.json").symlink_to(outside)
    with pytest.raises(ValueError, match="symlinked state file"):
        reset_adoption_state(real_dir)
    assert outside.is_file()


def test_ensure_device_certificate_regenerates_on_mac_change_or_corruption(tmp_path: Path):
    state_dir = tmp_path / "state"
    cert_path, key_path = ensure_device_certificate(state_dir, "021122334455", "192.0.2.50")
    first_cert = cert_path.read_bytes()
    first_key = key_path.read_bytes()

    # Same MAC reuses existing cert and key verbatim.
    ensure_device_certificate(state_dir, "021122334455", "192.0.2.50")
    assert cert_path.read_bytes() == first_cert
    assert key_path.read_bytes() == first_key

    # Different MAC (e.g. after manually wiping device-state.json) regenerates both cert and key.
    ensure_device_certificate(state_dir, "02AABBCCDDEE", "192.0.2.50")
    assert cert_path.read_bytes() != first_cert
    assert key_path.read_bytes() != first_key
    cert = x509.load_pem_x509_certificate(cert_path.read_bytes())
    cns = [attr.value for attr in cert.subject.get_attributes_for_oid(NameOID.COMMON_NAME)]
    assert cns == ["02AABBCCDDEE"]

    # Corrupt cert file is also regenerated cleanly.
    cert_path.write_text("not-a-pem-cert", encoding="utf-8")
    ensure_device_certificate(state_dir, "02AABBCCDDEE", "192.0.2.50")
    cert = x509.load_pem_x509_certificate(cert_path.read_bytes())
    assert [attr.value for attr in cert.subject.get_attributes_for_oid(NameOID.COMMON_NAME)] == [
        "02AABBCCDDEE"
    ]

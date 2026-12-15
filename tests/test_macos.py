"""Native macOS paths with no changes to host services or settings."""

import argparse
import ctypes
import errno
import json
import plistlib
import pwd
import socket
import subprocess
import sys
from importlib.resources import files
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml

from keystone import discovery, doctor, homebrew, launchd, macos_cli, macos_metrics, macos_postgres
from keystone.config import Config, load_config
from keystone.macos_power import prevent_idle_sleep
from keystone.postgres import build_psql_command


def test_homebrew_tool_paths(monkeypatch):
    tools = {
        "/opt/homebrew/bin/ffmpeg",
        "/usr/local/opt/postgresql@18/bin/psql",
    }
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(homebrew.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(homebrew.shutil, "which", lambda name: str(name) if str(name) in tools else None)
    assert Config().resolve_defaults().ffmpeg_path == "/opt/homebrew/bin/ffmpeg"
    assert homebrew.resolve_tool("psql") == "/usr/local/opt/postgresql@18/bin/psql"
    argv, _ = build_psql_command("")
    assert argv[0] == "/usr/local/opt/postgresql@18/bin/psql"
    assert argv[argv.index("-h") + 1] == "/tmp"
    monkeypatch.setenv("KEYSTONE_DEVICE_PSQL_PATH", "/example/psql")
    assert load_config().device.psql_path == "/example/psql"
    assert not load_config(use_env=False).device.psql_path


def test_memory_statistics(monkeypatch):
    class Libc:
        def mach_host_self(self):
            return 42

        def host_statistics64(self, host, flavor, out, count):
            assert host == 42 and flavor == 4
            assert count._obj.value == ctypes.sizeof(macos_metrics._VMStatistics) // 4
            out._obj.active = 30
            out._obj.wired = 20
            out._obj.compressed = 10
            return 0

        mach_port_deallocate = MagicMock()

    libc = Libc()
    monkeypatch.setattr(ctypes, "c_uint32", ctypes.c_uint)  # same ABI on macOS and Linux
    monkeypatch.setattr(macos_metrics, "_host_memory_api", lambda: (libc, 409600, 4096))
    monkeypatch.setattr(ctypes.c_uint32, "in_dll", lambda _lib, _name: 15)
    assert macos_metrics.memory_percent() == 60.0
    libc.mach_port_deallocate.assert_called_once_with(15, 42)


@pytest.mark.skipif(sys.platform != "darwin", reason="requires the Mach host counters")
def test_native_memory_statistics():
    assert 0 < macos_metrics.memory_percent() <= 100


def test_launchd_consumes_and_frees_fds(monkeypatch):
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    address = listener.getsockname()
    raw_fds = (ctypes.c_int * 1)(listener.detach())
    lib = MagicMock()

    def check_in(name, descriptors, count):
        assert name == b"aiport-https"
        ctypes.cast(descriptors, ctypes.POINTER(ctypes.POINTER(ctypes.c_int)))[0] = raw_fds
        count._obj.value = 1
        return 0

    lib.launch_activate_socket.side_effect = check_in
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(launchd.ctypes, "CDLL", lambda *_: lib)
    sock, = launchd.activated_sockets(launchd.AIPORT_SOCKET)
    with sock:
        assert sock.getsockname() == address
        assert not sock.get_inheritable()
    lib.free.assert_called_once()

    lib.launch_activate_socket.side_effect = None
    lib.launch_activate_socket.return_value = errno.ESRCH
    assert launchd.activated_sockets(launchd.AIPORT_SOCKET) == []


def test_power_assertion_released(monkeypatch):
    cf = MagicMock()
    cf.CFStringCreateWithCString.side_effect = [1, 2]
    kit = MagicMock()

    def create(_type, _level, _name, result):
        result._obj.value = 34
        return 0

    kit.IOPMAssertionCreateWithName.side_effect = create
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(ctypes, "CDLL", lambda path: kit if "IOKit" in path else cf)
    monkeypatch.delenv("KEYSTONE_MACOS_PREVENT_SLEEP", raising=False)
    with pytest.raises(RuntimeError), prevent_idle_sleep():
        raise RuntimeError("daemon stopped")
    assert kit.IOPMAssertionRelease.call_args.args[0].value == 34
    assert cf.CFRelease.call_count == 2
    kit.reset_mock()
    monkeypatch.setenv("KEYSTONE_MACOS_PREVENT_SLEEP", "false")
    with prevent_idle_sleep():
        pass
    kit.IOPMAssertionCreateWithName.assert_not_called()


async def test_multicast_prefers_interface_and_falls_back(monkeypatch):
    loop = discovery.asyncio.get_running_loop()
    sock = MagicMock()
    interfaces = []

    def sockopt(_level, opt, data):
        if opt == socket.IP_ADD_MEMBERSHIP:
            interfaces.append(socket.inet_ntoa(data[4:]))
            if interfaces[-1] == "192.0.2.20":
                raise OSError("interface not available")

    sock.setsockopt.side_effect = sockopt

    async def create_endpoint(_, *, sock):
        return MagicMock(), None

    monkeypatch.setattr(discovery.socket, "socket", lambda *_: sock)
    monkeypatch.setattr(loop, "create_datagram_endpoint", create_endpoint)
    service = discovery.DiscoveryService(
        port=10001, advertise_ip="192.0.2.20", info_provider=dict, adopted_provider=bool,
    )
    await service.start()
    await service.stop()
    assert interfaces == ["192.0.2.20", "0.0.0.0"]


def test_sql_bundle_matches_docker():
    root = Path(__file__).resolve().parents[1]
    assert files("keystone").joinpath("data/init-protect-db.sql").read_bytes() == (
        root / "docker/init-protect-db.sql"
    ).read_bytes()


def test_managed_hba_keeps_order_and_is_idempotent():
    source = "# user rules\nlocal all all trust\n"
    hba = macos_postgres.managed_block(source, "local postgres keystone peer map=keystone")
    assert hba.index("peer map=keystone") < hba.index("trust")
    assert macos_postgres.managed_block(hba, "local postgres keystone peer map=keystone") == hba
    assert macos_postgres.managed_block(hba, "local all keystone reject").endswith(source)
    with pytest.raises(ValueError, match="Missing"):
        macos_postgres.managed_block("# BEGIN keystone\n", "ignored")


def test_setup_preserves_config_on_rerun(tmp_path, monkeypatch, capsys):
    cluster = macos_postgres.Cluster(tmp_path, "postgresql@18")
    monkeypatch.setattr(macos_cli, "find_cluster", lambda *_: cluster)
    provision = MagicMock()
    monkeypatch.setattr(macos_cli, "provision", provision)
    path = tmp_path / "etc" / "config.yaml"
    args = argparse.Namespace(
        config=path, controller="192.0.2.10", non_interactive=True, ollama="disabled"
    )
    macos_cli._setup(args, tmp_path)
    out = capsys.readouterr().out
    assert f"keystone run -c {path}" in out
    assert f"sudo keystone macos install-daemons -c {path}" in out
    assert f"keystone doctor -c {path}" in out
    assert "brew services start keystone" not in out
    assert yaml.safe_load(path.read_text())["device"]["postgres_admin_url"] == macos_postgres.PG_ADMIN_URL
    assert path.stat().st_mode & 0o777 == 0o640
    assert (tmp_path / "var/lib/keystone").is_dir()
    original = path.read_text() + "# operator note\n"
    path.write_text(original)
    args.controller = None
    args.ollama = None
    macos_cli._setup(args, tmp_path)
    assert path.read_text() == original
    assert provision.call_count == 2
    assert provision.call_args.args[:2] == (cluster, "192.0.2.10")

    default_args = argparse.Namespace(
        config=None, controller="192.0.2.10", non_interactive=True, ollama="disabled"
    )
    macos_cli._setup(default_args, tmp_path)
    default_out = capsys.readouterr().out
    assert "brew services start keystone" not in default_out
    assert "sudo keystone macos install-daemons\n" in default_out


def test_provision_hba_preserves_owner_tcp_and_rejects_auto_conf_override(tmp_path, monkeypatch):
    data = tmp_path / "var/postgresql@18"
    data.mkdir(parents=True)
    for name in ("postgresql.conf", "pg_hba.conf", "pg_ident.conf"):
        (data / name).write_text("host all all 127.0.0.1/32 trust\n")
    (data / "keystone-server.crt").write_text("cert")
    (data / "keystone-server.key").write_text("key")
    cluster = macos_postgres.Cluster(tmp_path, "postgresql@18")
    valid_rows = "\n".join(
        f"{k}\t{v}\t{data / 'keystone.conf'}"
        for k, v in macos_postgres._REQUIRED_SETTINGS.items()
    )

    executed: list[str] = []

    def fake_sql(_self, statement: str, *, database: str = "postgres", directory: str = "/tmp") -> str:
        s = statement.strip()
        executed.append(s)
        if s == "SHOW data_directory;":
            return str(data)
        if s == "SHOW server_encoding;":
            return "UTF8"
        if s == "SHOW config_file;":
            return str(data / "postgresql.conf")
        if s == "SHOW hba_file;":
            return str(data / "pg_hba.conf")
        if s == "SHOW ident_file;":
            return str(data / "pg_ident.conf")
        if "SELECT DISTINCT ON (name)" in s:
            return valid_rows
        return ""

    monkeypatch.setattr(macos_postgres.Cluster, "sql", fake_sql)
    macos_postgres._provision(cluster, "/tmp", "192.0.2.10", "operator", ["192.0.2.1/32"])
    assert not any("ALTER ROLE keystone CREATEROLE" in stmt for stmt in executed)
    hba = (data / "pg_hba.conf").read_text()
    assert 'host all "operator" all reject' not in hba
    assert "hostssl unifi-protect unifi-protect 192.0.2.10/32 scram-sha-256" in hba
    # A console that routes Keystone's VLAN connects from its address on that VLAN.
    peer_rule = "hostssl unifi-protect unifi-protect 192.0.2.1/32 scram-sha-256"
    assert hba.index(peer_rule) < hba.index("host all unifi-protect all reject")
    assert "host all all 127.0.0.1/32 trust" in hba

    overridden = valid_rows.replace(
        f"listen_addresses\t*\t{data / 'keystone.conf'}",
        f"listen_addresses\tlocalhost\t{data / 'postgresql.auto.conf'}",
    )
    with pytest.raises(RuntimeError, match="listen_addresses.*postgresql.auto.conf"):
        macos_postgres._check_effective_settings(overridden)


def _install_env(tmp_path, monkeypatch, *, loaded: set[str], running: bool = False):
    """Fake a Homebrew prefix and launchd; launchctl and pg_ctl calls are recorded, not run."""
    prefix = tmp_path / "brew"
    (prefix / "bin").mkdir(parents=True)
    (prefix / "bin/brew").write_text("")
    (prefix / "bin/keystone").write_text("")
    (prefix / "bin/keystone").chmod(0o755)
    pg_bin = prefix / "opt/postgresql@18/bin"
    pg_bin.mkdir(parents=True)
    for exe in ("psql", "postgres"):
        (pg_bin / exe).write_text("")
        (pg_bin / exe).chmod(0o755)
    pg_data = prefix / "var/postgresql@18"
    pg_data.mkdir(parents=True)
    (pg_data / "keystone.conf").write_text("ssl = on\n")
    cfg_path = prefix / "etc/keystone/config.yaml"
    cfg_path.parent.mkdir(parents=True)
    cfg_path.write_text(yaml.safe_dump({
        "state_dir": str(prefix / "var/lib/keystone"),
        "controller": {"host": "192.0.2.10"},
        "device": {"psql_path": str(pg_bin / "psql")},
    }))

    daemons = tmp_path / "LaunchDaemons"
    daemons.mkdir()
    owner_home = tmp_path / "home"
    (owner_home / "Library/LaunchAgents").mkdir(parents=True)
    owner = pwd.struct_passwd(("operator", "", 501, 20, "", str(owner_home), "/bin/zsh"))
    monkeypatch.setattr(macos_cli, "DAEMONS", daemons)
    monkeypatch.setattr(macos_cli.pwd, "getpwuid", lambda _uid: owner)
    monkeypatch.setattr(macos_cli.os, "chown", lambda *_a: None)
    orig_stat = Path.stat

    def fake_stat(self: Path, *, follow_symlinks: bool = True):
        st = orig_stat(self, follow_symlinks=follow_symlinks)
        if self in (prefix / "bin/brew", pg_data):
            return type("S", (), {"st_uid": 501, "st_mode": st.st_mode})()
        return st

    monkeypatch.setattr(Path, "stat", fake_stat)

    env = argparse.Namespace(
        prefix=prefix, daemons=daemons, agents=owner_home / "Library/LaunchAgents",
        calls=[], kwargs={}, loaded=set(loaded), running=running, stoppable=True,
        bootout_code=0, fail_bootstrap=False,
    )

    def fake_run(*argv, check=True, **kwargs):
        cmd = tuple(str(a) for a in argv)

        def result(code: int = 0):
            return subprocess.CompletedProcess(argv, code, "", "")

        env.calls.append(cmd)
        env.kwargs[cmd] = kwargs
        if cmd[:2] == (macos_cli.LAUNCHCTL, "print"):
            return result(0 if cmd[2] in env.loaded else 113)
        if cmd[:2] == (macos_cli.LAUNCHCTL, "bootout"):
            env.loaded.discard(cmd[2])
            return result(env.bootout_code)
        if cmd[:3] == (macos_cli.LAUNCHCTL, "bootstrap", "system") and cmd[3].endswith(f"{macos_cli.LABEL}.plist"):
            if env.fail_bootstrap and check:
                raise RuntimeError("bootstrap failed")
        if Path(cmd[0]).name == "pg_ctl":
            if "stop" in cmd:
                env.running = env.running and not env.stoppable
                return result()
            return result(0 if env.running else 3)
        return result()

    monkeypatch.setattr(macos_cli, "run", fake_run)
    monkeypatch.setattr(macos_postgres, "run", fake_run)
    env.args = argparse.Namespace(config=cfg_path, with_ollama=False, configure_power=False)
    return env


def test_install_daemons_rolls_back_previous_services_on_failure(tmp_path, monkeypatch):
    env = _install_env(
        tmp_path, monkeypatch, loaded={"gui/501/homebrew.mxcl.keystone", f"system/{macos_cli.LABEL}.postgres"},
    )
    env.fail_bootstrap = True
    old_pg_plist = env.daemons / f"{macos_cli.LABEL}.postgres.plist"
    old_pg_bytes = b"<plist>old-pg</plist>"
    old_pg_plist.write_bytes(old_pg_bytes)
    brew_agent = env.agents / "homebrew.mxcl.keystone.plist"
    brew_agent.write_text("<plist>brew-agent</plist>")

    with pytest.raises(RuntimeError, match="bootstrap failed"):
        macos_cli._install(env.args, env.prefix)

    assert old_pg_plist.read_bytes() == old_pg_bytes
    assert not (env.daemons / f"{macos_cli.LABEL}.plist").exists()
    assert brew_agent.is_file()
    assert (macos_cli.LAUNCHCTL, "bootstrap", "system", str(old_pg_plist)) in env.calls
    assert (macos_cli.LAUNCHCTL, "bootstrap", "gui/501", str(brew_agent)) in env.calls


def test_install_daemons_stops_brew_postgres_that_outlives_bootout(tmp_path, monkeypatch):
    # Smart shutdown keeps a booted-out postmaster alive while Protect stays connected (#122).
    brew_pg = "user/501/homebrew.mxcl.postgresql@18"
    env = _install_env(tmp_path, monkeypatch, loaded={brew_pg}, running=True)
    env.bootout_code = macos_cli.BOOTOUT_IN_PROGRESS
    brew_agent = env.agents / "homebrew.mxcl.postgresql@18.plist"
    brew_agent.write_text("<plist>brew-postgres</plist>")

    macos_cli._install(env.args, env.prefix)

    pg_ctl = str(env.prefix / "opt/postgresql@18/bin/pg_ctl")
    pg_data = str(env.prefix / "var/postgresql@18")
    fast_stop = (pg_ctl, "-D", pg_data, "-m", "fast", "-w", "-t", str(macos_cli.STOP_TIMEOUT_S), "stop")
    daemon_plist = env.daemons / f"{macos_cli.LABEL}.postgres.plist"
    order = [
        (macos_cli.LAUNCHCTL, "bootout", brew_pg),
        fast_stop,
        (macos_cli.LAUNCHCTL, "bootstrap", "system", str(daemon_plist)),
    ]
    assert [env.calls.index(cmd) for cmd in order] == sorted(env.calls.index(cmd) for cmd in order)
    assert env.kwargs[fast_stop]["user"] == 501
    assert ("/bin/rm", "-f", str(brew_agent)) in env.calls
    assert plistlib.loads(daemon_plist.read_bytes())["EnvironmentVariables"]["LC_ALL"] == "en_US.UTF-8"


def test_install_daemons_fails_when_postgres_keeps_running(tmp_path, monkeypatch):
    env = _install_env(tmp_path, monkeypatch, loaded={"gui/501/homebrew.mxcl.postgresql@18"}, running=True)
    env.stoppable = False
    brew_agent = env.agents / "homebrew.mxcl.postgresql@18.plist"
    brew_agent.write_text("<plist>brew-postgres</plist>")
    with pytest.raises(RuntimeError, match="Could not stop the running postgresql@18"):
        macos_cli._install(env.args, env.prefix)
    assert [cmd for cmd in env.calls if cmd[1:2] == ("bootstrap",)] == [
        (macos_cli.LAUNCHCTL, "bootstrap", "gui/501", str(brew_agent)),
    ]


def test_install_daemons_refuses_cluster_started_outside_launchd(tmp_path, monkeypatch):
    env = _install_env(tmp_path, monkeypatch, loaded=set(), running=True)
    with pytest.raises(RuntimeError, match="running outside launchd"):
        macos_cli._install(env.args, env.prefix)
    assert env.running
    assert not any(cmd[1:2] in (("bootout",), ("bootstrap",)) or "stop" in cmd for cmd in env.calls)


def test_uninstall_waits_for_jobs_to_exit(tmp_path, monkeypatch):
    target = f"system/{macos_cli.LABEL}.postgres"
    plist = tmp_path / f"{macos_cli.LABEL}.postgres.plist"
    plist.write_bytes(b"<plist/>")
    state = {"booted_out": False, "polls_until_exit": 2}

    def fake_run(*argv, check=True, **_kwargs):
        if argv[1] == "bootout":
            state["booted_out"] = True
            return subprocess.CompletedProcess(argv, macos_cli.BOOTOUT_IN_PROGRESS, "", "")
        loaded = argv[2] == target and not (state["booted_out"] and state["polls_until_exit"] == 0)
        if loaded and state["booted_out"]:
            state["polls_until_exit"] -= 1
        return subprocess.CompletedProcess(argv, 0 if loaded else 113, "", "")

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(macos_cli.os, "geteuid", lambda: 0)
    monkeypatch.setattr(macos_cli.time, "sleep", lambda _s: None)
    monkeypatch.setattr(macos_cli, "DAEMONS", tmp_path)
    monkeypatch.setattr(macos_cli, "run", fake_run)
    assert macos_cli.command(argparse.Namespace(macos_command="uninstall-daemons")) == 0
    assert state["polls_until_exit"] == 0
    assert not plist.exists()


def test_bootout_rejects_unexpected_launchctl_errors(monkeypatch):
    def fake_run(*argv, check=True, **_kwargs):
        code = 0 if argv[1] == "print" else 5
        return subprocess.CompletedProcess(argv, code, "", "Boot-out failed: 5: Input/output error")

    monkeypatch.setattr(macos_cli, "run", fake_run)
    with pytest.raises(RuntimeError, match="Input/output error"):
        macos_cli._bootout("system/example")


def test_doctor_postgres_dsn_targets_and_disabled_embeddings(tmp_path, monkeypatch):
    assert doctor._postgres_tcp_target("postgresql://user:pw@192.0.2.30:5433/postgres") == ("192.0.2.30", 5433)
    assert doctor._postgres_tcp_target("postgresql:///postgres?host=192.0.2.31&port=5434") == ("192.0.2.31", 5434)
    assert doctor._postgres_tcp_target("postgresql:///postgres?host=/tmp&port=5435") == ("127.0.0.1", 5435)
    assert doctor._postgres_tcp_target("host=192.0.2.32 port=5436 dbname=postgres") == ("192.0.2.32", 5436)
    assert doctor._postgres_tcp_target("host=/tmp port=5437 dbname=postgres") == ("127.0.0.1", 5437)

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "state_dir": str(tmp_path / "state"),
        "controller": {"host": "192.0.2.10", "control_port": 7442, "search_port": 7443, "media_port": 7444},
        "device": {"sync_postgres_password": False, "discovery_enabled": False},
        "embeddings": {"enabled": False},
        "vision": {"provider": "disabled"},
        "web": {"enabled": False},
    }))
    probed_ports: list[int] = []
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(doctor, "_probe_process", lambda *_a, **_kw: "ok")
    monkeypatch.setattr(doctor, "_tcp_open", lambda _host, port: (probed_ports.append(port) or port != 7443))
    monkeypatch.setattr(doctor, "_listener", lambda *_a: None)
    assert doctor.command(str(cfg_path)) == 0
    assert probed_ports == [7442, 7444]


def test_launchdaemon_plists_use_nonroot_and_configured_port(tmp_path):
    cluster = macos_postgres.Cluster(tmp_path, "postgresql@18")
    owner = pwd.struct_passwd(("operator", "", 501, 20, "", "/Users/operator", "/bin/zsh"))
    cfg = Config()
    cfg.device.bind_host = "192.0.2.20"
    cfg.aiport.enabled = True
    plists = macos_cli._plists(tmp_path, cluster, cfg, tmp_path / "config.yaml", owner, with_ollama=True)
    assert set(plists) == set(macos_cli.LABELS)
    for plist in plists.values():
        assert plistlib.loads(plistlib.dumps(plist))["UserName"] == "operator"
    assert plists[macos_cli.LABEL]["Sockets"][launchd.AIPORT_SOCKET] == {
        "SockFamily": "IPv4", "SockType": "stream", "SockProtocol": "TCP",
        "SockNodeName": "192.0.2.20", "SockServiceName": "443",
    }
    cfg.aiport.mgmt_port = 8443
    plists = macos_cli._plists(tmp_path, cluster, cfg, tmp_path / "config.yaml", owner, with_ollama=False)
    assert "Sockets" not in plists[macos_cli.LABEL]
    assert len(plists) == 2


def test_doctor_postgres_probes_permissions_without_persisting_changes(monkeypatch):
    cfg = Config()
    cfg.device.postgres_admin_url = macos_postgres.PG_ADMIN_URL
    process = MagicMock(side_effect=["", "3"])
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(doctor, "_postgres_tls", lambda host, port: (host, port) == ("127.0.0.1", 5432))
    monkeypatch.setattr(doctor, "_probe_process", process)
    assert doctor._postgres_checks(cfg, "/example/psql") == (True, True, True)
    first_sql = process.call_args_list[0].kwargs["stdin"]
    assert 'SET ROLE "unifi-protect";' in first_sql
    assert first_sql.endswith("ROLLBACK;\n")
    assert process.call_args_list[1].args[0][-2:] == ["-d", "unifi-protect"]


def test_doctor_postgres_falls_back_to_legacy_alter_role_probe(monkeypatch):
    process = MagicMock(side_effect=[None, "", "3"])
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(doctor, "_probe_process", process)

    assert doctor._postgres_permissions("postgresql:///postgres", "/example/psql") == (True, True)
    assert 'SET ROLE "unifi-protect";' in process.call_args_list[0].kwargs["stdin"]
    assert process.call_args_list[1].kwargs["stdin"] == (
        'BEGIN; ALTER ROLE "unifi-protect" LOGIN; ROLLBACK;\n'
    )


def test_doctor_postgres_reports_false_when_both_role_probes_fail(monkeypatch):
    process = MagicMock(side_effect=[None, None, "3"])
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(doctor, "_probe_process", process)

    assert doctor._postgres_permissions("postgresql:///postgres", "/example/psql") == (False, True)


@pytest.mark.parametrize(("status", "expected"), [
    ({"discovery": {"datagramsReceived": 0, "replyAttempts": 0, "socketErrors": 0}}, "WARN"),
    ({"discovery": {"datagramsReceived": 2, "replyAttempts": 1, "socketErrors": 0}}, "INFO  UDP"),
    ({"discovery": {"datagramsReceived": 1, "replyAttempts": 1, "socketErrors": 1}}, "WARN"),
    ({"discovery": {"datagramsReceived": 0, "replyAttempts": 0, "unicastAnnounces": 1, "socketErrors": 0}}, "INFO  UDP"),
    ({"discovery": {"datagramsReceived": 0, "replyAttempts": 0, "socketErrors": 0},
      "control": {"enabled": True, "adopted": True}, "aiport": {"enabled": False}}, "INFO  UDP"),
    ({"discovery": {"datagramsReceived": 0, "replyAttempts": 0, "socketErrors": 0},
      "control": {"enabled": True, "adopted": False}}, "WARN"),
    ({"discovery": {"datagramsReceived": 0, "replyAttempts": 0, "socketErrors": 0},
      "control": {"enabled": True, "adopted": True}, "aiport": {"enabled": True, "adopted": False}}, "WARN"),
    ({"discovery": {"datagramsReceived": 0, "replyAttempts": 0, "socketErrors": 0}, "control": "invalid"},
     "counters unavailable"),
    ({}, "counters unavailable"),
    ({"discovery": None}, "counters unavailable"),
])
def test_doctor_live_discovery_counts(status, expected, monkeypatch, capsys):
    cfg = Config()
    cfg.web.bind_host = "0.0.0.0"
    conn = MagicMock()
    http = MagicMock(return_value=conn)
    monkeypatch.setattr(doctor, "HTTPConnection", http)
    response = conn.getresponse.return_value
    response.status = 200
    response.read.return_value = json.dumps(status).encode()
    doctor._report_discovery(cfg)
    assert expected in capsys.readouterr().out
    http.assert_called_once_with("127.0.0.1", cfg.web.port, timeout=2)
    conn.request.assert_called_once_with("GET", "/api/status")


def test_discovery_counts_datagrams_separately_from_replies_and_errors():
    target = discovery.DiscoveryTarget(
        mac="020000000001", advertise_ip="192.0.2.20", hostname="keystone",
        info_provider=lambda: {"mac": "020000000001"}, adopted_provider=bool,
    )
    protocol = discovery.DiscoveryProtocol([target])
    transport = MagicMock()
    protocol.connection_made(transport)
    addr = ("192.0.2.10", 50000)
    protocol.datagram_received(b"invalid", addr)
    assert protocol.datagrams_received == 1
    assert protocol.reply_attempts == 0
    # asyncio reports UDP errors through error_received, even before sendto returns.
    transport.sendto.side_effect = lambda *_: protocol.error_received(OSError("unreachable"))
    protocol.datagram_received(bytes.fromhex("01000000"), addr)
    assert protocol.datagrams_received == 2
    assert protocol.reply_attempts == 1
    assert protocol.socket_errors == 1

"""Provision Find Anything in a Homebrew-owned PostgreSQL cluster."""

from __future__ import annotations

import os
import shlex
import socket
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

from .homebrew import POSTGRES_FORMULAS

PG_PORT = 5432
PG_SOCKET = "/tmp"
PG_ADMIN_URL = "postgresql://keystone@/postgres?host=/tmp&port=5432"
PG_EXTENSIONS = "'vector', 'pg_trgm', 'intarray'"
BEGIN = "# BEGIN keystone"
END = "# END keystone"


def run(*argv: str | Path, stdin: str | None = None, check: bool = True, **kwargs):
    result = subprocess.run(
        argv, input=stdin, capture_output=True, text=True, timeout=90, **kwargs
    )
    if check and result.returncode:
        raise RuntimeError(f"{Path(argv[0]).name} failed: {result.stderr.strip() or result.stdout.strip()}")
    return result


def write_file(path: Path, contents: bytes, mode: int) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing to replace symlink {path}")
    if path.exists() and path.read_bytes() == contents:
        path.chmod(mode)
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            os.fchmod(stream.fileno(), mode)
            stream.write(contents)
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def managed_block(text: str, body: str, *, first: bool = True) -> str:
    """Replace our block and preserve operator rules. HBA uses first-match order."""
    remainder = []
    inside = False
    for line in text.splitlines(keepends=True):
        if line.rstrip() == BEGIN:
            if inside:
                raise ValueError("Nested Keystone PostgreSQL config blocks")
            inside = True
        elif line.rstrip() == END:
            if not inside:
                raise ValueError("Unexpected Keystone PostgreSQL config end marker")
            inside = False
        elif not inside:
            remainder.append(line)
    if inside:
        raise ValueError("Missing Keystone PostgreSQL config end marker")
    original = "".join(remainder)
    block = f"{BEGIN}\n{body.rstrip()}\n{END}\n"
    if first:
        return block + original
    return (original if not original or original.endswith("\n") else original + "\n") + block


@dataclass(frozen=True)
class Cluster:
    prefix: Path
    formula: str

    @property
    def bin(self) -> Path:
        return self.prefix / "opt" / self.formula / "bin"

    @property
    def data(self) -> Path:
        return self.prefix / "var" / self.formula

    def ctl(self, *args: str | Path, check: bool = True, **kwargs):
        return run(self.bin / "pg_ctl", "-D", self.data, *args, check=check, **kwargs)

    def sql(self, statement: str, *, database: str = "postgres", directory: str = PG_SOCKET) -> str:
        env = {key: val for key, val in os.environ.items() if not key.startswith("PG")}
        return run(
            self.bin / "psql", "-XwqAt", "-v", "ON_ERROR_STOP=1",
            "-h", directory, "-p", str(PG_PORT), "-d", database, stdin=statement, env=env,
        ).stdout.strip()


def find_cluster(prefix: Path, psql_path: str = "") -> Cluster:
    candidates = []
    for formula in POSTGRES_FORMULAS:
        cluster = Cluster(prefix, formula)
        if not (cluster.data / "PG_VERSION").is_file() or not (cluster.bin / "pg_config").is_file():
            continue
        if psql_path and Path(psql_path).resolve() != (cluster.bin / "psql").resolve():
            continue
        sharedir = Path(run(cluster.bin / "pg_config", "--sharedir").stdout.strip())
        if (sharedir / "extension/vector.control").is_file():
            candidates.append(cluster)
    if not candidates:
        raise RuntimeError("No pgvector-capable Homebrew cluster found. Install postgresql@18 and pgvector.")

    # Match the server already serving the standard socket before choosing a stopped cluster.
    for cluster in candidates:
        if cluster.ctl("status", check=False).returncode == 0:
            pid_file = (cluster.data / "postmaster.pid").read_text().splitlines()
            if len(pid_file) >= 5 and pid_file[3] == str(PG_PORT) and pid_file[4] == PG_SOCKET:
                return cluster
    with socket.socket() as probe:
        probe.settimeout(1)
        busy = probe.connect_ex(("127.0.0.1", PG_PORT)) == 0
    if busy or Path(f"{PG_SOCKET}/.s.PGSQL.{PG_PORT}").exists():
        raise RuntimeError("PostgreSQL port 5432 is in use by a different cluster or socket.")
    for cluster in sorted(candidates, key=lambda c: c.formula != "postgresql@18"):
        if cluster.ctl("status", check=False).returncode == 3:
            return cluster
    raise RuntimeError("No stopped Homebrew cluster is available on the standard PostgreSQL socket.")


_REQUIRED_SETTINGS = {
    "listen_addresses": "*",
    "ssl": "on",
    "ssl_min_protocol_version": "TLSv1.2",
    "ssl_cert_file": "keystone-server.crt",
    "ssl_key_file": "keystone-server.key",
    "password_encryption": "scram-sha-256",
}


def _tls_settings(cluster: Cluster) -> str:
    cert = cluster.data / "keystone-server.crt"
    key = cluster.data / "keystone-server.key"
    if not (cert.is_file() and key.is_file()):
        with tempfile.TemporaryDirectory(dir=cluster.data) as directory:
            run(
                "/usr/bin/openssl", "req", "-new", "-x509", "-nodes", "-newkey", "rsa:2048",
                "-days", "3650", "-subj", "/CN=Keystone PostgreSQL",
                "-keyout", Path(directory) / "server.key", "-out", Path(directory) / "server.crt",
            )
            write_file(key, (Path(directory) / "server.key").read_bytes(), 0o600)
            write_file(cert, (Path(directory) / "server.crt").read_bytes(), 0o600)
    return (
        "listen_addresses = '*'\n"
        "ssl = on\n"
        "ssl_min_protocol_version = 'TLSv1.2'\n"
        "ssl_cert_file = 'keystone-server.crt'\n"
        "ssl_key_file = 'keystone-server.key'\n"
        "password_encryption = 'scram-sha-256'\n"
    )


def _check_effective_settings(rows: str) -> None:
    """Reject overrides (such as postgresql.auto.conf) that shadow keystone.conf."""
    effective: dict[str, tuple[str, str]] = {}
    for line in rows.splitlines():
        if not line:
            continue
        parts = line.split("\t", 2)
        if len(parts) == 3:
            effective[parts[0]] = (parts[1], parts[2])
    for name, expected in _REQUIRED_SETTINGS.items():
        if name not in effective:
            raise RuntimeError(f"PostgreSQL setting '{name}' was not loaded from keystone.conf.")
        actual, source = effective[name]
        ok = actual.lower() in {"on", "true"} if name == "ssl" else actual == expected
        if not ok:
            raise RuntimeError(
                f"PostgreSQL setting '{name}' is overridden to {actual!r} by {source}; "
                f"reset it (for example: ALTER SYSTEM RESET {name};) and rerun setup."
            )


def _provision(
    cluster: Cluster, directory: str, controller: str, user: str, peers: Sequence[str]
) -> None:
    def sql(statement: str) -> str:
        return cluster.sql(statement, directory=directory)

    location = sql("SHOW data_directory;")
    if not location or Path(location).resolve() != cluster.data.resolve():
        raise RuntimeError("Refusing to configure a different PostgreSQL data directory.")
    if sql("SHOW server_encoding;") != "UTF8":
        raise RuntimeError("Find Anything requires a UTF-8 PostgreSQL cluster.")

    # Reuse an adopted database without resetting its credentials. Reject incompatible
    # pre-existing roles before granting anything, including a Homebrew owner named keystone.
    if sql("""
        SELECT rolname FROM pg_roles
        WHERE rolname IN ('keystone', 'unifi-protect') AND (
          rolsuper OR rolreplication OR rolbypassrls OR rolcreatedb
          OR (rolname = 'unifi-protect' AND rolcreaterole)
          OR NOT rolcanlogin
        );
    """):
        raise RuntimeError("An existing Keystone PostgreSQL role has incompatible privileges.")

    postgres_files = [Path(sql(f"SHOW {name};")) for name in ("config_file", "hba_file", "ident_file")]
    if any(not path.is_file() or path.is_symlink() or path.parent.resolve() != cluster.data.resolve()
           for path in postgres_files):
        raise RuntimeError("Keystone requires cluster-local PostgreSQL configuration files.")

    conf, hba, ident = postgres_files
    # When the console also routes Keystone's VLAN, Protect connects from its address on
    # that VLAN, so allow controller.trusted_peers as well as controller.host.
    protect_rules = "\n".join(
        f"hostssl unifi-protect unifi-protect {source} scram-sha-256"
        for source in (f"{controller}/32", *peers)
    )
    updates = {
        conf: managed_block(
            conf.read_text(), "include_if_exists = 'keystone.conf'", first=False
        ),
        hba: managed_block(hba.read_text(), f"""local all "{user}" peer
local postgres keystone peer map=keystone
local all keystone reject
host all keystone all reject
{protect_rules}
local all unifi-protect reject
host all unifi-protect all reject"""),
        ident: managed_block(ident.read_text(), f"keystone {user} keystone"),
        cluster.data / "keystone.conf": _tls_settings(cluster),
    }

    sql(files("keystone").joinpath("data/init-protect-db.sql").read_text())

    previous = {path: path.read_bytes() if path.exists() else None for path in updates}
    try:
        for path, contents in updates.items():
            write_file(path, contents.encode(), 0o600)
        # A running server can still have SSL off or a different listen address
        # while we validate its next-start configuration.
        errors = sql("""
            SET lc_messages = 'C';
            SELECT error FROM pg_hba_file_rules WHERE error IS NOT NULL
              AND error <> 'hostssl record cannot match because SSL is disabled'
            UNION ALL SELECT error FROM pg_ident_file_mappings WHERE error IS NOT NULL
            UNION ALL SELECT error FROM pg_file_settings WHERE error IS NOT NULL
              AND NOT (name = 'listen_addresses' AND error = 'setting could not be applied');
        """)
        if errors:
            raise RuntimeError(f"PostgreSQL configuration validation failed: {errors}")
        required_sql = ", ".join(f"'{name}'" for name in _REQUIRED_SETTINGS)
        effective_rows = sql(f"""
            SELECT DISTINCT ON (name) name || chr(9) || COALESCE(setting, '') || chr(9) || COALESCE(sourcefile, '')
            FROM pg_file_settings
            WHERE name IN ({required_sql})
            ORDER BY name, seqno DESC;
        """)
        _check_effective_settings(effective_rows)
    except (OSError, RuntimeError, ValueError):
        for path, old in previous.items():
            if old is None:
                path.unlink(missing_ok=True)
            elif not path.is_symlink():
                write_file(path, old, 0o600)
        raise


def provision(cluster: Cluster, controller: str, user: str, peers: Sequence[str]) -> None:
    if cluster.data.stat().st_uid != os.geteuid():
        raise RuntimeError("Run setup as the non-root owner of the Homebrew PostgreSQL cluster.")
    if cluster.ctl("status", check=False).returncode == 0:
        _provision(cluster, PG_SOCKET, controller, user, peers)
        cluster.ctl("reload")
        print(f"Restart the running {cluster.formula} server to apply listen address changes "
              "(install-daemons does this).")
        print("If you started this cluster manually, stop it before running install-daemons.")
        return

    # Bootstrap a stopped cluster in isolation. Its first regular start loads TLS and HBA.
    with tempfile.TemporaryDirectory(prefix="keystone-pg-", dir="/tmp") as directory:
        cluster.ctl(
            "-l", Path(directory) / "postgres.log", "-w", "-t", "30",
            "-o", shlex.join(["-c", "listen_addresses=", "-k", directory, "-p", str(PG_PORT)]),
            "start",
        )
        try:
            _provision(cluster, directory, controller, user, peers)
        finally:
            cluster.ctl("-m", "fast", "-w", "-t", "30", "stop")

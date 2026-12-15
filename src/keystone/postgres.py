"""Shared psql client for the local PostgreSQL administration tasks."""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import shlex
import sys
from urllib.parse import unquote, urlsplit

from .homebrew import resolve_tool

# libpq keyword/value DSNs accept single quotes and backslash-escaped characters.
_CONNINFO = re.compile(r"\s*([a-z_]+)\s*=\s*('(?:\\.|[^'\\])*'|(?:\\.|[^\s'\\])*)")


def _connection_args(dsn: str) -> tuple[str, str | None]:
    parsed = urlsplit(dsn)
    if parsed.scheme in {"postgres", "postgresql"}:
        password = unquote(parsed.password) if parsed.password is not None else None
        netloc = parsed.netloc
        if parsed.password is not None:
            userinfo, host = netloc.rsplit("@", 1)
            netloc = f"{userinfo.split(':', 1)[0]}@{host}"
        options = []
        for option in parsed.query.split("&"):
            key, _, value = option.partition("=")
            if unquote(key) == "password":
                password = unquote(value)
            else:
                options.append(option)
        if password is None:
            return dsn, None
        # libpq requires the // even when the authority is empty (a Unix socket URL).
        sanitized = f"{parsed.scheme}://{netloc}{parsed.path}"
        query = "&".join(options)
        if query:
            sanitized += f"?{query}"
        if parsed.fragment:
            sanitized += f"#{parsed.fragment}"
        return sanitized, password

    if "=" not in dsn:
        return dsn, None
    parts = []
    password = None
    while dsn.strip():
        match = _CONNINFO.match(dsn)
        if match is None:
            raise ValueError("Invalid PostgreSQL connection string")
        key, value = match.groups()
        if key == "password":
            if value.startswith("'"):
                value = value[1:-1]
            password = re.sub(r"\\(.)", r"\1", value)
        else:
            parts.append(f"{key}={value}")
        dsn = dsn[match.end():]
    return " ".join(parts) or "postgres", password


def build_psql_command(
    admin_url: str, psql_path: str = "", *options: str,
) -> tuple[list[str], dict[str, str] | None]:
    """Build psql argv with any admin password kept in PGPASSWORD."""
    dsn = admin_url.strip()
    psql = psql_path or (resolve_tool("psql") if sys.platform == "darwin" else None) or "psql"
    flags = ["-X", "-w", "-v", "ON_ERROR_STOP=1", "-q", *options]
    if not dsn:
        cmd = [psql, "-d", "postgres", *flags]
        if sys.platform == "darwin":
            return [*cmd, "-h", "/tmp"], None
        return ["su", "-s", "/bin/sh", "postgres", "-c", shlex.join(["exec", *cmd])], None

    dsn, password = _connection_args(dsn)
    env = None if password is None else {**os.environ, "PGPASSWORD": password}
    return [psql, dsn, *flags], env


async def terminate_psql(proc: asyncio.subprocess.Process) -> None:
    """Terminate and reap a psql client left running by cancellation or timeout."""
    if proc.returncode is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        proc.terminate()
    try:
        await asyncio.wait_for(proc.wait(), timeout=2)
    except TimeoutError:
        pass
    finally:
        # Cancellation during the TERM grace must still KILL and reap the client.
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()


async def run_psql(
    cmd: list[str], env: dict[str, str] | None, sql: str,
) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(sql.encode("utf-8")), timeout=10)
    except (asyncio.CancelledError, Exception):
        await terminate_psql(proc)
        raise
    return (
        proc.returncode or 0,
        stdout.decode("utf-8", errors="replace").strip(),
        stderr.decode("utf-8", errors="replace").strip(),
    )

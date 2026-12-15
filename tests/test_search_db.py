"""Search database health from sampled PostgreSQL counters and RAM deliveries."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from aiohttp.test_utils import TestClient, TestServer

from keystone.app import KeystoneRuntime
from keystone.config import Config
from keystone.macos_postgres import PG_ADMIN_URL
from keystone.postgres import build_psql_command
from keystone.search_db import SearchDbMonitor
from keystone.web_ui import create_status_app


@dataclass
class FakeControl:
    connected_since: float | None = None
    postgres_password_sync_pending: bool = False


@dataclass
class Clock:
    now: float = 0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    config = Config(state_dir=tmp_path / "state")
    config.device.sync_postgres_password = True
    config.device.postgres_admin_url = "postgresql://admin:fake%2Fpassword@192.0.2.1/postgres"
    return config


@pytest.fixture
def monitor(cfg, monkeypatch):
    clock = Clock()
    control = FakeControl()
    run = AsyncMock(return_value=(0, "0|200||server1", ""))
    monkeypatch.setattr("keystone.search_db.run_psql", run)
    return SearchDbMonitor(cfg, clock=clock), clock, control, run


async def test_unreachable_after_grace_and_recovers(monitor, caplog):
    db, clock, control, run = monitor
    caplog.set_level(logging.INFO, logger="keystone.search_db")
    await db.poll(control)
    assert db.status()["state"] == "waiting"
    control.connected_since = 10
    clock.now = 189
    await db.poll(control)
    assert db.status()["state"] == "waiting"
    clock.now = 190
    await db.poll(control)
    await db.poll(control)
    assert db.status()["state"] == "unreachable"
    assert "2010939" in db.status()["message"]
    assert "controller.trusted_peers" in db.status()["message"]
    assert "restart Keystone" in db.status()["message"]
    assert caplog.text.count("hasn't connected") == 1

    clock.now = 220
    run.return_value = (0, "1|200||server1", "")
    await db.poll(control)
    run.return_value = (0, "0|200||server1", "")
    await db.poll(control)
    clock.now = 240
    assert db.status()["state"] == "connected"
    assert db.status()["lastSessionSecondsAgo"] == 20
    assert caplog.text.count("check recovered") == 1

    # A reconnect between polls needs new evidence even if the socket looks connected at both polls.
    control.connected_since = 230
    await db.poll(control)
    assert db.status()["state"] == "waiting"
    clock.now = 410
    control.postgres_password_sync_pending = True
    await db.poll(control)
    assert db.status()["state"] == "unreachable"
    assert db.status()["message"].startswith("PostgreSQL password sync is pending")

    cmd, env, sql = run.call_args.args
    assert "postgresql://admin@192.0.2.1/postgres" in cmd
    assert "password" not in " ".join(cmd)
    assert env["PGPASSWORD"] == "fake/password"
    # Sessions from other roles, such as keystone doctor's, are not Protect's.
    assert "usename = 'unifi-protect'" in sql
    assert "pg_stat_database" in sql


async def test_server_restart_rebaselines_writes(monitor):
    db, clock, control, run = monitor
    control.connected_since = 5
    clock.now = 30
    run.return_value = (0, "1|100||server1", "")
    await db.poll(control)
    assert db.status()["state"] == "connected"

    # A new server's counters establish a baseline even if they have caught up.
    clock.now = 60
    run.return_value = (0, "0|500||server2", "")
    await db.poll(control)
    assert db.status()["lastWriteSecondsAgo"] is None
    run.return_value = (0, "0|501||server2", "")
    await db.poll(control)
    assert db.status()["lastWriteSecondsAgo"] == 0


async def test_backend_counts_only_after_control_connects(monitor):
    db, clock, control, run = monitor
    run.return_value = (0, "1|200||server1", "")
    await db.poll(control)
    assert db.status()["state"] == "waiting"
    assert db.status()["lastSessionSecondsAgo"] is None
    control.connected_since = 5
    clock.now = 10
    await db.poll(control)
    assert db.status()["state"] == "connected"
    assert db.status()["lastSessionSecondsAgo"] == 0


async def test_unreachable_after_failed_startup_poll(monitor):
    db, clock, control, run = monitor
    run.return_value = (2, "", "connection refused")
    await db.poll(control)
    assert db.status()["state"] == "query_failed"

    control.connected_since = 5
    clock.now = 30
    run.return_value = (0, "0|200||server1", "")
    await db.poll(control)
    assert db.status()["state"] == "waiting"
    clock.now = 185
    await db.poll(control)
    assert db.status()["state"] == "unreachable"


async def test_polls_quickly_until_protect_connects(monitor, monkeypatch):
    db, clock, control, run = monitor
    delays = []

    async def sleep(delay):
        delays.append(delay)
        if len(delays) == 2:
            raise asyncio.CancelledError
        control.connected_since = 0
        run.return_value = (0, "1|200||server1", "")

    monkeypatch.setattr("keystone.search_db.asyncio.sleep", sleep)
    with pytest.raises(asyncio.CancelledError):
        await db._run(control)
    assert delays == [5, 30]


async def test_not_saving_requires_correlated_write_and_three_aged_deliveries(monitor, caplog):
    db, clock, control, run = monitor
    caplog.set_level(logging.INFO, logger="keystone.search_db")
    await db.poll(control)
    control.connected_since = 1
    run.return_value = (0, "1|201||server1", "")
    clock.now = 30
    await db.poll(control)  # Initial writes with no delivery (e.g. migrations).
    db.record_indexed_delivery(40)
    run.return_value = (0, "0|202||server1", "")
    clock.now = 170
    await db.poll(control)  # Write outside the 120-second window.
    for delivery in (180, 190, 200):
        db.record_indexed_delivery(delivery)
    clock.now = 510
    await db.poll(control)
    assert db.status()["state"] == "connected"

    db.record_indexed_delivery(520)
    run.return_value = (0, "0|203||server1", "")
    clock.now = 540
    await db.poll(control)
    assert db.status()["lastWriteSecondsAgo"] == 0
    for delivery in (550, 560):
        db.record_indexed_delivery(delivery)
    clock.now = 880
    await db.poll(control)
    assert db.status()["state"] == "connected"

    # A new write clears the backlog. The threshold is strictly more than five minutes.
    run.return_value = (0, "0|204||server1", "")
    await db.poll(control)
    for delivery in (900, 910, 920, 1190):
        db.record_indexed_delivery(delivery)
    clock.now = 1200
    await db.poll(control)
    assert db.status()["state"] == "connected"
    clock.now = 1201
    await db.poll(control)
    await db.poll(control)
    assert db.status()["state"] == "not_saving"
    assert caplog.text.count("stopped saving") == 1

    clock.now = 1230
    run.return_value = (0, "0|207||server1", "")
    await db.poll(control)
    await db.poll(control)
    assert db.status()["state"] == "connected"
    assert caplog.text.count("check recovered") == 1
    assert "tup_inserted + tup_updated" in run.call_args.args[2]


async def test_builtin_search_host_never_arms_without_writes(monitor):
    db, clock, control, run = monitor
    await db.poll(control)
    control.connected_since = 1
    run.return_value = (0, "1|200||server1", "")
    clock.now = 30
    await db.poll(control)
    for delivery in (40, 50, 60):
        db.record_indexed_delivery(delivery)
    clock.now = 400
    await db.poll(control)
    assert db.status()["state"] == "connected"
    assert db.status()["lastWriteSecondsAgo"] is None


async def test_query_failure_never_surfaces_psql_output(monitor, caplog):
    db, clock, control, run = monitor
    control.connected_since = 1
    clock.now = 30
    run.return_value = (2, "", "connection failed: fake/password")
    await db.poll(control)
    await db.poll(control)
    assert db.status()["state"] == "query_failed"
    assert "code 2" in db.status()["message"]
    assert "fake/password" not in db.status()["message"]
    assert "fake/password" not in caplog.text
    assert caplog.text.count("couldn't check") == 1

    run.side_effect = TimeoutError("fake/password")
    await db.poll(control)
    assert "TimeoutError" in db.status()["message"]


@pytest.mark.parametrize("disabled", ["sync", "device", "embeddings"])
async def test_disabled_monitor_does_not_run_psql(cfg, monkeypatch, disabled):
    if disabled == "sync":
        cfg.device.sync_postgres_password = False
    elif disabled == "device":
        cfg.device.enabled = False
    else:
        cfg.embeddings.enabled = False
    run = AsyncMock()
    monkeypatch.setattr("keystone.search_db.run_psql", run)
    db = SearchDbMonitor(cfg)
    await db.start(FakeControl())
    assert db.status()["monitored"] is False
    assert db.status()["state"] == "not_monitored"
    run.assert_not_awaited()


@pytest.mark.parametrize("dsn", [
    "postgresql:///postgres?host=/var/run/postgresql",
    "postgresql:///postgres?host=/run/postgresql",
    "postgresql:///postgres",
    PG_ADMIN_URL,
    "postgresql://postgres@127.0.0.1:5432/postgres",
])
def test_passwordless_admin_url_is_preserved(dsn):
    cmd, env = build_psql_command(dsn, "/usr/bin/psql", "-At")
    assert cmd == ["/usr/bin/psql", dsn, "-X", "-w", "-v", "ON_ERROR_STOP=1", "-q", "-At"]
    assert env is None


@pytest.mark.parametrize(("dsn", "sanitized"), [
    (
        "postgresql://admin:fake%2Fpassword@192.0.2.1/postgres",
        "postgresql://admin@192.0.2.1/postgres",
    ),
    (
        "postgresql:///postgres?host=/run/postgresql&password=fake%2Fpassword",
        "postgresql:///postgres?host=/run/postgresql",
    ),
    (
        "postgres:///postgres?password=fake%2Fpassword",
        "postgres:///postgres",
    ),
    (
        r"host=192.0.2.1 dbname=postgres user=admin password='fake\/password'",
        "host=192.0.2.1 dbname=postgres user=admin",
    ),
])
def test_admin_password_is_only_passed_in_environment(dsn, sanitized):
    cmd, env = build_psql_command(dsn, "/usr/bin/psql", "-At")
    assert cmd == ["/usr/bin/psql", sanitized, "-X", "-w", "-v", "ON_ERROR_STOP=1", "-q", "-At"]
    assert env["PGPASSWORD"] == "fake/password"


@pytest.mark.parametrize(("dsn", "password"), [
    (r"dbname=postgres password=fake\'", "fake'"),
    (r"dbname=postgres password='fake\''", "fake'"),
])
def test_conninfo_password_keeps_escaped_quotes(dsn, password):
    cmd, env = build_psql_command(dsn, "/usr/bin/psql")
    assert cmd[1] == "dbname=postgres"
    assert env["PGPASSWORD"] == password


async def test_status_and_metrics_include_search_database(cfg, monkeypatch):
    runtime = KeystoneRuntime(cfg)
    run = AsyncMock(return_value=(0, "1|207||server1", ""))
    monkeypatch.setattr("keystone.search_db.run_psql", run)
    await runtime.search_db.poll(FakeControl(connected_since=0))
    try:
        async with TestClient(TestServer(create_status_app(runtime.get_status, list))) as client:
            resp = await client.get("/api/status")
            assert resp.status == 200
            search_db = (await resp.json())["searchDb"]
            assert search_db == {
                "monitored": True,
                "state": "connected",
                "message": "Protect connected to Keystone's search database.",
                "lastSessionSecondsAgo": 0,
                "lastWriteSecondsAgo": None,
            }
            metrics = await (await client.get("/metrics")).text()
            assert "keystone_search_db_healthy 1\n" in metrics
            assert 'keystone_search_db_state{state="connected"} 1\n' in metrics
    finally:
        await runtime.stop()

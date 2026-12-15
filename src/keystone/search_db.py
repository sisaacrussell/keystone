"""Observe Protect's search database through cluster statistics from the admin database."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .config import Config
from .control import ControlService, join_cancelled_task
from .postgres import build_psql_command, run_psql

LOG = logging.getLogger(__name__)

_POLL_SECONDS = 30
# Protect's connection pool closes a connection after 10 idle seconds. Polling this often
# until one is seen catches every connection, including one opened only to migrate.
_CONFIRM_POLL_SECONDS = 5
_CONNECT_GRACE_SECONDS = 180
_WRITE_CONFIRM_SECONDS = 120
_STALLED_SECONDS = 300
_STALLED_DELIVERIES = 3

# Only Protect logs in as unifi-protect. Database-wide session counts would also include
# Keystone's own tools, such as keystone doctor.
_STATS_SQL = """\
SELECT (SELECT count(*) FROM pg_stat_activity
        WHERE datname = 'unifi-protect' AND usename = 'unifi-protect'),
       tup_inserted + tup_updated, COALESCE(stats_reset::text, ''), pg_postmaster_start_time()
FROM pg_stat_database
WHERE datname = 'unifi-protect';
"""
_FAILURE_STATES = frozenset({"unreachable", "not_saving", "query_failed"})
_NOT_SAVING = (
    "Protect stopped saving search results to Keystone's database. A firewall or UniFi intrusion "
    "prevention may be dropping new connections to TCP 5432. Fix it, then restart Keystone."
)


@dataclass(frozen=True)
class _Stats:
    backends: int
    writes: int
    epoch: tuple[str, str]


class SearchDbMonitor:
    def __init__(self, config: Config, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.monitored = (
            config.device.enabled and config.embeddings.enabled and config.device.sync_postgres_password
        )
        self._device = config.device
        self._clock = clock
        self._task: asyncio.Task[None] | None = None
        self._stats: _Stats | None = None
        self._control_since: float | None = None
        self._session_seen = False
        self._last_session: float | None = None
        self._last_write: float | None = None
        self._last_delivery: float | None = None
        self._outstanding: list[float] = []
        self._has_saved = False
        self._needs_recovery = False
        self._state = "waiting" if self.monitored else "not_monitored"
        self._message = "Waiting for Protect." if self.monitored else "Search database is not checked."

    def record_indexed_delivery(self, delivered_at: float) -> None:
        self._last_delivery = delivered_at
        # Only the oldest delivery and reaching the count threshold matter.
        if len(self._outstanding) < _STALLED_DELIVERIES:
            self._outstanding.append(delivered_at)

    def status(self) -> dict[str, Any]:
        now = self._clock()
        return {
            "monitored": self.monitored,
            "state": self._state,
            "message": self._message,
            "lastSessionSecondsAgo": self._age(now, self._last_session),
            "lastWriteSecondsAgo": self._age(now, self._last_write),
        }

    @staticmethod
    def _age(now: float, observed_at: float | None) -> int | None:
        return None if observed_at is None else int(now - observed_at)

    async def start(self, control: ControlService) -> None:
        if not self.monitored or self._task is not None:
            return
        self._task = asyncio.create_task(self._run(control), name="keystone-search-db")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await join_cancelled_task(self._task)
            self._task = None

    async def _run(self, control: ControlService) -> None:
        while True:
            await self.poll(control)
            await asyncio.sleep(_POLL_SECONDS if self._session_seen else _CONFIRM_POLL_SECONDS)

    def _set_state(self, state: str, message: str) -> None:
        if state in _FAILURE_STATES:
            if state != self._state:
                LOG.warning("%s", message)
            self._needs_recovery = True
        elif state == "connected" and self._needs_recovery:
            LOG.info("Protect search database check recovered: %s", message)
            self._needs_recovery = False
        self._state, self._message = state, message

    def _query_failed(self, detail: str) -> None:
        self._set_state("query_failed", f"Keystone couldn't check the search database ({detail}).")

    async def poll(self, control: ControlService) -> None:
        if not self.monitored:
            return
        try:
            cmd, env = build_psql_command(
                self._device.postgres_admin_url, self._device.psql_path, "-At",
            )
            code, output, _ = await run_psql(cmd, env, _STATS_SQL)
        except Exception as exc:
            # psql diagnostics and connection strings can contain secrets.
            self._query_failed(type(exc).__name__)
            return
        if code:
            self._query_failed(f"psql exited with code {code}")
            return
        if not output:
            self._query_failed("unifi-protect database missing")
            return
        now = self._clock()
        try:
            backends, writes, reset, started = output.split("|")
            stats = _Stats(int(backends), int(writes), (reset, started))
        except ValueError:
            self._query_failed("unexpected PostgreSQL statistics")
            return

        previous, self._stats = self._stats, stats
        control_since = control.connected_since
        if control_since != self._control_since:
            self._control_since = control_since
            self._session_seen = False

        new_write = False
        if previous is None or stats.epoch != previous.epoch or stats.writes < previous.writes:
            self._last_delivery = None
        else:
            new_write = stats.writes > previous.writes
        if control_since is not None and stats.backends:
            self._session_seen = True
            self._last_session = now
        if new_write:
            self._last_write = now
            if self._session_seen and self._last_delivery is not None:
                self._has_saved |= now - self._last_delivery <= _WRITE_CONFIRM_SECONDS
            self._outstanding.clear()
            self._last_delivery = None

        if control_since is None:
            self._set_state("waiting", "Waiting for the Protect control connection.")
        elif not self._session_seen:
            if now - control_since < _CONNECT_GRACE_SECONDS:
                self._set_state("waiting", "Waiting for Protect to connect to the search database.")
            else:
                self._set_state("unreachable", self._unreachable_message(control.postgres_password_sync_pending))
        elif (
            self._has_saved
            and len(self._outstanding) == _STALLED_DELIVERIES
            and now - self._outstanding[0] > _STALLED_SECONDS
        ):
            self._set_state("not_saving", _NOT_SAVING)
        else:
            self._set_state("connected", "Protect connected to Keystone's search database.")

    @staticmethod
    def _unreachable_message(password_pending: bool) -> str:
        password = "PostgreSQL password sync is pending after a failed sync. " if password_pending else ""
        return (
            f"{password}Protect hasn't connected to Keystone's search database on TCP 5432 since "
            "the AI Key connected, so Find Anything can't return results. Check firewall rules, "
            "UniFi intrusion prevention (signature 2010939), and whether Protect's source address "
            "is allowed in controller.trusted_peers or pg_hba.conf when the console routes "
            "Keystone's VLAN. Fix it, then restart Keystone, because Protect stops retrying "
            "a few minutes after the AI Key connects."
        )

#!/usr/bin/env bash
# Runs Keystone with either bundled PostgreSQL or a TCP forwarder for Find Anything.
# Starts as root to prepare /data, then runs each as its own user. If either exits,
# the container stops so its restart policy brings both back.
set -euo pipefail

: "${KEYSTONE_CONTROLLER_HOST:?Set KEYSTONE_CONTROLLER_HOST to your UniFi Protect controller IP address.}"
SOCKET_DIR=/run/postgresql

as_postgres() { setpriv --reuid=postgres --regid=postgres --init-groups -- "$@"; }
pg() { as_postgres psql -h "$SOCKET_DIR" -v ON_ERROR_STOP=1 -qtA "$@"; }

external_postgres=false
db_pid=
ks_pid=

stop_all() {
  if [ -n "$ks_pid" ]; then
    kill -TERM "$ks_pid" 2>/dev/null || true
    wait "$ks_pid" 2>/dev/null || true
  fi
  if [ -n "$db_pid" ]; then
    if $external_postgres; then
      kill -TERM "$db_pid" 2>/dev/null || true
    else
      as_postgres pg_ctl -D "$PGDATA" -m fast -w stop >/dev/null 2>&1 || true
    fi
    wait "$db_pid" 2>/dev/null || true
  fi
}
trap 'stop_all; exit 0' TERM INT

if [ -n "${KEYSTONE_POSTGRES_HOST:-}" ]; then
  external_postgres=true
  : "${KEYSTONE_POSTGRES_PASSWORD:?Set KEYSTONE_POSTGRES_PASSWORD for external PostgreSQL.}"
  postgres_password=$KEYSTONE_POSTGRES_PASSWORD
  unset KEYSTONE_POSTGRES_PASSWORD PGPASSWORD
fi

# libpq checks TLS files under HOME during the preflight as keystone.
install -d -m 0700 -o keystone -g keystone "$KEYSTONE_STATE_DIR"

# A CLI run via plain docker exec runs as root and can leave root-owned state behind.
# Give it back to keystone. Files of other owners, the database and the config keep
# their owners, even when they share a directory with the state. Never block startup.
state_prunes=()
for protected_path in "${PGDATA:-}" "$KEYSTONE_CONFIG"; do
  [[ -e "$protected_path" ]] || continue
  state_prunes+=(-samefile "$protected_path" -prune -o)
done
if repaired=$(find -P "$KEYSTONE_STATE_DIR" -mindepth 1 "${state_prunes[@]}" -uid 0 -print \
  -execdir chown -h keystone:keystone {} + | wc -l) && (( repaired )); then
  printf 'Gave %d root-owned files under %s back to the keystone user (left by a command run as root, such as docker exec)\n' \
    "$repaired" "$KEYSTONE_STATE_DIR"
fi

if $external_postgres; then
  export KEYSTONE_POSTGRES_USER="${KEYSTONE_POSTGRES_USER:-keystone}"
  export KEYSTONE_POSTGRES_PORT="${KEYSTONE_POSTGRES_PORT:-5432}"
  export HOME="$KEYSTONE_STATE_DIR"
  # External settings replace the bundled socket DSN, including any override.
  KEYSTONE_DEVICE_POSTGRES_ADMIN_URL=$(
    PGPASSWORD="$postgres_password" setpriv --reuid=keystone --regid=keystone --init-groups -- python3 -I - <<'PYTHON'
import os
import sys

from keystone.doctor import external_postgres_admin_url

try:
    print(external_postgres_admin_url(os.environ))
except ValueError as exc:
    sys.exit(f"ERROR: {exc}")
PYTHON
  )
  export KEYSTONE_DEVICE_POSTGRES_ADMIN_URL
fi

if [ ! -f "$KEYSTONE_CONFIG" ]; then
  # Template fields (KEYSTONE_* variables) override what this file says.
  install -m 0640 -o root -g keystone /app/config.example.yaml "$KEYSTONE_CONFIG"
  echo "Wrote $KEYSTONE_CONFIG for settings the container template doesn't cover."
fi

if ! $external_postgres; then
  trusted_peer_rules=$(python3 -I -m keystone.peer_networks --config "$KEYSTONE_CONFIG")
  install -d -m 0700 -o postgres -g postgres "$PGDATA"
  install -d -m 0755 -o postgres -g postgres "$SOCKET_DIR"

  if [ ! -s "$PGDATA/PG_VERSION" ]; then
    echo "Creating the Find Anything database in $PGDATA"
    as_postgres initdb -D "$PGDATA" --encoding=UTF8 --locale=C.UTF-8 \
      --auth-local=peer --auth-host=scram-sha-256 >/dev/null
    as_postgres openssl req -new -x509 -days 3650 -nodes -subj "/CN=keystone-postgres" \
      -out "$PGDATA/server.crt" -keyout "$PGDATA/server.key" 2>/dev/null
    chmod 600 "$PGDATA/server.key"
    cat >>"$PGDATA/postgresql.conf" <<EOF
# Keystone: Protect connects over TLS on 5432 for Find Anything.
listen_addresses = '*'
unix_socket_directories = '$SOCKET_DIR'
ssl = on
ssl_min_protocol_version = 'TLSv1.2'
EOF
  fi

  # Rewritten on every start to pick up changes to the controller and trusted peers.
  case "$KEYSTONE_CONTROLLER_HOST" in
    */*) cidr=$KEYSTONE_CONTROLLER_HOST ;;
    *:*) cidr=$KEYSTONE_CONTROLLER_HOST/128 ;;
    *) cidr=$KEYSTONE_CONTROLLER_HOST/32 ;;
  esac
  {
    cat <<EOF
local   all             postgres                                peer
local   all             keystone                                peer
hostssl unifi-protect   unifi-protect   $cidr   scram-sha-256
EOF
    [ -z "$trusted_peer_rules" ] || printf '%s\n' "$trusted_peer_rules"
  } >"$PGDATA/pg_hba.conf"
  chown postgres:postgres "$PGDATA/pg_hba.conf"

  as_postgres postgres -D "$PGDATA" &
  db_pid=$!
  until as_postgres pg_isready -q -h "$SOCKET_DIR"; do
    kill -0 "$db_pid" 2>/dev/null || { echo "PostgreSQL failed to start." >&2; exit 1; }
    sleep 1
  done
  if [ "$(pg -c "SELECT 1 FROM pg_database WHERE datname = 'unifi-protect'")" = 1 ]; then
    pg -v keystone_roles_only=1 -f /app/docker/init-protect-db.sql
  else
    pg -f /app/docker/init-protect-db.sql
  fi
fi

# Use the host's numeric device groups even if the container has no matching names.
gpu_gids=()
for device in /dev/dri/renderD* /dev/dri/card* /dev/kfd; do
  [ -c "$device" ] || continue
  if gid=$(stat -Lc '%g' "$device"); then
    gpu_gids+=("$gid")
  fi
done
keystone_groups=--init-groups
if (( ${#gpu_gids[@]} )); then
  existing_gids=$(id -G keystone)
  gids=$(printf '%s\n' "${gpu_gids[@]}" "$existing_gids" | tr ' ' '\n' | sort -un | paste -sd, -)
  keystone_groups="--groups=$gids"
fi

if $external_postgres; then
  setpriv --reuid=keystone --regid=keystone --init-groups -- python3 -I -m keystone.pg_forward &
  db_pid=$!
fi

# Resolve container-only vision defaults on every start. The YAML stays editable
# and adding a URL later takes effect without undoing a persisted setting.
(
  if $external_postgres; then
    export PGPASSWORD="$postgres_password"
  fi
  exec setpriv --reuid=keystone --regid=keystone "$keystone_groups" -- python3 -
) <<'PY' &
import os
from pathlib import Path

import yaml

provider = os.environ.get("KEYSTONE_VISION_PROVIDER", "").strip().lower()

if not os.environ.get("KEYSTONE_VISION_BASE_URL") and provider != "disabled":
    config = yaml.safe_load(Path(os.environ["KEYSTONE_CONFIG"]).read_text(encoding="utf-8")) or {}
    vision = config.get("vision") or {}
    file_url = vision.get("base_url")
    is_example_url = file_url == "http://192.0.2.20:11434"
    has_custom_url = bool(file_url) and not is_example_url
    effective_provider = provider or str(vision.get("provider") or "ollama").strip().lower()
    if effective_provider != "disabled" and not has_custom_url:
        cloud_url = {
            "openai": "https://api.openai.com",
            "anthropic": "https://api.anthropic.com",
        }.get(effective_provider)
        if cloud_url:
            os.environ["KEYSTONE_VISION_BASE_URL"] = cloud_url
        elif effective_provider == "openai-compatible" or (
            effective_provider == "ollama" and is_example_url
        ):
            os.environ["KEYSTONE_VISION_PROVIDER"] = "disabled"
            print("Vision is disabled. Set a vision server URL to enable event descriptions.", flush=True)

os.execvp("keystone", ["keystone", "run"])
PY
ks_pid=$!

status=0
wait -n "$db_pid" "$ks_pid" || status=$?
echo "A process exited (status $status); stopping the container." >&2
stop_all
exit "$status"

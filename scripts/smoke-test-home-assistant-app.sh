#!/usr/bin/env bash
# Exercise the packaged image with the same /data mount used by Supervisor.
set -euo pipefail

image=${1:?Pass the tag of a built Keystone Home Assistant app image.}
manifest="$(dirname "${BASH_SOURCE[0]}")/../home-assistant/keystone/config.yaml"

# Check that amd64 builds from the Intel image and that the packaged launcher and
# base image agree on the default features, without starting the model downloads
# that a normal first boot performs.
docker run --rm -i --network none --entrypoint python3 "$image" -c '
import os
import platform
import runpy
import sys
from importlib.metadata import version

import onnxruntime
import yaml
from keystone.config import load_config

# The app passes the GPU through, so its base needs 0.1.7 or later: older releases
# crash on startup probing older Intel GPUs (#105) and lack the AMD VA-API driver.
installed = version("keystone")
assert tuple(int(part) for part in installed.split(".")[:3]) >= (0, 1, 7), f"base image has Keystone {installed}"
if platform.machine() == "x86_64":
    assert "OpenVINOExecutionProvider" in onnxruntime.get_available_providers(), "amd64 app lacks the Intel image"

options = yaml.safe_load(sys.stdin)["options"] | {"controller_ip": "192.0.2.10"}
launcher = runpy.run_path("/app/ha-run.py")
os.environ.update(launcher["app_environment"](options))
config = load_config("/app/config.example.yaml")
for feature in ("stt", "lpr", "enhance", "faces", "aiport"):
    assert getattr(config, feature).enabled, f"{feature} disabled in app defaults"
' <"$manifest"

volume=$(docker volume create)
api_volume=$(docker volume create)
app=
supervisor=
# Recreate Supervisor's network: Ingress connects from 172.30.32.2 to a
# host-network app at the 172.30.32.1 gateway. --internal blocks model downloads.
network=keystone-ha-smoke-$$
docker network create --internal --subnet 172.30.32.0/23 --gateway 172.30.33.254 "$network" >/dev/null

cleanup() {
  local status=$?
  if [[ -n "$app" ]]; then
    if ((status != 0)); then docker logs "$app" >&2 || true; fi
    docker rm -f "$app" >/dev/null || true
  fi
  if [[ -n "$supervisor" ]]; then docker rm -f "$supervisor" >/dev/null || true; fi
  docker network rm "$network" >/dev/null || true
  docker volume rm "$volume" "$api_volume" >/dev/null
}
trap cleanup EXIT

# Stand in for Supervisor at 172.30.32.2. It answers the app's API socket with
# an Ingress port from its dynamic range, as it does for ingress_port: 0.
ingress_port=62123
api_mount="type=volume,source=$api_volume,target=/run/supervisor/api"
supervisor=$(docker run -d --network "$network" --ip 172.30.32.2 --mount "$api_mount" \
  -e "INGRESS_PORT=$ingress_port" --entrypoint python3 "$image" -c '
import json
import os
import socketserver
from http.server import BaseHTTPRequestHandler


class SelfInfo(BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"result": "ok", "data": {"ingress_port": int(os.environ["INGRESS_PORT"])}}).encode()
        self.send_response(200 if self.path == "/addons/self/info" else 404)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def address_string(self):
        return "app"


socketserver.UnixStreamServer("/run/supervisor/api/supervisor.sock", SelfInfo).serve_forever()
')
for ((attempt = 0; attempt < 50; attempt++)); do
  docker exec "$supervisor" test -S /run/supervisor/api/supervisor.sock && break
  sleep 0.2
done

data_mount="type=volume,source=$volume,target=/data"
edit_data() {
  docker run --rm -i --network none --mount "$data_mount" -e "SMOKE_OPTIONS=$1" \
    --entrypoint bash "$image" -se
}

start() {
  app=$(docker run -d --network "$network" --ip 172.30.32.1 --mount "$data_mount" \
    --mount "$api_mount" -e SUPERVISOR_SOCKET=/run/supervisor/api/supervisor.sock \
    --cap-drop AUDIT_WRITE --cap-drop MKNOD --cap-drop NET_RAW --cap-drop SETFCAP \
    -e KEYSTONE_EMBEDDINGS_BACKEND=ollama "$image")
  for ((attempt = 0; attempt < 45; attempt++)); do
    if status=$(docker exec "$supervisor" python3 -c '
import sys
from urllib.request import urlopen
print(urlopen(sys.argv[1], timeout=1).read().decode())
' "http://172.30.32.1:$ingress_port/api/status" 2>/dev/null); then
      jq -e '[.stt, .lpr, .enhance, .faces, .aiport] | all(.enabled == false)' \
        <<<"$status" >/dev/null
      return
    fi
    test "$(docker inspect -f '{{.State.Running}}' "$app")" = true || return 1
    sleep 1
  done
  echo 'Keystone did not start within 45 seconds.' >&2
  return 1
}

psql() {
  docker exec -u postgres "$app" psql -h /run/postgresql -d unifi-protect -v ON_ERROR_STOP=1 -qtA "$@"
}

stop() {
  docker stop -t 60 "$app" >/dev/null
  test "$(docker inspect -f '{{.State.ExitCode}}' "$app")" = 0
  docker rm "$app" >/dev/null
  app=
}

# Test the opt-outs during a real boot with no model downloads. Preseed the TLS
# pins because there is no Protect console in CI.
options='{
  "controller_ip": "192.0.2.10",
  "speech_to_text": false,
  "license_plate_recognition": false,
  "enhance_face": false,
  "face_recognition": false,
  "ai_port": false
}'
edit_data "$options" <<'BASH'
printf '%s\n' "$SMOKE_OPTIONS" >/data/options.json
install -d -m 0700 -o keystone -g keystone /data/state
printf '%064d\n' 0 | tee /data/state/controller-{control,search}.sha256 >/dev/null
BASH
start
jq -e '.controllerHost == "192.0.2.10" and .vision.provider == "disabled" and .embeddings.enabled' \
  <<<"$status" >/dev/null
identity=$(jq -er .mac <<<"$status")
certificate=$(docker exec "$app" sha256sum /data/state/device.crt)
test "$(psql -c "SELECT type, address, netmask, auth_method FROM pg_hba_file_rules WHERE type <> 'local'")" \
  = 'hostssl|192.0.2.10|255.255.255.255|scram-sha-256'
psql -c "CREATE TABLE smoke_vectors (embedding vector(3)); INSERT INTO smoke_vectors VALUES ('[1,2,3]');"
stop

# Emulate an options save and retained adoption state before replacing the container.
options=$(jq -c '. + {trusted_peers: "198.51.100.1", vision_base_url: "http://192.0.2.20:11434", vision_model: "test-model"}' <<<"$options")
edit_data "$options" <<'BASH'
printf '%s\n' "$SMOKE_OPTIONS" >/data/options.json
printf '\n# Retained local setting\n' >>/data/config.yaml
setpriv --reuid=keystone --regid=keystone --init-groups -- python3 - <<'PY'
import json
from pathlib import Path

path = Path("/data/state/device-state.json")
state = json.loads(path.read_text())
state["adopted"] = True
path.write_text(json.dumps(state))
PY
BASH
start
jq -e --arg mac "$identity" '
  .mac == $mac and .control.adopted and .vision.provider == "ollama"
  and .vision.baseUrl == "http://192.0.2.20:11434" and .vision.model == "test-model"
' <<<"$status" >/dev/null
test "$(docker exec "$app" sha256sum /data/state/device.crt)" = "$certificate"
docker exec "$app" grep -Fxq '# Retained local setting' /data/config.yaml
test "$(psql -c "SELECT type, address, netmask, auth_method FROM pg_hba_file_rules WHERE type <> 'local' ORDER BY line_number")" = "$(printf '%s\n%s' \
  'hostssl|192.0.2.10|255.255.255.255|scram-sha-256' \
  'hostssl|198.51.100.1|255.255.255.255|scram-sha-256')"
test "$(docker exec "$app" stat -c '%a %U:%G' /run/keystone-ha-env.json)" = '640 root:keystone'
test "$(docker exec "$app" sh -c 'command -v keystone')" = '/app/ha-bin/keystone'
doctor_out=$(docker exec "$app" keystone doctor || true)
grep -Fq 'OK    PostgreSQL can rotate the Protect login (rolled back)' <<<"$doctor_out"
grep -Fq 'Protect 192.0.2.10:7442' <<<"$doctor_out"
grep -Fq "Dashboard TCP on port $ingress_port" <<<"$doctor_out"
docker exec -u keystone "$app" keystone reset-adoption --dry-run | grep -Fq 'device-state.json'
test "$(psql -c 'SELECT embedding::text FROM smoke_vectors')" = '[1,2,3]'
stop

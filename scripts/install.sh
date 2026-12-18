#!/usr/bin/env bash
# Install or update Keystone on Debian 13+ or Ubuntu 24.04+, such as a Proxmox LXC
# container or a VM. Run it as root on that machine:
#
#   bash -c "$(curl -fsSL https://raw.githubusercontent.com/seeARMS/keystone/main/scripts/install.sh)"
#
# It installs Keystone in /opt/keystone, its settings in /etc/keystone/config.yaml,
# and a `keystone` systemd service. It sets up PostgreSQL with pgvector for Find
# Anything only when the AI Key is on. Run it again to update and keep your config,
# database and state.
#
# Optional environment variables (for non-interactive installs):
#   KEYSTONE_CONTROLLER_IP    UniFi Protect's IPv4 address (asked on first install)
#   KEYSTONE_VISION_PROVIDER  ollama | openai-compatible | openai | anthropic | openvino | disabled
#                             (openvino = built-in model on this machine; installs the Intel packages)
#   KEYSTONE_VISION_BASE_URL  Vision server URL (empty disables event descriptions for local providers)
#   KEYSTONE_VISION_MODEL     Vision model name (default: qwen3.5:9b / gpt-4o-mini / claude-haiku-4-5;
#                             openvino: qwen3-vl-2b | qwen3-vl-4b | qwen3-vl-8b, default qwen3-vl-4b)
#   KEYSTONE_VISION_API_KEY   API key (required for openai/anthropic; optional for openai-compatible)
#   KEYSTONE_OLLAMA_URL       Legacy fallback for KEYSTONE_VISION_BASE_URL when using Ollama
#   KEYSTONE_STT_ENABLED      true/false — Speech-to-Text event transcripts (interactive default: Y)
#   KEYSTONE_LPR_ENABLED      true/false — License plate recognition (interactive default: Y)
#   KEYSTONE_ENHANCE_ENABLED  true/false — Enhance Face with GFPGAN (interactive default: Y)
#   KEYSTONE_FACES_ENABLED    true/false — Face recognition, InsightFace non-commercial (default: N)
#   KEYSTONE_AIPORT_ENABLED   true/false — Virtual AI Port for ONVIF / legacy cameras (default: N)
#   KEYSTONE_WEB_BIND_HOST    Dashboard listen IP (default: 127.0.0.1; set 0.0.0.0 for LAN access)
#   KEYSTONE_ACCEL            cpu | intel | openvino (alias for intel) | cuda | auto (detect Intel GPU)
#                             Unset: preserve CUDA or OpenVINO on upgrades, offer Intel on interactive installs,
#                             or use CPU packages for new non-interactive installs.
#   KEYSTONE_REF              Git tag or branch to install (default: the newest release)
#   KEYSTONE_SRC              Install from this local checkout instead of GitHub
set -euo pipefail

say() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
die() { printf '\nError: %s\n' "$*" >&2; exit 1; }

ask() {  # ask PROMPT: prints the answer, read from the terminal
  [ -r /dev/tty ] || die "No terminal to ask on. Set the KEYSTONE_* variables described at the top of this script."
  local answer
  read -r -p "$1" answer </dev/tty
  printf '%s' "$answer"
}

ask_secret() {  # ask_secret PROMPT: reads a secret without echoing it
  [ -r /dev/tty ] || die "No terminal to ask on. Set the KEYSTONE_* variables described at the top of this script."
  local answer
  read -r -s -p "$1" answer </dev/tty
  printf '\n' >/dev/tty
  printf '%s' "$answer"
}

# write_if_changed DEST MODE OWNER: replace DEST with stdin; succeeds only if it changed.
write_if_changed() {
  local tmp
  tmp=$(mktemp)
  cat >"$tmp"
  if [ -f "$1" ] && cmp -s "$tmp" "$1"; then
    rm -f "$tmp"
    return 1
  fi
  install -m "$2" -o "${3%:*}" -g "${3#*:}" "$tmp" "$1"
  rm -f "$tmp"
}

ask_yn() {
  local prompt=$1 default=$2 hint answer
  if [ "$default" = true ]; then hint="Y/n"; else hint="y/N"; fi
  while true; do
    answer=$(ask "  $prompt [$hint]: ")
    case "$(printf '%s' "$answer" | tr '[:upper:]' '[:lower:]')" in
      "") printf '%s' "$default"; return 0 ;;
      y | yes) printf 'true'; return 0 ;;
      n | no) printf 'false'; return 0 ;;
      *) printf '  Please enter y or n.\n' >&2 ;;
    esac
  done
}

keystone_intel_render_node() {
  local dri=${1:-/dev/dri} drm=${2:-/sys/class/drm} node vendor
  [ "$(uname -sm)" = "Linux x86_64" ] || return 1
  for node in "$dri"/renderD*; do
    [ -e "$node" ] || continue
    if read -r vendor <"$drm/${node##*/}/device/vendor" && [ "$vendor" = 0x8086 ]; then
      printf '%s\n' "$node"
      return 0
    fi 2>/dev/null
  done
  return 1
}

keystone_resolve_accel() {
  local interactive=$1 has_openvino=$2 has_cuda=$3 requested=${KEYSTONE_ACCEL:-}
  accel_mode=cpu
  accel_render_node=""
  case "$requested" in
    "" | auto | cpu | cuda | intel | openvino) ;;
    *) die "Invalid KEYSTONE_ACCEL: '$requested' (expected cpu, intel, openvino, cuda, or auto)." ;;
  esac
  if [ "${vision_provider:-}" = openvino ]; then
    # The built-in caption model runs on OpenVINO GenAI (GPU when present, else CPU).
    case "$requested" in
      cpu | cuda)
        die "vision.provider openvino needs the OpenVINO packages, which KEYSTONE_ACCEL=$requested would remove; use KEYSTONE_ACCEL=intel (it also runs on CPU)."
        ;;
    esac
    requested=intel
  fi
  case "$requested" in
    cpu) return 0 ;;
    "" | auto)
      if [ "$has_openvino" = true ]; then
        requested=intel
      elif [ "$has_cuda" = true ]; then
        requested=cuda
      elif [ -z "$requested" ] && [ "$interactive" = 0 ]; then
        return 0
      fi
      ;;
  esac
  if [ "$requested" = cuda ]; then
    case "$(uname -sm)" in
      "Linux x86_64" | "Linux aarch64") accel_mode=cuda ;;
      *) die "CUDA installation requires Linux x86-64 or ARM64." ;;
    esac
    return 0
  fi

  accel_render_node=$(keystone_intel_render_node) || true
  case "$requested" in
    intel | openvino)
      if [ "$has_openvino" = true ] || [ -n "$accel_render_node" ] || [ "$(uname -sm)" = "Linux x86_64" ]; then
        accel_mode=intel
      else
        [ "${vision_provider:-}" != openvino ] ||
          die "The built-in OpenVINO caption model requires Linux x86_64; choose another vision provider."
        printf 'Intel GPU setup requires Linux x86_64. Using CPU packages.\n' >&2
      fi
      ;;
    auto)
      if [ -n "$accel_render_node" ]; then accel_mode=intel; fi
      ;;
    "")
      if [ -n "$accel_render_node" ] &&
        [ "$(ask_yn "Enable Intel GPU acceleration (OpenVINO + VA-API)" true)" = true ]; then
        accel_mode=intel
      fi
      ;;
  esac
}

# Shared by install.sh and proxmox-lxc.sh (sourced with KEYSTONE_INSTALL_LIB_ONLY=1).
# Populates controller, vision_provider, vision_url, vision_model, vision_api_key,
# stt_enabled, lpr_enabled, enhance_enabled, faces_enabled, aiport_enabled, web_bind_host,
# accel_mode, and accel_render_node.
keystone_collect_setup() {
  local py=${1:-python3}
  local env_controller=0 env_vision=0 interactive=1 choice

  controller=""
  vision_provider=""
  vision_url=""
  vision_model=""
  vision_api_key=""
  stt_enabled=""
  lpr_enabled=""
  enhance_enabled=""
  faces_enabled=""
  aiport_enabled=""
  web_bind_host="127.0.0.1"

  _parse_bool() {
    case "$(printf '%s' "$2" | tr '[:upper:]' '[:lower:]')" in
      1 | true | yes | on | y) printf 'true' ;;
      0 | false | no | off | n) printf 'false' ;;
      *) die "Invalid boolean for $1: '$2' (expected true or false)." ;;
    esac
  }

  if [ -n "${KEYSTONE_CONTROLLER_IP:-}" ]; then
    env_controller=1
    controller=$KEYSTONE_CONTROLLER_IP
  else
    controller=$(ask "UniFi Protect controller IPv4 address: ")
  fi
  "$py" -c 'import ipaddress, sys; ipaddress.IPv4Address(sys.argv[1])' "$controller" 2>/dev/null ||
    die "Enter a single IPv4 address for the Protect controller (got '$controller')."

  if [ "${KEYSTONE_VISION_PROVIDER+x}" = x ] || [ "${KEYSTONE_VISION_BASE_URL+x}" = x ] || [ "${KEYSTONE_OLLAMA_URL+x}" = x ]; then
    env_vision=1
    vision_provider=$(printf '%s' "${KEYSTONE_VISION_PROVIDER:-}" | tr '[:upper:]' '[:lower:]')
    vision_model=${KEYSTONE_VISION_MODEL:-}
    vision_api_key=${KEYSTONE_VISION_API_KEY:-}
    case "$vision_provider" in
      "" | ollama | openai-compatible | openai | anthropic | openvino | disabled) ;;
      *) die "Invalid KEYSTONE_VISION_PROVIDER: '$vision_provider'." ;;
    esac
    # Only fall back to legacy KEYSTONE_OLLAMA_URL when using Ollama (or default provider),
    # never for cloud or OpenAI-compatible providers.
    if [ -z "$vision_provider" ] || [ "$vision_provider" = ollama ]; then
      vision_url=${KEYSTONE_VISION_BASE_URL-${KEYSTONE_OLLAMA_URL-}}
    else
      vision_url=${KEYSTONE_VISION_BASE_URL-}
    fi
    if [ "$vision_provider" = disabled ]; then
      vision_url=""
      vision_model=""
      vision_api_key=""
    elif [ "$vision_provider" = openai ] || [ "$vision_provider" = anthropic ]; then
      [ -n "$vision_api_key" ] ||
        die "KEYSTONE_VISION_API_KEY is required when KEYSTONE_VISION_PROVIDER is '$vision_provider'."
      if [ -z "$vision_url" ]; then
        if [ "$vision_provider" = openai ]; then
          vision_url="https://api.openai.com/v1"
        else
          vision_url="https://api.anthropic.com/v1"
        fi
      fi
      if [ -z "$vision_model" ]; then
        if [ "$vision_provider" = openai ]; then
          vision_model="gpt-4o-mini"
        else
          vision_model="claude-haiku-4-5"
        fi
      fi
    elif [ "$vision_provider" = openvino ]; then
      vision_url=""
      vision_api_key=""
      vision_model=${vision_model:-qwen3-vl-4b}
    elif [ -z "$vision_url" ]; then
      vision_provider="disabled"
    else
      vision_provider=${vision_provider:-ollama}
    fi
  else
    printf '\nEvent descriptions (AI Summary in Protect) need a vision model:\n' >&2
    printf '  1) Ollama (local/LAN server)\n' >&2
    printf '  2) OpenAI-compatible (LM Studio, oMLX, llama.cpp, vLLM)\n' >&2
    printf '  3) OpenAI API (cloud)\n' >&2
    printf '  4) Anthropic API (cloud)\n' >&2
    printf '  5) Skip for now (Find Anything search still works without descriptions)\n' >&2
    printf '  Or type openvino for the built-in model on this machine (Intel GPU or CPU, no server).\n' >&2
    choice=$(ask "Vision provider [1-5, default 1]: ")
    case "$choice" in
      http://* | https://*)
        vision_provider="ollama"
        vision_url=$choice
        vision_model=$(ask "  Vision model [qwen3.5:9b]: ")
        vision_model=${vision_model:-qwen3.5:9b}
        ;;
      "" | 1 | ollama | OLLAMA)
        vision_url=$(ask "  Ollama URL (e.g. http://192.0.2.20:11434; Enter to skip descriptions): ")
        if [ -n "$vision_url" ]; then
          vision_provider="ollama"
          vision_model=$(ask "  Vision model [qwen3.5:9b]: ")
          vision_model=${vision_model:-qwen3.5:9b}
        else
          vision_provider="disabled"
        fi
        ;;
      2 | openai-compatible | OPENAI-COMPATIBLE)
        vision_url=$(ask "  Server base URL (e.g. http://192.0.2.20:1234/v1; Enter to skip descriptions): ")
        if [ -n "$vision_url" ]; then
          vision_provider="openai-compatible"
          vision_model=$(ask "  Model ID served by your server: ")
          [ -n "$vision_model" ] || die "Enter the model ID served by your OpenAI-compatible server."
          vision_api_key=$(ask_secret "  API key (Enter if not required): ")
        else
          vision_provider="disabled"
        fi
        ;;
      3 | openai | OPENAI)
        vision_api_key=$(ask_secret "  OpenAI API key (Enter to skip descriptions): ")
        if [ -n "$vision_api_key" ]; then
          vision_provider="openai"
          vision_url="https://api.openai.com/v1"
          vision_model=$(ask "  OpenAI model [gpt-4o-mini]: ")
          vision_model=${vision_model:-gpt-4o-mini}
        else
          vision_provider="disabled"
        fi
        ;;
      4 | anthropic | ANTHROPIC)
        vision_api_key=$(ask_secret "  Anthropic API key (Enter to skip descriptions): ")
        if [ -n "$vision_api_key" ]; then
          vision_provider="anthropic"
          vision_url="https://api.anthropic.com/v1"
          vision_model=$(ask "  Anthropic model [claude-haiku-4-5]: ")
          vision_model=${vision_model:-claude-haiku-4-5}
        else
          vision_provider="disabled"
        fi
        ;;
      openvino | OPENVINO)
        vision_provider="openvino"
        vision_model=$(ask "  Model size [2b / 4b / 8b, default 4b]: " | tr '[:upper:]' '[:lower:]')
        case "${vision_model:-4b}" in
          2b | 4b | 8b) vision_model="qwen3-vl-${vision_model:-4b}" ;;
          *) die "Enter 2b, 4b or 8b for the built-in model size." ;;
        esac
        ;;
      5 | skip | SKIP | disabled | DISABLED | none | NONE)
        vision_provider="disabled"
        ;;
      *)
        die "Enter 1-5 to choose a vision provider (or 5 to skip descriptions)."
        ;;
    esac
  fi

  case "$vision_url" in "" | http://* | https://*) ;; *) die "The vision server URL must start with http:// or https://." ;; esac

  if [ "$env_controller" = 1 ] && [ "$env_vision" = 1 ]; then
    interactive=0
  fi

  if [ "$interactive" = 1 ] && {
    [ -z "${KEYSTONE_STT_ENABLED:-}" ] || [ -z "${KEYSTONE_LPR_ENABLED:-}" ] ||
    [ -z "${KEYSTONE_ENHANCE_ENABLED:-}" ] || [ -z "${KEYSTONE_FACES_ENABLED:-}" ] ||
    [ -z "${KEYSTONE_AIPORT_ENABLED:-}" ]
  }; then
    printf '\nOptional features (run locally on CPU; change anytime in config.yaml):\n' >&2
  fi

  _resolve_feature() {
    local env_name=$1 default_yn=$2 label=$3
    local raw=${!env_name-}
    if [ -n "$raw" ]; then
      _parse_bool "$env_name" "$raw"
    elif [ "$interactive" = 1 ]; then
      ask_yn "$label" "$default_yn"
    else
      printf 'false'
    fi
  }

  stt_enabled=$(_resolve_feature KEYSTONE_STT_ENABLED true "Speech-to-Text event transcripts (local Whisper, ~0.3 GB RAM; transcribes camera mic audio)")
  lpr_enabled=$(_resolve_feature KEYSTONE_LPR_ENABLED true "License plate recognition (local OCR, ~0.15 GB RAM; adds plates to Known Vehicles)")
  enhance_enabled=$(_resolve_feature KEYSTONE_ENHANCE_ENABLED true "Enhance Face (GFPGAN; loads only when you click Enhance in Protect)")
  faces_enabled=$(_resolve_feature KEYSTONE_FACES_ENABLED false "Face recognition (InsightFace weights — non-commercial research license; ~0.4 GB RAM; check local biometric laws)")
  aiport_enabled=$(_resolve_feature KEYSTONE_AIPORT_ENABLED false "Virtual AI Port for third-party ONVIF / Scrypted / legacy UniFi cameras (binds port 443)")

  if [ -n "${KEYSTONE_WEB_BIND_HOST:-}" ] && [ -n "${KEYSTONE_WEB_BIND_HOST//[[:space:]]/}" ]; then
    web_bind_host=$("$py" -c 'import ipaddress, sys; print(ipaddress.ip_address(sys.argv[1].strip()))' "$KEYSTONE_WEB_BIND_HOST" 2>/dev/null) ||
      die "Invalid KEYSTONE_WEB_BIND_HOST: '$KEYSTONE_WEB_BIND_HOST' (expected an IP address such as 127.0.0.1 or 0.0.0.0)."
  elif [ "$interactive" = 1 ]; then
    if [ "$(ask_yn "Expose status dashboard on LAN (0.0.0.0:8088; no login, shows recent events)" false)" = true ]; then
      web_bind_host="0.0.0.0"
    fi
  fi
  keystone_resolve_accel "$interactive" "${2:-false}" "${3:-false}"
}

write_config() {
  local contents

  # Pass values via environment rather than argv so API keys stay out of process listings.
  contents=$(
    _KS_CONTROLLER="$controller" \
    _KS_VISION_PROVIDER="$vision_provider" \
    _KS_VISION_URL="$vision_url" \
    _KS_VISION_MODEL="$vision_model" \
    _KS_VISION_API_KEY="$vision_api_key" \
    _KS_STT="$stt_enabled" \
    _KS_LPR="$lpr_enabled" \
    _KS_ENHANCE="$enhance_enabled" \
    _KS_FACES="$faces_enabled" \
    _KS_AIPORT="$aiport_enabled" \
    _KS_WEB_BIND_HOST="$web_bind_host" \
    _KS_ACCEL="$accel_mode" \
    _KS_RENDER_NODE="${KEYSTONE_ACCEL_FFMPEG_DEVICE:-$accel_render_node}" \
    "$VENV/bin/python" - "$SRC_DIR/config.example.yaml" <<'PY'
import os
import re
import sys
from pathlib import Path

import yaml

template = sys.argv[1]
contents = Path(template).read_text(encoding="utf-8")

def set_field(
    text: str, section: str, field: str, value: str, *, insert_if_missing: bool = False
) -> str:
    updated, count = re.subn(
        rf"(?m)^({section}:\n(?:  .*\n)*?  {field}:) .+$",
        lambda m: f"{m[1]} {value}",
        text,
    )
    if count == 1:
        return updated
    if insert_if_missing:
        updated, count = re.subn(
            rf"(?m)^({section}:\n(?:  .*\n)*?)  # {field}:.*$",
            lambda m: f"{m[1]}  {field}: {value}",
            text,
        )
        if count == 1:
            return updated
        updated, count = re.subn(
            rf"(?m)^({section}:\n)",
            lambda m: f"{m[1]}  {field}: {value}\n",
            text,
        )
        if count == 1:
            return updated
    sys.exit(f"Could not set {section}.{field} from {template}.")

def quote(val: str) -> str:
    return yaml.safe_dump(val, default_style='"', width=float("inf")).strip()

contents = set_field(contents, "controller", "host", quote(os.environ["_KS_CONTROLLER"]))
contents = set_field(contents, "vision", "provider", os.environ["_KS_VISION_PROVIDER"])
if os.environ["_KS_VISION_URL"]:
    contents = set_field(contents, "vision", "base_url", quote(os.environ["_KS_VISION_URL"]))
if os.environ["_KS_VISION_MODEL"]:
    contents = set_field(contents, "vision", "model", quote(os.environ["_KS_VISION_MODEL"]))
if os.environ["_KS_VISION_API_KEY"]:
    contents = set_field(
        contents, "vision", "api_key", quote(os.environ["_KS_VISION_API_KEY"]), insert_if_missing=True
    )
for section, env_key in (
    ("stt", "_KS_STT"),
    ("lpr", "_KS_LPR"),
    ("enhance", "_KS_ENHANCE"),
    ("faces", "_KS_FACES"),
    ("aiport", "_KS_AIPORT"),
):
    contents = set_field(
        contents, section, "enabled", "true" if os.environ[env_key] == "true" else "false"
    )
bind_host = os.environ["_KS_WEB_BIND_HOST"]
bind_yaml = quote(bind_host) if ":" in bind_host else bind_host
if re.search(r"(?m)^web:\n", contents):
    contents = set_field(contents, "web", "bind_host", bind_yaml, insert_if_missing=True)
elif bind_host != "127.0.0.1":
    separator = "" if contents.endswith("\n") else "\n"
    contents = f"{contents}{separator}\nweb:\n  bind_host: {bind_yaml}\n"
if os.environ["_KS_ACCEL"] == "cuda":
    contents = set_field(contents, "acceleration", "provider", "cuda")
elif os.environ["_KS_ACCEL"] == "intel":
    contents = set_field(contents, "acceleration", "ffmpeg_hwaccel", "auto")
    if node := os.environ["_KS_RENDER_NODE"]:
        contents = set_field(contents, "acceleration", "ffmpeg_device", quote(node))

print(contents, end="")
PY
  )
  mkdir -p "$(dirname "$CONFIG")"
  printf '%s\n' "$contents" | write_if_changed "$CONFIG" 0640 root:keystone
}

keystone_app_requirements_without_onnxruntime() {
  # Keystone's standard dependency is the CPU wheel. Read the remaining requirements
  # from the selected ref so pip never overlays CPU files onto the installed GPU wheel.
  "$VENV/bin/python" - "$SRC_DIR/pyproject.toml" <<'PY'
import re
import sys
import tomllib

with open(sys.argv[1], "rb") as file:
    project = tomllib.load(file)["project"]
for requirement in project["dependencies"] + project.get("optional-dependencies", {}).get("mqtt", []):
    if not re.match(r"onnxruntime(?=$|[\s\[<>=!~;@])", requirement, re.IGNORECASE):
        print(requirement)
PY
}

pip_uninstall_installed() {
  local pip=$1 package
  shift
  local installed=()
  for package in "$@"; do
    if "$pip" show "$package" >/dev/null 2>&1; then
      installed+=("$package")
    fi
  done
  if [ "${#installed[@]}" -gt 0 ]; then
    "$pip" uninstall -y --quiet "${installed[@]}"
  fi
}

install_keystone_intel() (
  local pip="$VENV/bin/pip" requirements requirement tmp_root="${TMPDIR:-/tmp}" wheel_dir
  local app_args=() openvino_args=() app_wheels conflicts=(keystone)
  requirements=$(keystone_app_requirements_without_onnxruntime)
  while IFS= read -r requirement; do app_args+=("$requirement"); done <<<"$requirements"
  requirements=$("$VENV/bin/python" - "$SRC_DIR/pyproject.toml" <<'PY'
import sys
import tomllib

with open(sys.argv[1], "rb") as file:
    print(*tomllib.load(file)["project"]["optional-dependencies"]["openvino"], sep="\n")
PY
  )
  while IFS= read -r requirement; do openvino_args+=("$requirement"); done <<<"$requirements"

  wheel_dir=$(mktemp -d "${tmp_root%/}/keystone.XXXXXXXXXX")
  trap 'rm -rf "$wheel_dir"' EXIT
  # Resolve OpenVINO and the app dependencies together before touching the venv.
  "$pip" wheel --quiet --disable-pip-version-check --wheel-dir "$wheel_dir" "${openvino_args[@]}" "${app_args[@]}" ||
    die "Could not download OpenVINO packages for $("$VENV/bin/python" --version 2>&1); keeping the installed runtime. Re-run with KEYSTONE_ACCEL=cpu to install without OpenVINO."
  "$pip" wheel --quiet --disable-pip-version-check --wheel-dir "$wheel_dir" --no-deps "$SRC_DIR" ||
    die "Could not prepare Keystone; keeping the installed runtime."
  app_wheels=("$wheel_dir"/keystone-*.whl)
  [ -f "${app_wheels[0]}" ] || die "Could not find the staged Keystone wheel; keeping the installed runtime."

  if "$pip" show onnxruntime onnxruntime-gpu >/dev/null 2>&1; then
    # Removing either conflicting wheel can delete files shared with OpenVINO.
    conflicts+=(onnxruntime onnxruntime-gpu onnxruntime-openvino)
  fi
  # Put Keystone back last so pip doesn't check its CPU requirement while installing GPU dependencies.
  pip_uninstall_installed "$pip" "${conflicts[@]}"
  "$pip" install --quiet --disable-pip-version-check --no-index --find-links "$wheel_dir" "${app_args[@]}" "${openvino_args[@]}"
  "$pip" install --quiet --disable-pip-version-check --no-index --no-deps "${app_wheels[0]}"
)

install_keystone_cuda() (
  local pip="$VENV/bin/pip" cuda_requirements="$SRC_DIR/docker/cuda-requirements.txt"
  local requirements requirement gpu_version tmp_root="${TMPDIR:-/tmp}" wheel_dir app_dir cuda_dir
  local app_args=() cuda_args=() app_wheels conflicts=(onnxruntime onnxruntime-gpu)
  local uninstall=(keystone)
  requirements=$(keystone_app_requirements_without_onnxruntime)
  while IFS= read -r requirement; do app_args+=("$requirement"); done <<<"$requirements"

  if [ "${KEYSTONE_ACCEL:-}" = cuda ]; then
    [ -f "$cuda_requirements" ] || die "The selected Keystone ref has no docker/cuda-requirements.txt. Select a ref with CUDA support."
    cuda_args=(-r "$cuda_requirements")
    conflicts+=(onnxruntime-openvino openvino openvino-telemetry openvino-genai openvino-tokenizers)
  elif "$pip" show onnxruntime >/dev/null 2>&1; then
    # Repair a CPU overlay without changing the CUDA version or driver requirements.
    gpu_version=$("$VENV/bin/python" -I -c 'from importlib.metadata import version; print(version("onnxruntime-gpu"))')
    cuda_args=(--no-deps "onnxruntime-gpu==$gpu_version")
  fi
  wheel_dir=$(mktemp -d "${tmp_root%/}/keystone.XXXXXXXXXX")
  trap 'rm -rf "$wheel_dir"' EXIT
  app_dir="$wheel_dir/app"
  cuda_dir="$wheel_dir/cuda"
  if [ "${#cuda_args[@]}" -gt 0 ]; then
    "$pip" download --quiet --disable-pip-version-check --only-binary=:all: --dest "$cuda_dir" "${cuda_args[@]}" ||
      die "Could not download CUDA packages for $("$VENV/bin/python" --version 2>&1); keeping the installed runtime."
    # The wheels own the same module. Clear conflicting records before reinstalling.
    uninstall+=("${conflicts[@]}")
  fi
  "$pip" wheel --quiet --disable-pip-version-check --wheel-dir "$app_dir" "${app_args[@]}" ||
    die "Could not prepare Keystone dependencies; keeping the installed runtime."
  "$pip" wheel --quiet --disable-pip-version-check --wheel-dir "$app_dir" --no-deps "$SRC_DIR" ||
    die "Could not prepare Keystone; keeping the installed runtime."
  app_wheels=("$app_dir"/keystone-*.whl)
  [ -f "${app_wheels[0]}" ] || die "Could not find the staged Keystone wheel; keeping the installed runtime."

  pip_uninstall_installed "$pip" "${uninstall[@]}"
  "$pip" install --quiet --disable-pip-version-check --no-index --find-links "$app_dir" "${app_args[@]}"
  if [ "${#cuda_args[@]}" -gt 0 ]; then
    "$pip" install --quiet --disable-pip-version-check --no-index --find-links "$cuda_dir" "${cuda_args[@]}"
  fi
  "$pip" install --quiet --disable-pip-version-check --no-index --no-deps "${app_wheels[0]}"
)

install_keystone_packages() (
  local pip="$VENV/bin/pip" wheel_dir=""
  local app_args=(--upgrade "${SRC_DIR}[mqtt]") app_wheels
  if [ "$accel_mode" = cuda ]; then
    install_keystone_cuda
    return
  fi
  if [ "$accel_mode" = intel ]; then
    install_keystone_intel
    return
  fi
  trap '[ -z "$wheel_dir" ] || rm -rf "$wheel_dir"' EXIT
  if [ "$has_cuda" = true ]; then
    wheel_dir=$(mktemp -d)
    "$pip" wheel --quiet --disable-pip-version-check --wheel-dir "$wheel_dir" "${SRC_DIR}[mqtt]" ||
      die "Could not prepare Keystone and its CPU runtime; keeping the installed runtime."
    app_wheels=("$wheel_dir"/keystone-*.whl)
    [ -f "${app_wheels[0]}" ] || die "Could not find the staged Keystone wheel; keeping the installed runtime."
    app_args=(--upgrade --no-index --find-links "$wheel_dir" "${app_wheels[0]}[mqtt]")
  fi
  if [ "$has_openvino" = true ]; then
    # Either onnxruntime wheel's uninstall can remove files owned by the other;
    # also remove standalone OpenVINO packages so stale probes/telemetry don't linger.
    "$pip" uninstall -y onnxruntime onnxruntime-openvino openvino openvino-telemetry openvino-genai openvino-tokenizers
  elif "$pip" show openvino openvino-telemetry openvino-genai openvino-tokenizers >/dev/null 2>&1; then
    # Remove lingering standalone OpenVINO packages without touching a working CPU onnxruntime.
    "$pip" uninstall -y openvino openvino-telemetry openvino-genai openvino-tokenizers
  fi
  if [ "$has_cuda" = true ]; then
    # Reinstall both the app and CPU wheel from the staged wheels, even if the
    # installed version already matches or the CPU wheel's metadata is present.
    "$pip" uninstall -y keystone onnxruntime onnxruntime-gpu
  fi
  "$pip" install --quiet --disable-pip-version-check "${app_args[@]}"
)

apt_has_candidate() {
  local candidate
  candidate=$(LC_ALL=C apt-cache policy "$1" 2>/dev/null | awk '$1 == "Candidate:" {print $2}')
  [ -n "$candidate" ] && [ "$candidate" != "(none)" ]
}

dpkg_is_installed() {
  local status
  status=$(dpkg-query -W -f='${Status}\n' "$1" 2>/dev/null || true)
  [ "$status" = "install ok installed" ]
}

install_intel_drivers() {
  [ "$(uname -sm)" = "Linux x86_64" ] || return 0
  # Debian 13 (Trixie) ships VA-API and the ICD loaders but omits intel-opencl-icd
  # and libze-intel-gpu1. Fall back to Intel's verified release .debs (same set as
  # the -intel Docker image) whenever APT has no OpenCL driver and none is installed.
  local driver_script="$SRC_DIR/docker/install-intel.sh"
  if ! apt_has_candidate intel-opencl-icd && ! dpkg_is_installed intel-opencl-icd; then
    if [ -f "$driver_script" ] && grep -q -- '--drivers-only' "$driver_script"; then
      sh "$driver_script" --drivers-only ||
        die "Could not install Intel GPU compute drivers. Check connectivity to github.com and your APT repositories, or re-run with KEYSTONE_ACCEL=cpu if not using OpenVINO."
      return 0
    fi
    printf 'Intel GPU compute packages are unavailable in APT and %s does not support --drivers-only. Re-run with a newer Keystone release (or KEYSTONE_REF=main) for Intel GPU inference.\n' "$driver_script" >&2
  fi
  local package
  local packages=()
  for package in intel-media-va-driver intel-opencl-icd libze-intel-gpu1 ocl-icd-libopencl1 libva-drm2 libze1; do
    if apt_has_candidate "$package"; then
      packages+=("$package")
    elif ! dpkg_is_installed "$package"; then
      printf 'Intel GPU package %s is unavailable in the configured APT repositories.\n' "$package" >&2
    fi
  done
  if [ "${#packages[@]}" -gt 0 ]; then
    apt-get install -y -qq --no-install-recommends "${packages[@]}" >/dev/null
  fi
}

disable_openvino_telemetry() {
  local state_dir=${STATE_DIR:-/var/lib/keystone}
  local consent_dir="$state_dir/intel"
  local consent_file="$consent_dir/openvino_telemetry"
  [ -L "$state_dir" ] && return 0
  [ -d "$state_dir" ] || install -d -m 0700 -o keystone -g keystone "$state_dir"
  (cd / && runuser -u keystone -- sh -euC -c '
    consent_dir=$1
    consent_file=$2
    [ -L "$consent_dir" ] && exit 0
    [ -e "$consent_file" ] || [ -L "$consent_file" ] && exit 0
    mkdir -p -m 0750 "$consent_dir"
    printf "0\n" >"$consent_file"
    chmod 0640 "$consent_file"
  ' sh "$consent_dir" "$consent_file") || true
}

write_unit() {
  local group supplementary_groups="" postgres_dependency="" cuda_library_path cuda_environment=""
  if [ "$device_enabled" = 1 ]; then
    postgres_dependency=" postgresql.service"
  fi
  if [ "$accel_mode" = cuda ]; then
    # Like the CUDA image, make NVIDIA wheel libraries discoverable by the dynamic
    # loader. Keep the search path local to the Keystone service.
    cuda_library_path=$("$VENV/bin/python" -I -c '
from pathlib import Path
from sysconfig import get_path

nvidia = Path(get_path("purelib")) / "nvidia"
print(":".join(str(path) for path in sorted(nvidia.rglob("lib")) if path.is_dir()))
')
    if [ -n "$cuda_library_path" ]; then
      cuda_environment="Environment=\"LD_LIBRARY_PATH=$cuda_library_path\""
    elif [ "${KEYSTONE_ACCEL:-}" = cuda ]; then
      die "Could not find the NVIDIA libraries in the Keystone venv."
    fi
  elif [ "$accel_mode" = intel ]; then
    for group in render video; do
      if getent group "$group" >/dev/null; then
        usermod -aG "$group" keystone
        supplementary_groups+="${supplementary_groups:+ }$group"
      fi
    done
  fi

  # Settings this script manages for Keystone; config.yaml can't override them.
  write_if_changed "$UNIT" 0644 root:root <<EOF || true
[Unit]
Description=Keystone, a virtual AI Key and AI Port for UniFi Protect
Documentation=https://github.com/seeARMS/keystone
After=network-online.target$postgres_dependency
Wants=network-online.target$postgres_dependency

[Service]
User=keystone
Group=keystone
${supplementary_groups:+SupplementaryGroups=$supplementary_groups}
$cuda_environment
Environment=KEYSTONE_CONFIG=$CONFIG
Environment=KEYSTONE_STATE_DIR=/var/lib/keystone
Environment=KEYSTONE_DEVICE_SYNC_POSTGRES_PASSWORD=true
Environment="KEYSTONE_DEVICE_POSTGRES_ADMIN_URL=$ADMIN_URL"
ExecStart=$VENV/bin/keystone run
Restart=on-failure
RestartSec=5
StateDirectory=keystone
StateDirectoryMode=0700
# Binds the AI Port's adoption port, 443, without running as root.
AmbientCapabilities=CAP_NET_BIND_SERVICE
CapabilityBoundingSet=CAP_NET_BIND_SERVICE
NoNewPrivileges=true

[Install]
WantedBy=multi-user.target
EOF
}

# keystone_pg_hba_block HOST PEERS: prints the managed pg_hba.conf block for controller.host
# and the comma-separated controller.trusted_peers CIDRs. When the console also routes
# Keystone's VLAN, Protect connects from its address on that VLAN, not from controller.host.
keystone_pg_hba_block() {
  local cidr
  case "$1" in
    */*) cidr=$1 ;;
    *:*) cidr=$1/128 ;;
    *[!0-9.]*) cidr=$1 ;;  # a hostname
    *) cidr=$1/32 ;;
  esac
  printf '%s\n' "# BEGIN keystone: managed by install.sh from controller.host and controller.trusted_peers. Add other rules outside this block." \
    "hostssl unifi-protect   unifi-protect   $cidr   scram-sha-256"
  KEYSTONE_CONTROLLER_TRUSTED_PEERS=$2 "$VENV/bin/python" -I -m keystone.peer_networks  # same rules as Docker
  printf '%s\n' "# END keystone"
}

if [ "${KEYSTONE_INSTALL_LIB_ONLY:-0}" = 1 ]; then
  return 0
fi

REPO_URL=https://github.com/seeARMS/keystone.git
APP_DIR=/opt/keystone
SRC_DIR=$APP_DIR/src
VENV=$APP_DIR/venv
CONFIG=/etc/keystone/config.yaml
UNIT=/etc/systemd/system/keystone.service
# Keystone runs as the `keystone` user and connects over the local socket as the
# `keystone` role to set the password Protect rotates for its search database
# (device.sync_postgres_password). Instead of CREATEROLE and ADMIN on `unifi-protect`,
# the role is a member with SET only: the sync enters `unifi-protect` to change its own
# password, so the service cannot create roles or grant `unifi-protect` to others.
ADMIN_URL="postgresql:///postgres?host=/var/run/postgresql"

if [ -n "${KEYSTONE_SETUP_ENV:-}" ] && [ -f "$KEYSTONE_SETUP_ENV" ]; then
  # shellcheck source=/dev/null
  . "$KEYSTONE_SETUP_ENV"
  rm -f "$KEYSTONE_SETUP_ENV"
fi

pg() { (cd / && runuser -u postgres -- psql -v ON_ERROR_STOP=1 -qtA "$@"); }

[ "$(id -u)" -eq 0 ] || die "Run this as root."
# shellcheck source=/dev/null
. /etc/os-release
case "${ID:-}:${VERSION_ID:-}" in
  debian:1[3-9]* | debian:[2-9][0-9]* | ubuntu:2[4-9].* | ubuntu:[3-9][0-9].*) ;;
  *) die "Keystone needs Debian 13+ or Ubuntu 24.04+ (this is ${PRETTY_NAME:-unknown})." ;;
esac
say "Installing packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq --no-install-recommends \
  ca-certificates curl ffmpeg git python3 python3-venv >/dev/null

say "Installing Keystone"
id keystone >/dev/null 2>&1 ||
  useradd --system --home-dir /var/lib/keystone --no-create-home --shell /usr/sbin/nologin keystone
mkdir -p "$APP_DIR"
if [ -n "${KEYSTONE_SRC:-}" ]; then
  rm -rf "$SRC_DIR"
  cp -a "$KEYSTONE_SRC" "$SRC_DIR"
else
  ref=${KEYSTONE_REF:-$(GIT_TERMINAL_PROMPT=0 git ls-remote --tags --refs "$REPO_URL" 'v*' |
    sed 's|.*refs/tags/||' | sort -V | tail -n1 || true)}
  ref=${ref:-main}
  if [ -d "$SRC_DIR/.git" ]; then
    git -C "$SRC_DIR" fetch --quiet --depth 1 origin "$ref"
    git -C "$SRC_DIR" checkout --quiet --force FETCH_HEAD
  else
    rm -rf "$SRC_DIR"
    git clone --quiet --depth 1 --branch "$ref" "$REPO_URL" "$SRC_DIR"
  fi
fi
[ -x "$VENV/bin/python" ] || python3 -m venv "$VENV"
has_openvino=false
has_cuda=false
if "$VENV/bin/pip" show onnxruntime-openvino >/dev/null 2>&1; then
  has_openvino=true
fi
if "$VENV/bin/pip" show onnxruntime-gpu >/dev/null 2>&1; then
  has_cuda=true
fi
if [ ! -f "$CONFIG" ]; then
  keystone_collect_setup "$VENV/bin/python" "$has_openvino" "$has_cuda"
else
  # An upgrade keeps config.yaml: its vision.provider decides whether the OpenVINO packages stay.
  vision_provider=$(KEYSTONE_CONFIG="$CONFIG" "$VENV/bin/python" -I -c '
import os, yaml
try:
    with open(os.environ["KEYSTONE_CONFIG"], encoding="utf-8") as file:
        vision = (yaml.safe_load(file) or {}).get("vision") or {}
    print(str(vision.get("provider") or "").strip().lower())
except Exception:
    pass
' 2>/dev/null) || vision_provider=""
  keystone_resolve_accel 0 "$has_openvino" "$has_cuda"
fi
if [ "$accel_mode" = intel ]; then
  say "Installing Intel GPU runtime packages"
  install_intel_drivers
  disable_openvino_telemetry
fi
install_keystone_packages

if [ ! -f "$CONFIG" ]; then
  say "Writing $CONFIG"
  write_config
fi

# Read settings back through Keystone's own loader with a clean environment so shell
# KEYSTONE_* variables can't differ from what the systemd unit will actually load.
read -r device_enabled controller web_host web_port web_enabled vision_provider trusted_peers < <(env -i PATH="$PATH" KEYSTONE_CONFIG="$CONFIG" "$VENV/bin/python" -c '
from keystone.config import load_config
c = load_config()
print(int(c.device.enabled), c.controller.host, c.web.bind_host or "127.0.0.1", c.web.port, int(c.web.enabled), c.vision.provider.lower(), ",".join(c.controller.trusted_peers))
') || die "Could not read $CONFIG."

write_unit

if [ "$device_enabled" = 1 ]; then
  # Debian creates the PostgreSQL cluster in the system locale, which a fresh container
  # often leaves as C (SQL_ASCII). Protect's search database needs UTF-8.
  mkdir -p /etc/postgresql-common/createcluster.d
  echo "initdb_options = '--encoding=UTF8 --locale=C.UTF-8'" >/etc/postgresql-common/createcluster.d/keystone.conf
  # ssl-cert first, so the PostgreSQL cluster is created with its TLS certificate.
  apt-get install -y -qq --no-install-recommends ssl-cert >/dev/null
  apt-get install -y -qq --no-install-recommends postgresql >/dev/null
  # Protect connects to port 5432, so use the cluster there.
  read -r pg_major pg_cluster < <(pg_lsclusters --no-header | awk '$3 == 5432 {print $1, $2; exit}') ||
    die "No PostgreSQL cluster uses port 5432, which Protect connects to. See: pg_lsclusters"
  apt-get install -y -qq --no-install-recommends "postgresql-$pg_major-pgvector" >/dev/null

  say "Setting up PostgreSQL $pg_major/$pg_cluster for Find Anything"
  pg_conf=/etc/postgresql/$pg_major/$pg_cluster
  pg_action=start
  write_if_changed "$pg_conf/conf.d/keystone.conf" 0644 postgres:postgres <<'EOF' && pg_action=restart
# Managed by Keystone's install.sh. Protect connects over TLS on 5432 for Find Anything.
listen_addresses = '*'
ssl = on
ssl_min_protocol_version = 'TLSv1.2'
ssl_cert_file = '/etc/ssl/certs/ssl-cert-snakeoil.pem'
ssl_key_file = '/etc/ssl/private/ssl-cert-snakeoil.key'
EOF
  {
    sed '/^# BEGIN keystone/,/^# END keystone/d' "$pg_conf/pg_hba.conf"
    keystone_pg_hba_block "$controller" "$trusted_peers"
  } | write_if_changed "$pg_conf/pg_hba.conf" 0640 postgres:postgres && pg_action=restart
  pg_unit="postgresql@$pg_major-$pg_cluster"
  systemctl "$pg_action" "$pg_unit" ||
    die "PostgreSQL couldn't be started ($pg_unit). The AI Key needs it for Find Anything. Set device.enabled: false for an AI-Port-only instance."

  pg_connection_error="PostgreSQL cluster $pg_major/$pg_cluster isn't accepting connections. See: systemctl status $pg_unit"
  protect_db=$(pg -c "SELECT 1 FROM pg_database WHERE datname = 'unifi-protect'") || die "$pg_connection_error"
  init_sql=$SRC_DIR/docker/init-protect-db.sql
  if [ "$protect_db" != 1 ]; then
    server_encoding=$(pg -c 'SHOW server_encoding') || die "$pg_connection_error"
    [ "$server_encoding" = UTF8 ] ||
      die "PostgreSQL cluster $pg_major/$pg_cluster isn't UTF-8. Recreate it with: pg_dropcluster --stop $pg_major $pg_cluster && pg_createcluster --locale C.UTF-8 --start $pg_major $pg_cluster"
    pg -f "$init_sql"
  elif grep -q 'keystone_roles_only' "$init_sql"; then
    pg -v keystone_roles_only=1 -f "$init_sql"
  fi
  if ! grep -q 'keystone_roles_only' "$init_sql"; then
    # Older pinned releases (<= v0.1.7) leave keystone role creation to the installer
    # and rotate passwords with direct ALTER ROLE.
    pg <<'EOF'
SET client_min_messages = warning;
DO $$ BEGIN
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'keystone') THEN
    CREATE ROLE keystone LOGIN CREATEROLE;
  END IF;
END $$;
GRANT "unifi-protect" TO keystone WITH ADMIN TRUE, INHERIT FALSE, SET FALSE;
EOF
  fi
else
  say "Skipping PostgreSQL setup because the AI Key is off (device.enabled: false). If you turn it on later, run this script again."
  if systemctl is-enabled --quiet postgresql 2>/dev/null; then
    say "Keystone no longer starts PostgreSQL. If nothing else on this host uses it, you can turn it off with: systemctl disable --now postgresql"
  fi
fi

say "Starting Keystone (the first start downloads about 1.6 GB of models)"
systemctl daemon-reload
systemctl enable --quiet keystone
systemctl restart keystone
pid=$(systemctl show -p MainPID --value keystone)
case "$web_host" in
  0.0.0.0 | "") web_probe_host=127.0.0.1 ;;
  ::) web_probe_host='[::1]' ;;
  *:*) web_probe_host="[$web_host]" ;;
  *) web_probe_host=$web_host ;;
esac
healthy=false
for _ in $(seq 450); do  # up to 15 minutes, for the model download on slow links
  sleep 2
  [ "$(systemctl show -p MainPID --value keystone)" = "$pid" ] || break  # it exited
  if [ "$web_enabled" = 1 ]; then
    curl -g -fsS -o /dev/null "http://$web_probe_host:$web_port/healthz" 2>/dev/null && healthy=true && break
  elif systemctl is-active --quiet keystone; then
    healthy=true && break
  fi
done

ip=$(hostname -I | awk '{print $1}')
version=$("$VENV/bin/keystone" --version)
if ! $healthy; then
  journalctl -u keystone -n 20 --no-pager || true
  service_result=$(systemctl show -p Result --value keystone 2>/dev/null || true)
  service_status=$(systemctl show -p ExecMainStatus --value keystone 2>/dev/null || true)
  if [ "$service_result" = signal ] || [ "$service_result" = core-dump ]; then
    die "$version crashed during startup (systemd Result=$service_result, status=$service_status). Check the journal output above; if you enabled Intel GPU acceleration on an unsupported GPU (such as Intel Gen 9/9.5 UHD 630), re-run with KEYSTONE_ACCEL=cpu. Full logs: journalctl -u keystone -n 100 --no-pager"
  fi
  die "$version is installed but didn't start (systemd Result=${service_result:-unknown}, status=${service_status:-unknown}). Check the journal output above and controller.host in $CONFIG, then: journalctl -u keystone -f"
fi
say "$version is running on $ip"
env -i PATH="$PATH" KEYSTONE_CONFIG="$CONFIG" "$VENV/bin/python" - "$CONFIG" "$ip" <<'PY'
import sys
from keystone import ort_runtime
from keystone.config import load_config

config_path, ip = sys.argv[1], sys.argv[2]
c = load_config()
vision_on = c.vision.captions_enabled
emb_backend = (c.embeddings.backend or "clip").lower()
emb_label = "CLIP" if emb_backend == "clip" else emb_backend

print(f"\nWhat's enabled (edit {config_path} anytime):")
if getattr(c.acceleration, "enabled", True):  # Also support older KEYSTONE_REF releases.
    if ort_runtime.openvino_available():
        probe = getattr(ort_runtime, "probe_openvino_devices", None)
        devices = probe() if callable(probe) else None
        if devices:
            openvino = f"available ({', '.join(device_id for device_id, _ in devices)})"
        else:
            openvino = "available"
    else:
        openvino = "unavailable"
    print(
        f"  Hardware acceleration       (provider: {c.acceleration.provider}, "
        f"OpenVINO: {openvino}, AI Port decode: {c.acceleration.ffmpeg_hwaccel})"
    )
else:
    print("  Hardware acceleration       (off; CPU inference and software decode)")
if c.embeddings.enabled:
    print(f"  ✓ Find Anything search        ({emb_label} embeddings)")
else:
    print(f"  ✗ Find Anything search        (off — set embeddings.enabled: true in {config_path})")
if vision_on:
    print(f"  ✓ Event descriptions          ({c.vision.provider} / {c.vision.model})")
else:
    print(f"  ✗ Event descriptions          (off — set vision.provider, base_url, and model in {config_path})")
print(
    "  ✓ Speech-to-Text transcripts  (local Whisper; transcribes camera mic audio)"
    if c.stt.enabled
    else f"  ✗ Speech-to-Text transcripts  (off — set stt.enabled: true in {config_path})"
)
if c.lpr.enabled and c.lpr.native_protect:
    print("  ✓ License plate recognition   (local OCR; feeds Protect Known Vehicles)")
elif c.lpr.enabled:
    print("  ✓ License plate recognition   (local OCR; captions only — native_protect is off)")
else:
    print(f"  ✗ License plate recognition   (off — set lpr.enabled: true in {config_path})")
print(
    "  ✓ Enhance Face                (GFPGAN; loads on demand)"
    if c.enhance.enabled
    else f"  ✗ Enhance Face                (off — set enhance.enabled: true in {config_path})"
)
if c.faces.enabled and c.faces.native_protect:
    print("  ✓ Face recognition            (InsightFace; feeds Protect Faces)")
elif c.faces.enabled:
    print("  ✓ Face recognition            (InsightFace; captions only — native_protect is off)")
else:
    print(f"  ✗ Face recognition            (off — set faces.enabled: true in {config_path})")
print(
    "  ✓ Virtual AI Port             (for ONVIF / Scrypted / legacy UniFi cameras)"
    if c.aiport.enabled
    else f"  ✗ Virtual AI Port             (off — set aiport.enabled: true in {config_path})"
)

intel = []
if c.embeddings.enabled or vision_on:
    intel.append("Basic Object Recognition")
if vision_on:
    intel.append("AI Summary")
if c.stt.enabled:
    intel.append("Speech-to-Text")

print("\nNext steps in UniFi Protect:")
print('  1. Open UniFi Devices and adopt the AI Key "keystone" (ubnt / ubnt).')
if c.aiport.enabled:
    print("     Also adopt the AI Port and pair your ONVIF / legacy UniFi cameras to it.")
step = 2
if intel:
    print(f"  {step}. Open Settings → Intelligence and enable: {', '.join(intel)}.")
    if vision_on or c.stt.enabled:
        print(
            "     (On Protect 7.4+, these live inside Basic Understanding — toggle it Off then On "
            "and click Apply Changes, or switch to Selected Only to pick features per camera.)"
        )
    else:
        print("     (On Protect 7.4+, this lives inside Basic Understanding → Object Indexing.)")
    if not vision_on:
        print(f"     (Event descriptions are disabled until you configure vision.* in {config_path} and enable AI Summary.)")
    step += 1
elif not vision_on:
    print(f"  {step}. Event descriptions are disabled until you configure vision.* in {config_path} and enable AI Summary.")
    step += 1

legacy = []
if c.faces.enabled and c.faces.native_protect:
    legacy.append("Face Recognition")
if c.lpr.enabled and c.lpr.native_protect:
    legacy.append("License Plate Recognition")
if legacy:
    print(f"  {step}. On G4/G5 cameras, enable Legacy Camera Enhancement → {' and '.join(legacy)}.")

bind_host = (c.web.bind_host or "127.0.0.1").strip()
dash_host = f"[{bind_host}]" if ":" in bind_host else bind_host
if bind_host in {"127.0.0.1", "::1"}:
    dash_line = f"ssh -L {c.web.port}:{dash_host}:{c.web.port} root@{ip}, then open http://{dash_host}:{c.web.port}"
elif bind_host in {"0.0.0.0", "::"}:
    dash_line = f"http://{ip}:{c.web.port} (exposed on LAN without login)"
else:
    dash_line = f"http://{dash_host}:{c.web.port} (no login)"

print(f"""
Apply config changes: systemctl restart keystone
Dashboard: {dash_line}
Logs:      journalctl -u keystone -f
Update:    run this script again.""")
PY

"""Validate trusted peer networks for Keystone and the Docker PostgreSQL images."""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Mapping
from ipaddress import IPv4Network, IPv6Address, IPv6Network, ip_network


def parse_peer_network(value: str) -> IPv4Network | IPv6Network:
    address, slash, prefix = value.partition("/")
    if address.startswith("[") and address.endswith("]") and ":" in address:
        address = address[1:-1]
    literal = address + slash + prefix
    # Require numeric prefixes and unscoped addresses. The result is also used in pg_hba.conf.
    if not re.fullmatch(r"[0-9a-fA-F:.]+(?:/[0-9]{1,3})?", literal):
        raise ValueError("expected an IP address or CIDR")
    network = ip_network(literal, strict=False)
    if (
        isinstance(network, IPv6Network)
        and (mapped := IPv6Address(address).ipv4_mapped) is not None
    ):
        if network.prefixlen <= 96:
            raise ValueError("IPv4-mapped CIDRs must be narrower than /96")
        network = IPv4Network((mapped, network.prefixlen - 96), strict=False)
    if network.prefixlen == 0:
        raise ValueError("wildcard /0 networks are not allowed")
    return network


def normalize_trusted_peers(value: str | list[str]) -> list[str]:
    if isinstance(value, str):
        value = value.split(",")
    if not isinstance(value, list) or any(not isinstance(entry, str) for entry in value):
        raise ValueError("expected a list or comma-separated string of IP addresses or CIDRs")

    peers = []
    for raw in value:
        entry = raw.strip()
        if not entry:
            continue
        try:
            peers.append(str(parse_peer_network(entry)))
        except ValueError as exc:
            raise ValueError(f"invalid entry {entry!r}: {exc}") from exc
    return peers


def resolve_trusted_peers(
    env: Mapping[str, str],
    config_path: str | os.PathLike[str] | None = None,
) -> list[str]:
    """Resolve trusted peer CIDRs with load_config's env-over-YAML precedence."""
    var = "KEYSTONE_CONTROLLER_TRUSTED_PEERS"
    raw_env = env.get(var)
    if raw_env:
        try:
            return normalize_trusted_peers(raw_env)
        except ValueError as exc:
            raise ValueError(f"{var}: {exc}") from exc
    if not config_path:
        return []
    path = os.path.expanduser(os.fspath(config_path))
    if not os.path.isfile(path):
        return []
    import yaml

    try:
        with open(path, encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Could not read {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"Config file must be a YAML mapping: {path}")
    controller = raw.get("controller")
    if controller is None:
        return []
    if not isinstance(controller, dict):
        raise ValueError("controller section must be a mapping")
    raw_peers = controller.get("trusted_peers")
    if raw_peers is None:
        return []
    try:
        return normalize_trusted_peers(raw_peers)
    except ValueError as exc:
        raise ValueError(f"controller.trusted_peers: {exc}") from exc


if __name__ == "__main__":
    # Validate the entire list before returning rules to either Docker entrypoint.
    # Stay stdlib-only without --config so keystone-postgres (python3-minimal) needs no extras.
    config_path: str | None = None
    if len(sys.argv) == 3 and sys.argv[1] == "--config":
        config_path = sys.argv[2]
    elif len(sys.argv) != 1:
        sys.exit("Usage: python3 -m keystone.peer_networks [--config PATH]")
    try:
        peers = resolve_trusted_peers(os.environ, config_path)
    except ValueError as exc:
        sys.exit(f"ERROR: {exc}")
    for peer in peers:
        print(f"hostssl unifi-protect   unifi-protect   {peer}   scram-sha-256")

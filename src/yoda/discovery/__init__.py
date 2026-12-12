"""Discovery of candidate data sources. Lists only; never reads data or authenticates."""

from __future__ import annotations

from pathlib import Path

from yoda.discovery.docker import scan_docker
from yoda.discovery.envscan import scan_configs
from yoda.discovery.files import default_roots, walk
from yoda.discovery.models import Candidate
from yoda.discovery.network import scan_localhost, scan_network


def discover(
    roots: list[Path], *, files: bool = True, databases: bool = True, network: bool = False,
    max_depth: int = 6, subnets=None,
) -> list[Candidate]:
    found: list[Candidate] = []
    if files:
        found.extend(walk(roots, max_depth=max_depth))
    if databases:
        dock = scan_docker()
        found.extend(dock)
        docker_locs = {c.location for c in dock}
        found.extend(c for c in scan_localhost() if c.location not in docker_locs)
        found.extend(scan_configs([r for r in roots if r.is_dir()]))
    if network:
        found.extend(scan_network(subnets))
    return found


__all__ = ["Candidate", "default_roots", "discover", "scan_configs", "scan_docker", "scan_localhost",
           "scan_network", "walk"]

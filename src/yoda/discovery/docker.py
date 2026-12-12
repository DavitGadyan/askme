"""Detect database containers via `docker ps`."""

from __future__ import annotations

import json
import re
import shutil
import subprocess

from yoda.discovery.models import Candidate

IMAGE_KIND = [
    (re.compile(r"postgres|postgis|timescale", re.I), "postgres"),
    (re.compile(r"mysql|mariadb|percona", re.I), "mysql"),
    (re.compile(r"mongo", re.I), "mongodb"),
    (re.compile(r"mssql|sqlserver", re.I), "mssql"),
    (re.compile(r"redis", re.I), "redis"),
    (re.compile(r"oracle", re.I), "oracle"),
    (re.compile(r"clickhouse", re.I), "clickhouse"),
    (re.compile(r"elasticsearch|opensearch", re.I), "elasticsearch"),
]

PORT_RE = re.compile(r"(?:(\d+\.\d+\.\d+\.\d+|\[::\]|::):)?(\d+)->(\d+)/tcp")


def scan_docker() -> list[Candidate]:
    exe = shutil.which("docker")
    if not exe:
        return []
    try:
        res = subprocess.run([exe, "ps", "--format", "{{json .}}"], capture_output=True, text=True, timeout=8)
    except (OSError, subprocess.TimeoutExpired):
        return []
    if res.returncode != 0:
        return []
    out: list[Candidate] = []
    for line in res.stdout.splitlines():
        try:
            c = json.loads(line)
        except ValueError:
            continue
        image = c.get("Image", "")
        kind = next((k for rx, k in IMAGE_KIND if rx.search(image)), None)
        if not kind:
            continue
        ports = [(int(m.group(2)), int(m.group(3))) for m in PORT_RE.finditer(c.get("Ports", ""))]
        host_port = ports[0][0] if ports else None
        out.append(Candidate(
            kind=kind,
            location=f"127.0.0.1:{host_port}" if host_port else f"docker:{c.get('Names')}",
            origin="docker",
            preview={"container": c.get("Names"), "image": image, "ports": c.get("Ports", "")},
            options={"host": "127.0.0.1", "port": host_port} if host_port else {},
            confidence="high" if host_port else "low",
        ))
    return out

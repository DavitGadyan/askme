"""Async TCP port probing for DB servers on localhost and (opt-in) private subnets."""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from collections.abc import Iterable

import psutil

from yoda.discovery.fingerprint import fingerprint
from yoda.discovery.models import DB_PORTS, Candidate

MAX_HOSTS = 1024


class NetworkScopeError(ValueError):
    pass


def local_subnets() -> list[ipaddress.IPv4Network]:
    nets: list[ipaddress.IPv4Network] = []
    for _, addrs in psutil.net_if_addrs().items():
        for a in addrs:
            if a.family != socket.AF_INET or not a.netmask:
                continue
            ip = ipaddress.IPv4Address(a.address)
            if ip.is_loopback or ip.is_link_local:
                continue
            net = ipaddress.IPv4Network(f"{a.address}/{a.netmask}", strict=False)
            if net.prefixlen < 24:  # cap to the /24 around the host
                net = ipaddress.IPv4Network(f"{a.address}/24", strict=False)
            if net.is_private and net not in nets:
                nets.append(net)
    return nets


def validate_subnet(cidr: str) -> ipaddress.IPv4Network:
    net = ipaddress.IPv4Network(cidr, strict=False)
    if not net.is_private:
        raise NetworkScopeError(f"{net} is not a private range; yoda only scans private networks")
    if net.num_addresses > MAX_HOSTS:
        raise NetworkScopeError(f"{net} has {net.num_addresses} addresses; max is {MAX_HOSTS} (/22)")
    return net


async def _probe(host: str, port: int, timeout: float, sem: asyncio.Semaphore) -> tuple[str, int] | None:
    async with sem:
        try:
            _, w = await asyncio.wait_for(asyncio.open_connection(host, port), timeout)
        except (OSError, asyncio.TimeoutError):
            return None
        w.close()
        try:
            await w.wait_closed()
        except OSError:
            pass
        return host, port


async def scan_hosts(
    hosts: Iterable[str], ports: Iterable[int] = DB_PORTS, *, timeout: float = 0.4, concurrency: int = 256,
    origin: str = "network",
) -> list[Candidate]:
    sem = asyncio.Semaphore(concurrency)
    ports = list(ports)
    tasks = [_probe(h, p, timeout, sem) for h in hosts for p in ports]
    open_ = [r for r in await asyncio.gather(*tasks) if r]
    out: list[Candidate] = []
    for host, port in open_:
        engine = DB_PORTS.get(port, "unknown")
        ok = await fingerprint(host, port, engine)
        if ok is False and engine in ("postgres", "mysql", "mongodb"):
            conf = "low"
        else:
            conf = "high" if ok else "medium"
        out.append(Candidate(kind=engine, location=f"{host}:{port}", origin=origin, confidence=conf,
                             options={"host": host, "port": port}))
    return out


def scan_localhost(timeout: float = 0.3) -> list[Candidate]:
    return asyncio.run(scan_hosts(["127.0.0.1"], timeout=timeout, origin="localhost"))


def scan_network(subnets: list[ipaddress.IPv4Network] | None = None, timeout: float = 0.4) -> list[Candidate]:
    subnets = subnets or local_subnets()
    own = {a.address for addrs in psutil.net_if_addrs().values() for a in addrs if a.family == socket.AF_INET}
    hosts: list[str] = []
    for net in subnets:
        if not net.is_private:
            raise NetworkScopeError(f"refusing to scan public range {net}")
        hosts.extend(str(h) for h in net.hosts() if str(h) not in own)
    if len(hosts) > MAX_HOSTS * 2:
        raise NetworkScopeError(f"too many hosts ({len(hosts)})")
    return asyncio.run(scan_hosts(hosts, timeout=timeout))

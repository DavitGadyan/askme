import asyncio
import socket

from yoda.discovery.envscan import mask, scan_configs
from yoda.discovery.files import walk
from yoda.discovery.network import NetworkScopeError, scan_hosts, validate_subnet

import pytest


def test_walk_finds_supported_and_skips_ignored(tmp_path):
    (tmp_path / "a.csv").write_text("x,y\n1,2\n")
    (tmp_path / "notes.txt").write_text("just some prose without delimiters\nreally\n")
    (tmp_path / "table.txt").write_text("a;b;c\n1;2;3\n4;5;6\n")
    (tmp_path / "fake.db").write_bytes(b"not sqlite at all")
    nm = tmp_path / "node_modules"
    nm.mkdir()
    (nm / "ignored.csv").write_text("a,b\n1,2\n")
    hidden = tmp_path / ".secret"
    hidden.mkdir()
    (hidden / "h.csv").write_text("a,b\n1,2\n")
    (tmp_path / "empty.csv").write_text("")
    (tmp_path / "~$lock.xlsx").write_bytes(b"x")
    import sqlite3

    con = sqlite3.connect(tmp_path / "real.db")
    con.execute("create table t(a)")
    con.commit()
    con.close()
    found = {p.location.rsplit("/", 1)[-1]: p.kind for p in walk([tmp_path])}
    assert found == {"a.csv": "csv", "table.txt": "csv", "real.db": "sqlite"}


def test_walk_respects_depth(tmp_path):
    d = tmp_path
    for i in range(4):
        d = d / f"d{i}"
        d.mkdir()
    (d / "deep.csv").write_text("a,b\n1,2\n")
    assert list(walk([tmp_path], max_depth=2)) == []
    assert len(list(walk([tmp_path], max_depth=6))) == 1


def test_env_scan_masks_passwords(tmp_path):
    (tmp_path / ".env").write_text("DATABASE_URL=postgresql://shop:s3cret@db.local:5432/shop\n"
                                   "MONGO=mongodb://u:p@127.0.0.1:27017/app\nTEMPLATE=postgres://${USER}@x/y\n")
    found = scan_configs([tmp_path])
    locs = sorted(c.location for c in found)
    assert locs == ["mongodb://u:****@127.0.0.1:27017/app", "postgresql://shop:****@db.local:5432/shop"]
    assert all("s3cret" not in c.location for c in found)
    assert {c.kind for c in found} == {"postgres", "mongodb"}
    assert mask("mysql://root@h/db") == "mysql://root@h/db"


def test_subnet_validation():
    assert validate_subnet("192.168.1.0/24").num_addresses == 256
    with pytest.raises(NetworkScopeError):
        validate_subnet("8.8.8.0/24")
    with pytest.raises(NetworkScopeError):
        validate_subnet("10.0.0.0/16")


def test_port_probe_finds_open_port():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen()
    port = srv.getsockname()[1]
    try:
        out = asyncio.run(scan_hosts(["127.0.0.1"], [port], timeout=0.5, origin="localhost"))
    finally:
        srv.close()
    assert len(out) == 1 and out[0].location == f"127.0.0.1:{port}"

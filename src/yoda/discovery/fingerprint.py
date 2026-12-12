"""Harmless protocol handshakes that confirm which DB engine listens on a port. No authentication."""

from __future__ import annotations

import asyncio
import struct


async def _pg(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> bool:
    # SSLRequest: length 8, code 80877103 -> server replies 'S' or 'N'
    writer.write(struct.pack("!ii", 8, 80877103))
    await writer.drain()
    b = await asyncio.wait_for(reader.read(1), 1.0)
    return b in (b"S", b"N")


async def _mysql(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> bool:
    data = await asyncio.wait_for(reader.read(64), 1.0)
    return len(data) > 5 and data[4] in (0x0A, 0xFF)  # protocol v10 greeting (or error packet)


async def _mongo(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> bool:
    # OP_QUERY isMaster on admin.$cmd (legacy, still answered by modern servers for handshake)
    doc = b"\x13\x00\x00\x00\x10isMaster\x00\x01\x00\x00\x00\x00"
    coll = b"admin.$cmd\x00"
    body = struct.pack("<i", 0) + coll + struct.pack("<ii", 0, -1) + doc
    header = struct.pack("<iiii", 16 + len(body), 1, 0, 2004)
    writer.write(header + body)
    await writer.drain()
    data = await asyncio.wait_for(reader.read(16), 1.0)
    return len(data) == 16 and struct.unpack("<i", data[12:16])[0] in (1, 2013)


async def _redis(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> bool:
    writer.write(b"PING\r\n")
    await writer.drain()
    data = await asyncio.wait_for(reader.read(32), 1.0)
    return data.startswith((b"+PONG", b"-NOAUTH", b"-ERR"))


PROBES = {"postgres": _pg, "mysql": _mysql, "mongodb": _mongo, "redis": _redis}


async def fingerprint(host: str, port: int, engine: str, timeout: float = 1.0) -> bool | None:
    """True = confirmed, False = something else answered, None = no probe for this engine."""
    probe = PROBES.get(engine)
    if probe is None:
        return None
    try:
        reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout)
    except (OSError, asyncio.TimeoutError):
        return False
    try:
        return await probe(reader, writer)
    except (OSError, asyncio.TimeoutError, struct.error):
        return False
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except OSError:
            pass

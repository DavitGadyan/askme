# Discovery specification

Discovery **only lists** candidate sources. It never reads table contents, never authenticates and never guesses credentials.

## 1. Filesystem scan

**Default roots** (when `yoda scan` gets no paths):
- the workspace directory;
- `~/Documents`, `~/Desktop`, `~/Downloads` and `~/OneDrive*`, where they exist;
- on Windows, also `%USERPROFILE%\Documents`, plus mapped network drives if `--include-mounts` is given.

**Matched extensions:**

| Kind | Extensions |
|---|---|
| spreadsheet | `.xlsx .xlsm .xls .ods` |
| delimited | `.csv .tsv .txt` (a `.txt` counts only if the sniffer detects a delimiter in the first 4 KB) |
| columnar | `.parquet` |
| json | `.json .jsonl .ndjson` (array or one record per line) |
| sqlite | `.sqlite .sqlite3 .db .db3`, accepted only when the header magic is `SQLite format 3\0` |
| access | `.accdb .mdb`. These are reported, and need `mdbtools` to ingest |

**Ignored directories** (any match by name): `.git node_modules .venv venv __pycache__ .cache .npm .cargo .rustup site-packages dist build .Trash $RECYCLE.BIN AppData/Local/Temp Library/Caches snap .local/share/Trash .yoda`, and every hidden directory unless it was passed in explicitly.

**Limits:**
- maximum depth 6 (`--max-depth`);
- files larger than 2 GB are skipped, and files over 200 MB are flagged as `large`;
- a 0-byte file is skipped;
- the walk stops after 20,000 matches and prints a warning.

**Recorded per file:** path, kind, size, mtime, and a cheap preview: sheet names for workbooks, the header row for CSV, table names for SQLite.

**De-duplication:** a file already registered at the same path is updated, not duplicated.

## 2. Local database detection

1. **Localhost port probe** on 127.0.0.1 and ::1:

   | Port | Engine | Support |
   |---|---|---|
   | 5432 | PostgreSQL | ingest |
   | 3306 | MySQL/MariaDB | ingest |
   | 1433 | MS SQL Server | ingest (extra) |
   | 27017 | MongoDB | ingest |
   | 1521 | Oracle | ingest (extra) |
   | 6379 | Redis | report only |
   | 9200 | Elasticsearch | report only |
   | 5984 | CouchDB | report only |
   | 8123 | ClickHouse HTTP | report only |

2. **Fingerprinting** (`fingerprint.py`) confirms the engine with harmless handshakes:
   - Postgres: send an SSLRequest and expect a reply of `S` or `N`;
   - MySQL: read the server greeting, whose protocol byte is `0x0a`;
   - Mongo: send an `isMaster` OP_QUERY (or `hello` via pymongo with serverSelectionTimeout=500ms) without credentials;
   - other ports are trusted by port number alone.

   If the fingerprint fails, the result is reported as `confidence=low`.
3. **Connection strings in config files:** scan `.env`, `*.env`, `docker-compose*.yml`, `appsettings*.json`, `config/*.{yml,yaml,toml,ini}` and `settings.py` under the scan roots, with depth ≤ 4. The regex covers URL schemes `postgres(ql)?://`, `mysql(\+\w+)?://`, `mssql(\+\w+)?://`, `mongodb(\+srv)?://`, `sqlite:///`, `oracle(\+\w+)?://`.
   - The password is **masked** when displayed and is not stored in plain text. If the user accepts the source at `connect` time, it is moved into the keyring.
4. **Docker:** when `docker` is on PATH, run `docker ps --format '{{json .}}'`. Containers whose image matches `postgres|mysql|mariadb|mongo|mssql|redis|oracle` are reported, along with their published ports.

## 3. Network probe (opt-in)

- Runs only with `--network`, **and** after an interactive confirmation that explains what will happen. `-y` skips the confirmation only in non-interactive use, and the audit log still records it.
- **Targets:**
  - the /24 of every non-loopback IPv4 interface found via `psutil.net_if_addrs()`;
  - networks larger than /24 are capped at a /24 around the host;
  - `--subnet CIDR` overrides the target, up to /22 (1024 hosts).
- Ports come from the table above.
- Uses `asyncio.open_connection` with a 0.4 s timeout and at most 256 connections at once. One pass over a /24 with 9 ports takes about 10 s.
- An open port gets fingerprinted. Results are stored as `kind=<engine>`, `location=host:port`, `origin=network`.
- **Never** tries credentials, never runs a brute force and never scans outside the private ranges (10/8, 172.16/12, 192.168/16). Public ranges are refused.

## 4. Source record

```text
_yoda.sources(
  id          INTEGER PK,
  name        TEXT UNIQUE,      -- slug, e.g. sales_2024_xlsx, pg_localhost_shop
  kind        TEXT,             -- csv|excel|parquet|json|sqlite|postgres|mysql|mssql|mongodb|oracle|redis|...
  location    TEXT,             -- path or host:port[/db]
  origin      TEXT,             -- file|localhost|envfile|docker|network|manual
  status      TEXT,             -- discovered|connected|ingested|error|unsupported
  options     JSON,             -- database name, username, schema filter, mode (snapshot|attach)
  preview     JSON,
  size_bytes  BIGINT, mtime TIMESTAMP,
  last_sync   TIMESTAMP, error TEXT,
  created_at  TIMESTAMP
)
```

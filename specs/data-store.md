# Data store specification

## Warehouse

- A single DuckDB file: `<workspace>/.yoda/warehouse.duckdb`.
- Each source gets its own schema: `src_<source_name>`. For example, `src_sales_2024_xlsx.orders` or `src_pg_localhost_shop.customers`.
- The catalog lives in the schema `_yoda`.
- **Table naming:** names are sanitised to `[a-z0-9_]`, lowercased and limited to 63 characters. On a collision, `_2`, `_3`… is appended. The original name is kept in the catalog.
- Writes (ingestion) use a read-write connection held only by the ingest process. Agent queries use a separate **read-only** connection (`duckdb.connect(path, read_only=True)`).
  - A small exception: a REPL session that also ingests reopens its connection after the ingest finishes.

## Ingestion modes

| Mode | Used for | Behaviour |
|---|---|---|
| `snapshot` (default) | all kinds | Copy rows into DuckDB tables. Always works offline. The row cap is `ingest.max_rows` (default 5,000,000 per table) |
| `attach` | sqlite, postgres, mysql | `ATTACH '<dsn>' AS src_x (TYPE postgres, READ_ONLY)`. Queries go live against the source. Nothing is copied, but the source must be reachable. Catalog profiling still runs, on a sample |

## Per-kind ingestion

| Kind | How it is read |
|---|---|
| csv/tsv/txt | DuckDB `read_csv_auto` (`sample_size=-1` for files < 50 MB), with a fallback to pandas using encoding detection (utf-8 → cp1252 → latin-1) |
| excel | `pandas.read_excel(sheet_name=None)`; each non-empty sheet becomes one table, named `<file>_<sheet>`. **Header detection:** the first row whose non-null count is ≥ 50 % of the max columns *and* that is mostly strings. Leading blank rows and all-null columns are dropped. Merged header cells are forward-filled. Dates are parsed when ≥ 80 % of a column parses as dates |
| parquet | `read_parquet` |
| json/jsonl | `read_json_auto`; nested structs are kept as STRUCT, and the profiler reports them |
| sqlite | DuckDB sqlite scanner (`ATTACH … (TYPE sqlite)`), then `CREATE TABLE … AS SELECT *` |
| postgres/mysql | Try the DuckDB scanner extension first (fast). If it is unavailable, fall back to SQLAlchemy reflection and `pd.read_sql(chunksize=50_000)`. Schemas: all non-system schemas, or `options.schemas` |
| mssql/oracle | SQLAlchemy + `pd.read_sql` chunks (optional extras) |
| mongodb | For each collection (system collections excluded), sample up to `ingest.mongo_sample` docs (default 1000) to infer fields, then stream all docs (row cap applies). `pandas.json_normalize(sep="__")` flattens nested objects. **Arrays of objects** become child tables `<coll>__<field>` with a `_parent_id` column. Arrays of scalars are stored as a JSON string. `ObjectId` becomes a string; datetimes are preserved |

## Catalog schema

```sql
CREATE TABLE _yoda.tables (
  table_fqn     TEXT PRIMARY KEY,   -- src_x.orders
  source_id     INTEGER,
  original_name TEXT,               -- "Orders 2024" / sheet / collection
  row_count     BIGINT,
  column_count  INTEGER,
  description   TEXT,               -- heuristic or LLM generated
  sample_rows   JSON,               -- 3 rows
  ingested_at   TIMESTAMP,
  fingerprint   TEXT                -- mtime/size or row count + max(updated_at) for change detection
);
CREATE TABLE _yoda.columns (
  table_fqn TEXT, column_name TEXT, original_name TEXT, data_type TEXT,
  null_pct DOUBLE, distinct_count BIGINT, min_value TEXT, max_value TEXT,
  top_values JSON, semantic_type TEXT,      -- id|money|date|category|text|quantity|email|phone
  PRIMARY KEY (table_fqn, column_name)
);
CREATE TABLE _yoda.sources (...);           -- see discovery.md
CREATE TABLE _yoda.facts (id INTEGER, text TEXT, created_at TIMESTAMP);  -- mirrored to memories/AGENTS.md
```

## Profiling

- Runs right after each table is ingested. It uses `SUMMARIZE` where it can, plus top-5 values for columns with ≤ 50 distinct values.
- **Semantic type heuristics,** from the column name and values:
  - `*_id`, `id` → `id`
  - `price|amount|revenue|total|cost|salary` with a numeric type → `money`
  - date/timestamp type, or a date-like name → `date`
  - regex for email / phone
  - few distincts with a string type → `category`
- **Heuristic description**, when no LLM is used: e.g. "Excel sheet *Orders* from sales_2024.xlsx: 12,430 rows; columns order_id, date, customer, product, qty, total; date range 2024-01-02 → 2024-12-30."
- `--describe` asks the active model for a one-sentence business description from that summary.

## Retrieval (schema search)

- `store/retrieval.py` builds a BM25 index over one document per table: the table name, original name, description, and the column names with their semantic types and top values. Names are tokenised on `_` and camelCase.
- `search_schema(query, k=5)` returns the top-k tables with compact column lists. This keeps prompts under ~1.5k tokens even with hundreds of tables.
- The index is rebuilt after every ingest and cached in memory.

## Incremental sync

- **Files:** the fingerprint is `size:mtime`. A file is re-ingested only when it changes.
- **SQL tables:** the fingerprint is `row_count` plus `max(updated_at|modified_at|created_at)` when such a column exists. If it changes, the whole table is reloaded. True CDC is a non-goal.
- **Mongo:** `estimated_document_count()` plus the max `_id` timestamp.
- `yoda ingest --refresh` checks every source; plain `ingest` handles only sources that have never been ingested.

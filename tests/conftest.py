import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("YODA_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("YODA_NO_KEYRING", "1")
    monkeypatch.delenv("YODA_FORCE_CPU", raising=False)
    yield


@pytest.fixture
def demo_session(tmp_path):
    """A workspace with the demo dataset ingested."""
    from yoda.agent.session import Session
    from yoda.cli.demo import generate
    from yoda.discovery import walk
    from yoda.store.sync import ingest_all

    ws = tmp_path / "ws"
    ws.mkdir()
    generate(ws / "demo")
    s = Session.open(ws)
    s.ws.ensure()
    for c in walk([ws / "demo"]):
        s.catalog.upsert_candidate(c)
    ingest_all(s.wh, s.catalog, s.catalog.sources())
    s.wh.close()
    s.invalidate()
    return s

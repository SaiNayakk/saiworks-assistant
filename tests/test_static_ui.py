from pathlib import Path

from assistant.app import create_app
from assistant.config import settings
from assistant.db import connect
from assistant.ingest import ingest_all
from assistant.llm import FakeProvider


def test_static_ui_serves_hardened_markup(tmp_path):
    seed = Path(__file__).resolve().parent.parent / "seed"
    cfg = settings
    db = tmp_path / "ui.db"
    provider = FakeProvider(lambda s, u: {"in_scope": True, "answerable": True, "answer": "ok", "citations": []})
    ingest_all(connect(db), provider, seed)
    from dataclasses import replace

    app = create_app(provider, replace(cfg, db_path=db, seed_dir=seed))
    client = app.test_client()

    html = client.get("/").data.decode("utf-8")
    assert "viewport-fit=cover" in html
    assert "100dvh" in html
    assert 'aria-live="polite"' in html
    assert 'id="tokenBar"' in html

    js = client.get("/app.js").data.decode("utf-8")
    assert "AbortController" in js
    assert "prompt(" not in js
    assert ".innerHTML" not in js

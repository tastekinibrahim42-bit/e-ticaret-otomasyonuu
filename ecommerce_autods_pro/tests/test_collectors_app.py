"""Toplayıcı (sahte ağ ile), canlı bağlantı ve Streamlit sayfa açılış testleri."""
import tracemalloc
from pathlib import Path

import pytest
import requests

from config import settings
from src.collectors import open_data

ROOT = Path(__file__).resolve().parent.parent
PAGES = sorted(p.name for p in (ROOT / "pages").glob("*.py"))


class FakeResponse:
    def __init__(self, status=200, body=b"veri"):
        self.status_code, self._body = status, body

    def iter_content(self, _size):
        yield self._body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class FakeSession:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), 0

    def get(self, *args, **kwargs):
        self.calls += 1
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_download_retries_then_succeeds(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "RETRY_BACKOFF_SECONDS", 0)
    session = FakeSession([requests.ConnectionError("kopuk"), FakeResponse(500), FakeResponse(200, b"abc")])
    result = open_data.download_file("http://x/y", tmp_path / "f.bin", session)
    assert result["status"] == "indirildi" and result["attempts"] == 3 and (tmp_path / "f.bin").read_bytes() == b"abc"


def test_download_does_not_retry_on_403(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "RETRY_BACKOFF_SECONDS", 0)
    session = FakeSession([FakeResponse(403), FakeResponse(200)])
    result = open_data.download_file("http://x/y", tmp_path / "f.bin", session)
    assert result["status"] == "basarisiz" and session.calls == 1 and not (tmp_path / "f.bin").exists()


def test_collect_is_resumable_and_skips_verified_files(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "MIN_SECONDS_BETWEEN_REQUESTS", 0)
    calls = []

    def fake_download(url, target, session=None):
        calls.append(url)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(url.encode())
        return {"status": "indirildi", "bytes": len(url), "sha256": open_data._sha256(target), "attempts": 1}

    monkeypatch.setattr(open_data, "download_file", fake_download)
    sources = {"s": {"license": "L", "files": {"a.bin": "http://x/a", "b.bin": "http://x/b"}}}
    first = open_data.collect_open_sources(sources, tmp_path)
    second = open_data.collect_open_sources(sources, tmp_path)
    assert (first["downloaded"], second["downloaded"], second["skipped"]) == (2, 0, 2) and len(calls) == 2
    (tmp_path / "s" / "a.bin").write_bytes(b"bozuk")  # bütünlük bozulursa yeniden indirilir
    third = open_data.collect_open_sources(sources, tmp_path)
    assert third["downloaded"] == 1 and open_data.load_manifest(tmp_path / "_manifest.json")["last_successful_update"]


@pytest.mark.network
def test_open_sources_are_reachable():
    for spec in settings.OPEN_SOURCES.values():
        url = next(iter(spec["files"].values()))
        resp = requests.get(url, stream=True, timeout=30, headers={"User-Agent": settings.USER_AGENT})
        assert resp.status_code == 200, url
        resp.close()


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_error(page):
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "pages" / page), default_timeout=120)
    app.run()
    assert not app.exception, [e.value for e in app.exception]
    assert not app.error, [e.value for e in app.error]


def test_main_app_starts_and_memory_is_bounded():
    from streamlit.testing.v1 import AppTest
    tracemalloc.start()
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    app.run()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert not app.exception
    assert peak < 400 * 1024 * 1024  # ücretsiz barındırma sınırının (1 GB) çok altında

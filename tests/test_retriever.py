"""Tests for live retrieval helpers with network calls mocked out."""
import httpx
import pytest

from src import retriever


@pytest.fixture(autouse=True)
def _clear_cache():
    retriever.WIKIPEDIA_CACHE.clear()
    yield
    retriever.WIKIPEDIA_CACHE.clear()


class FakeResponse:
    def __init__(self, payload=None, status_code=200, json_error=False):
        self._payload = payload
        self.status_code = status_code
        self._json_error = json_error
        self.request = httpx.Request("POST", retriever.SERPER_URL)

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"HTTP {self.status_code}",
                request=self.request,
                response=httpx.Response(self.status_code, request=self.request),
            )

    def json(self):
        if self._json_error:
            raise ValueError("invalid json")
        return self._payload


def test_search_web_returns_empty_without_api_key(monkeypatch):
    monkeypatch.setattr(retriever, "SERPER_API_KEY", None)
    calls = []
    monkeypatch.setattr(retriever.httpx, "post", lambda *a, **k: calls.append(1))
    assert retriever.search_web("claim") == []
    assert calls == []


def test_search_web_parses_organic_results_and_skips_empty_snippets(monkeypatch):
    captured = {}
    payload = {
        "organic": [
            {"snippet": "Paris is the capital of France.", "link": "https://a.example/p", "displayLink": "a.example", "title": "Paris"},
            {"snippet": "", "link": "https://skip.example", "displayLink": "skip.example", "title": "Skip"},
            {"link": "https://nosnippet.example", "title": "No snippet"},
        ]
    }

    def fake_post(url, headers, json, timeout):
        captured.update(url=url, headers=headers, json=json, timeout=timeout)
        return FakeResponse(payload)

    monkeypatch.setattr(retriever, "SERPER_API_KEY", "test-key")
    monkeypatch.setattr(retriever.httpx, "post", fake_post)

    results = retriever.search_web("Where is Paris?", num_results=3)
    assert results == [
        {
            "text": "Paris is the capital of France.",
            "url": "https://a.example/p",
            "source": "a.example",
            "title": "Paris",
        }
    ]
    assert captured["url"] == retriever.SERPER_URL == "https://google.serper.dev/search"
    assert captured["headers"]["X-API-KEY"] == "test-key"
    assert captured["json"] == {"q": "Where is Paris?", "num": 3}
    assert captured["timeout"] == 10


def test_search_web_returns_empty_when_organic_missing(monkeypatch):
    monkeypatch.setattr(retriever, "SERPER_API_KEY", "test-key")
    monkeypatch.setattr(retriever.httpx, "post", lambda *a, **k: FakeResponse({"answerBox": {}}))
    assert retriever.search_web("claim") == []


def test_search_web_retries_network_error_then_succeeds(monkeypatch):
    attempts = []
    sleeps = []

    def fake_post(*a, **k):
        attempts.append(1)
        if len(attempts) == 1:
            raise httpx.ConnectError("boom", request=httpx.Request("POST", retriever.SERPER_URL))
        return FakeResponse({"organic": [{"snippet": "ok", "link": "https://x.example", "displayLink": "x.example", "title": "X"}]})

    monkeypatch.setattr(retriever, "SERPER_API_KEY", "test-key")
    monkeypatch.setattr(retriever.httpx, "post", fake_post)
    monkeypatch.setattr(retriever.time, "sleep", lambda s: sleeps.append(s))

    results = retriever.search_web("claim")
    assert [r["text"] for r in results] == ["ok"]
    assert len(attempts) == 2
    assert sleeps == [1.0]


def test_search_web_gives_up_after_three_attempts_without_final_sleep(monkeypatch):
    attempts = []
    sleeps = []

    def fake_post(*a, **k):
        attempts.append(1)
        return FakeResponse({"organic": []}, status_code=503)

    monkeypatch.setattr(retriever, "SERPER_API_KEY", "test-key")
    monkeypatch.setattr(retriever.httpx, "post", fake_post)
    monkeypatch.setattr(retriever.time, "sleep", lambda s: sleeps.append(s))

    assert retriever.search_web("claim") == []
    assert len(attempts) == 3
    assert sleeps == [1.0, 2.0]


def test_search_web_handles_invalid_json(monkeypatch):
    monkeypatch.setattr(retriever, "SERPER_API_KEY", "test-key")
    monkeypatch.setattr(retriever.httpx, "post", lambda *a, **k: FakeResponse(json_error=True))
    monkeypatch.setattr(retriever.time, "sleep", lambda s: None)
    assert retriever.search_web("claim") == []


class FakePage:
    def __init__(self, exists, summary="", fullurl="https://en.wikipedia.org/wiki/X"):
        self._exists = exists
        self.summary = summary
        self.fullurl = fullurl

    def exists(self):
        return self._exists


class FakeWiki:
    def __init__(self, pages):
        self._pages = pages

    def page(self, title):
        return self._pages.get(title, FakePage(False))


def test_search_wikipedia_parses_and_filters_short_sentences(monkeypatch):
    summary = (
        "Paris is the capital and largest city of France. "
        "Too short. "
        "The Eiffel Tower is a wrought-iron lattice tower located in Paris."
    )
    pages = {"Paris": FakePage(True, summary=summary, fullurl="https://en.wikipedia.org/wiki/Paris")}
    search_calls = []
    monkeypatch.setattr(retriever.wikipedia, "search", lambda q, results=5: search_calls.append((q, results)) or ["Paris"])
    monkeypatch.setattr(retriever.wikipediaapi, "Wikipedia", lambda **kwargs: FakeWiki(pages))

    results = retriever.search_wikipedia("Where is the Eiffel Tower?", sentences=5)
    assert search_calls == [("Where is the Eiffel Tower?", 5)]
    assert len(results) == 2
    assert results[0]["url"] == "https://en.wikipedia.org/wiki/Paris"
    assert results[0]["source"] == "wikipedia.org"
    assert all(len(r["text"]) > 30 for r in results)


def test_search_wikipedia_respects_sentence_limit_and_caches(monkeypatch):
    summary = " ".join(
        [
            "Paris is the capital and largest city of France today.",
            "The Eiffel Tower is a wrought-iron lattice tower in Paris.",
            "The Louvre is the world's largest art museum and a historic monument.",
        ]
    )
    pages = {"Paris": FakePage(True, summary=summary)}
    search_calls = []
    monkeypatch.setattr(retriever.wikipedia, "search", lambda q, results=5: search_calls.append(q) or ["Paris"])
    monkeypatch.setattr(retriever.wikipediaapi, "Wikipedia", lambda **kwargs: FakeWiki(pages))

    first = retriever.search_wikipedia("query", sentences=2)
    second = retriever.search_wikipedia("query", sentences=2)
    assert len(first) == 2
    assert second is first
    assert search_calls == ["query"]


def test_search_wikipedia_skips_missing_pages_and_handles_no_results(monkeypatch):
    monkeypatch.setattr(retriever.wikipedia, "search", lambda q, results=5: [])
    assert retriever.search_wikipedia("nothing") == []

    pages = {"Missing": FakePage(False)}
    monkeypatch.setattr(retriever.wikipedia, "search", lambda q, results=5: ["Missing"])
    monkeypatch.setattr(retriever.wikipediaapi, "Wikipedia", lambda **kwargs: FakeWiki(pages))
    assert retriever.search_wikipedia("missing") == []


def test_search_wikipedia_exceptions_degrade_to_empty_and_are_not_cached(monkeypatch):
    calls = []

    def boom(q, results=5):
        calls.append(1)
        raise RuntimeError("network down")

    monkeypatch.setattr(retriever.wikipedia, "search", boom)
    assert retriever.search_wikipedia("query") == []
    assert retriever.search_wikipedia("query") == []
    assert len(calls) == 2


def test_cache_put_evicts_oldest_entry():
    cache = {}
    for key in ["a", "b", "c"]:
        retriever._cache_put(cache, key, [key], max_entries=2)
    assert list(cache) == ["b", "c"]


def test_retrieve_evidence_combines_web_and_wikipedia(monkeypatch):
    monkeypatch.setattr(retriever, "search_web", lambda query: [{"text": "web", "title": "W"}])
    monkeypatch.setattr(retriever, "search_wikipedia", lambda query: [{"text": "wiki", "title": "K"}])
    assert retriever.retrieve_evidence("claim") == [
        {"text": "web", "title": "W"},
        {"text": "wiki", "title": "K"},
    ]

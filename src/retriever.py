"""Live evidence retrieval: Serper web search + Wikipedia summaries.

Both sources are optional at runtime: missing API keys, network failures and
empty results degrade to an empty candidate list, and the pipeline then runs
on claim text alone. Caches are bounded so long-running sessions cannot grow
without limit.
"""
from __future__ import annotations

import time

import httpx
import wikipedia
import wikipediaapi

from src.config import SERPER_API_KEY

SERPER_URL = "https://google.serper.dev/search"
WEB_ATTEMPTS = 3
RETRY_BASE_SECONDS = 1.0
MAX_CACHE_ENTRIES = 128

WIKIPEDIA_CACHE: dict[str, list[dict]] = {}


def _cache_put(cache: dict, key: str, value, max_entries: int = MAX_CACHE_ENTRIES) -> None:
    """Insert into a bounded FIFO cache, evicting the oldest entry if needed."""
    if key not in cache and len(cache) >= max_entries:
        cache.pop(next(iter(cache)))
    cache[key] = value


def search_web(query: str, num_results: int = 5) -> list[dict]:
    if not SERPER_API_KEY:
        return []

    headers = {"X-API-KEY": SERPER_API_KEY, "Content-Type": "application/json"}
    payload = {"q": query, "num": num_results}

    for attempt in range(WEB_ATTEMPTS):
        last_attempt = attempt == WEB_ATTEMPTS - 1
        try:
            response = httpx.post(
                url=SERPER_URL,
                headers=headers,
                json=payload,
                timeout=10,
            )
            response.raise_for_status()
            data = response.json()

            if "organic" not in data:
                return []

            results = []
            for r in data["organic"]:
                if r.get("snippet"):
                    results.append(
                        {
                            "text": r.get("snippet", ""),
                            "url": r.get("link", ""),
                            "source": r.get("displayLink", ""),
                            "title": r.get("title", ""),
                        }
                    )
            return results

        except httpx.HTTPStatusError as e:
            if last_attempt:
                break
            wait = RETRY_BASE_SECONDS * (2**attempt)
            print(f"Attempt {attempt + 1}/{WEB_ATTEMPTS} failed: HTTP {e.response.status_code}. Retrying in {wait}s...")
            time.sleep(wait)
        except Exception as e:
            if last_attempt:
                break
            time.sleep(RETRY_BASE_SECONDS * (2**attempt))

    return []


def search_wikipedia(query: str, sentences: int = 10) -> list[dict]:
    if query in WIKIPEDIA_CACHE:
        return WIKIPEDIA_CACHE[query]

    wiki = wikipediaapi.Wikipedia(user_agent="ClaimVerifier/1.0", language="en")

    try:
        pages = wikipedia.search(query, results=5)
        if not pages:
            return []

        for title in pages:
            page = wiki.page(title)
            if page.exists():
                sentences_list = [
                    s.strip()
                    for s in page.summary.split(". ")
                    if len(s.strip()) > 30
                ]
                results = [
                    {
                        "text": s,
                        "url": page.fullurl,
                        "source": "wikipedia.org",
                        "title": title,
                    }
                    for s in sentences_list[:sentences]
                ]
                _cache_put(WIKIPEDIA_CACHE, query, results)
                return results

        return []

    except Exception as e:
        print(f"Wikipedia exception occurred: {type(e).__name__}")
        return []


def retrieve_evidence(claim: str) -> list[dict]:
    web_results = search_web(query=claim)
    wiki_results = search_wikipedia(query=claim)
    return web_results + wiki_results

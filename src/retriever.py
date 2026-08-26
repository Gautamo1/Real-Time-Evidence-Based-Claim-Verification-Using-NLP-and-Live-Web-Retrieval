import httpx
import time
import wikipediaapi
import wikipedia
from src.config import SERPER_API_KEY

WIKIPEDIA_CACHE = {}
WEBSEARCH_CHACHE = {}
max_retries = 5

def search_web(query: str, num_results: int = 5) -> list[dict]:
    if not SERPER_API_KEY:
        return []

    headers = {"X-API-KEY": SERPER_API_KEY, "Content-Type": "application/json"}
    payload = {"q": query, "num": num_results}

    for attempt in range(3):
        try:
            response = httpx.post(
                url='https://google.serper.dev/search',
                headers=headers,
                json=payload,
                timeout=10
            )
            response.raise_for_status()
            data = response.json()

            if 'organic' not in data:
                return []

            # Return dict with snippet, url, and title
            results = []
            for r in data['organic']:
                if r.get('snippet'):
                    results.append({
                        'text':   r.get('snippet', ''),
                        'url':    r.get('link', ''),
                        'source': r.get('displayLink', ''),
                        'title':  r.get('title', '')
                    })
            return results

        except httpx.HTTPStatusError as e:
            wait = 2 ** attempt
            print(f"Attempt {attempt+1}/3 failed: HTTP {e.response.status_code}. Retrying in {wait}s...")
            time.sleep(wait)
        except Exception as e:
            time.sleep(2 ** attempt)

    return []


def search_wikipedia(query: str, sentences: int = 10) -> list[dict]:
    if query in WIKIPEDIA_CACHE:
        return WIKIPEDIA_CACHE[query]

    wiki = wikipediaapi.Wikipedia(
        user_agent="ClaimVerifier/1.0",
        language="en"
    )

    try:
        pages = wikipedia.search(query, results=5)
        if not pages:
            return []

        for title in pages:
            page = wiki.page(title)
            if page.exists():
                sentences_list = [
                    s.strip()
                    for s in page.summary.split('. ')
                    if len(s.strip()) > 30
                ]
                # Build result dicts with Wikipedia URL
                results = [
                    {
                        'text':   s,
                        'url':    page.fullurl,
                        'source': 'wikipedia.org',
                        'title':  title
                    }
                    for s in sentences_list[:sentences]
                ]
                WIKIPEDIA_CACHE[query] = results
                return results

        return []

    except Exception as e:
        print(f"Wikipedia exception occurred: {e}")
        return []


def retrieve_evidence(claim: str) -> list[dict]:
    web_results  = search_web(query=claim)
    wiki_results = search_wikipedia(query=claim)
    return web_results + wiki_results
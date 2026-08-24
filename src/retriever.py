import httpx
import time
import wikipediaapi
import wikipedia
from functools import lru_cache
from src.config import SERPER_API_KEY

WIKIPEDIA_CACHE = {}
WEBSEARCH_CHACHE = {}

def search_web(query: str, num_results: int = 5) -> list[str]:
    if query in WEBSEARCH_CHACHE:
        return WEBSEARCH_CHACHE[query]
    
    if SERPER_API_KEY is None:
        return []

    req_url = 'https://google.serper.dev/search'

    headers = {"X-API-KEY": SERPER_API_KEY, "Content-Type": "application/json"}
    payload = {"q": query, "num": num_results} 


    try:
        response = httpx.post(url=req_url, headers=headers, json=payload)
        response.raise_for_status()
        organic = response.json()['organic']

        snippets = [x['snippet'] for x in organic]
        WEBSEARCH_CHACHE[query] = snippets
        return snippets
    except Exception as e:
        print(f'Exception occurred: {e}')
        return []

def search_wikipedia(query: str, sentences: int = 10) -> list[str]:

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
                sentences_list = page.summary.split(". ")

                filtered_list = [
                    sentence
                    for sentence in sentences_list
                    if len(sentence) > 30
                ]

                WIKIPEDIA_CACHE[query] = filtered_list[:sentences]

                return filtered_list[:sentences]

        return []

    except Exception as e:
        print(f"Wikipedia exception occurred: {e}")
        return []



def retrieve_evidence(claim: str) -> list[str]:
    google_results = search_web(query=claim)
    wiki_results = search_wikipedia(query=claim)

    return google_results + wiki_results